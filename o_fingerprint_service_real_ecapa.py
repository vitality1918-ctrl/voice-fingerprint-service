#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
FastAPI сервис извлечения голосовых отпечатков ECAPA-TDNN
Производственная версия v2.1 - все критические исправления
"""

import io
import time
import hashlib
import traceback
import logging
import threading
import json
import pickle
from typing import Dict, Tuple, Optional, Any, List, Union
from collections import OrderedDict
from dataclasses import dataclass, asdict
from enum import Enum

import numpy as np
import soundfile as sf
import webrtcvad
import torch
from fastapi import FastAPI, File, UploadFile, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from speechbrain.pretrained import EncoderClassifier

# ====== КОНФИГУРАЦИЯ И ЛОГИРОВАНИЕ ======
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

TARGET_SR = 16000
FRAME_DURATION_MS = 30
SAMPLES_PER_FRAME = int(TARGET_SR * FRAME_DURATION_MS / 1000)
VAD_MODE = 3
MAX_CACHE_SIZE = 10000
MAX_BATCH_SIZE = 32
MIN_SEGMENT_DURATION = 0.2  # Минимальная длительность сегмента в секундах (200ms)

# ====== ДАТА-КЛАССЫ ДЛЯ СТРУКТУРИРОВАННЫХ ДАННЫХ ======

@dataclass
class VADSegment:
    """Структура для речевого сегмента"""
    start_ms: float
    end_ms: float
    duration_ms: float
    start_sample: int
    end_sample: int
    
    @classmethod
    def from_ms_samples(cls, start_ms: float, end_ms: float, sr: int):
        """Создание из миллисекунд и sample rate"""
        start_sample = int(start_ms * sr / 1000)
        end_sample = int(end_ms * sr / 1000)
        return cls(
            start_ms=start_ms,
            end_ms=end_ms,
            duration_ms=end_ms - start_ms,
            start_sample=start_sample,
            end_sample=end_sample
        )

@dataclass
class VADResult:
    """Результат VAD анализа"""
    speech_detected: bool
    segments: List[VADSegment]
    total_speech_ms: float
    total_audio_ms: float
    speech_ratio: float
    vad_sensitivity: int
    
    def to_dict(self):
        """Конвертация в словарь для JSON"""
        return {
            "speech_detected": self.speech_detected,
            "segments": [asdict(s) for s in self.segments],
            "total_speech_ms": self.total_speech_ms,
            "total_audio_ms": self.total_audio_ms,
            "speech_ratio": self.speech_ratio,
            "vad_sensitivity": self.vad_sensitivity
        }

@dataclass
class AudioMetadata:
    """Метаданные аудио"""
    audio_md5: str
    segment_md5: Optional[str]
    sample_rate: int
    duration_ms: float
    normalized: bool

@dataclass
class ExtractionResult:
    """Результат извлечения отпечатка"""
    status: str  # "success", "no_speech", "error"
    audio_metadata: AudioMetadata
    fingerprint: Optional[List[float]]
    vad_result: Optional[VADResult]
    processing_time_ms: float
    cached: bool
    message: str
    error_details: Optional[str] = None
    segment_metadata: Optional[dict] = None  # ДОБАВЛЕНО: метаданные извлеченного сегмента

# ====== ИНИЦИАЛИЗАЦИЯ ПРИЛОЖЕНИЯ ======
app = FastAPI(
    title="ECAPA-TDNN Fingerprint Service",
    description="Производственный сервис извлечения голосовых отпечатков",
    version="2.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
    max_age=3600
)

# ====== СЕРИАЛИЗАЦИЯ ДЛЯ КЕША ======

class NumpySafeJSONEncoder(json.JSONEncoder):
    """JSON энкодер с поддержкой numpy типов"""
    
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.float32):
            return float(obj)
        if isinstance(obj, np.float64):
            return float(obj)
        if isinstance(obj, np.int32):
            return int(obj)
        if isinstance(obj, np.int64):
            return int(obj)
        if hasattr(obj, 'to_dict'):
            return obj.to_dict()
        if hasattr(obj, '__dict__'):
            return obj.__dict__
        return super().default(obj)

def serialize_for_cache(data: Any) -> str:
    """Сериализация данных для кеша"""
    return json.dumps(data, cls=NumpySafeJSONEncoder, ensure_ascii=False)

def deserialize_from_cache(json_str: str) -> Any:
    """Десериализация данных из кеша"""
    return json.loads(json_str)

# ====== LRU КЕШ С КОРРЕКТНОЙ СЕРИАЛИЗАЦИЕЙ ======

class LRUCache:
    """Потокобезопасный LRU кеш с корректной сериализацией"""
    
    def __init__(self, maxsize: int = 10000, persistence_file: str = None):
        self.maxsize = maxsize
        self.cache = OrderedDict()
        self.lock = threading.RLock()
        self.persistence_file = persistence_file
        self._load_from_disk()
    
    def _load_from_disk(self):
        """Загрузка кеша с диска с корректной десериализацией"""
        if self.persistence_file:
            try:
                with open(self.persistence_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    with self.lock:
                        for key, value in data:
                            self.cache[key] = value
                logger.info(f"Загружен кеш из {self.persistence_file}: {len(self.cache)} записей")
            except (FileNotFoundError, json.JSONDecodeError, KeyError) as e:
                logger.warning(f"Не удалось загрузить кеш: {e}. Начинаем с пустого кеша")
            except Exception as e:
                logger.error(f"Критическая ошибка загрузки кеша: {e}")
    
    def _save_to_disk(self):
        """Сохранение кеша на диск с корректной сериализацией"""
        if not self.persistence_file:
            return
            
        try:
            with self.lock:
                # Сериализуем только JSON-совместимые данные
                serializable_items = []
                for key, value in self.cache.items():
                    try:
                        # Преобразуем в JSON-совместимый формат
                        serialized_value = json.loads(serialize_for_cache(value))
                        serializable_items.append((key, serialized_value))
                    except (TypeError, ValueError) as e:
                        logger.warning(f"Пропускаем некорректные данные для кеша {key}: {e}")
                        continue
                
                # Сохраняем на диск
                with open(self.persistence_file, 'w', encoding='utf-8') as f:
                    json.dump(serializable_items, f, ensure_ascii=False, indent=2)
                    
        except Exception as e:
            logger.error(f"Ошибка сохранения кеша: {e}")
    
    def get(self, key: str) -> Optional[dict]:
        """Получение значения из кеша"""
        with self.lock:
            if key not in self.cache:
                return None
            self.cache.move_to_end(key)
            return self.cache[key].copy()
    
    def put(self, key: str, value: dict):
        """Добавление значения в кеш"""
        with self.lock:
            if key in self.cache:
                self.cache[key] = value
                self.cache.move_to_end(key)
            else:
                self.cache[key] = value
                self.cache.move_to_end(key)
                
                if len(self.cache) > self.maxsize:
                    removed_key, _ = self.cache.popitem(last=False)
                    logger.debug(f"Вытеснена запись из кеша: {removed_key}")
        
        # Фоновое сохранение
        threading.Thread(target=self._save_to_disk, daemon=True).start()
    
    def clear(self):
        """Очистка кеша"""
        with self.lock:
            self.cache.clear()
        if self.persistence_file:
            try:
                import os
                os.remove(self.persistence_file)
            except:
                pass
    
    def stats(self) -> dict:
        """Статистика кеша"""
        with self.lock:
            return {
                "size": len(self.cache),
                "max_size": self.maxsize,
                "keys": list(self.cache.keys())[:5]
            }

# Инициализация кеша
fingerprint_cache = LRUCache(
    maxsize=MAX_CACHE_SIZE,
    persistence_file="/tmp/fingerprint_cache.json"
)

# ====== УПРАВЛЕНИЕ МОДЕЛЬЮ С ДИНАМИЧЕСКОЙ РАЗМЕРНОСТЬЮ ======

class ModelManager:
    """Менеджер модели с динамическим определением размерности"""
    
    _instance = None
    _lock = threading.Lock()
    _gpu_cleanup_lock = threading.Lock()  # Блокировка для очистки GPU
    
    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._init_model()
        return cls._instance
    
    def _init_model(self):
        """Инициализация модели с динамическим определением размерности"""
        logger.info("Инициализация модели ECAPA-TDNN...")
        
        # Определение устройства
        if torch.cuda.is_available():
            self.device = "cuda"
            torch.cuda.empty_cache()
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"Используется GPU: {gpu_name}")
        else:
            self.device = "cpu"
            logger.info("Используется CPU")
        
        # Загрузка модели
        try:
            self.model = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir="pretrained_models/spkrec-ecapa-voxceleb",
                run_opts={"device": self.device}
            )
            self.model.eval()
            
            # Динамическое определение размерности эмбеддинга
            self._determine_embedding_dim()
            logger.info(f"Модель загружена. Размерность эмбеддинга: {self.embedding_dim}")
            
        except Exception as e:
            logger.error(f"Ошибка загрузки модели: {e}")
            raise
    
    def _determine_embedding_dim(self):
        """Определение размерности эмбеддинга модели"""
        try:
            # Пробуем получить размерность из атрибутов модели
            if hasattr(self.model, 'embedding_dim'):
                self.embedding_dim = self.model.embedding_dim
            elif hasattr(self.model, 'model') and hasattr(self.model.model, 'embedding_dim'):
                self.embedding_dim = self.model.model.embedding_dim
            else:
                # Эмпирическое определение через тестовый прогон
                test_input = torch.randn(1, 16000, device=self.device)
                with torch.no_grad():
                    test_output = self.model.encode_batch(test_input)
                self.embedding_dim = test_output.shape[-1]
                logger.info(f"Определена размерность эмбеддинга: {self.embedding_dim}")
                
        except Exception as e:
            logger.warning(f"Не удалось определить размерность эмбеддинга: {e}")
            self.embedding_dim = 192  # Fallback значение
            logger.info(f"Используется fallback размерность: {self.embedding_dim}")
    
    @property
    def embedding_size(self) -> int:
        """Размерность эмбеддинга (alias для совместимости)"""
        return self.embedding_dim
    
    def encode_batch_safe(self, signals: List[np.ndarray]) -> List[np.ndarray]:
        global MAX_BATCH_SIZE
        """Безопасное кодирование батча"""
        if not signals:
            return []
        
        try:
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=(self.device == "cuda")):
                tensors = [torch.tensor(sig, dtype=torch.float32, device=self.device) 
                          for sig in signals]
                
                embeddings = []
                for i in range(0, len(tensors), MAX_BATCH_SIZE):
                    batch = tensors[i:i + MAX_BATCH_SIZE]
                    if batch:
                        batch_tensor = torch.stack(batch)
                        batch_emb = self.model.encode_batch(batch_tensor)
                        embeddings.extend([emb.squeeze().cpu().numpy() for emb in batch_emb])
                
                # L2 нормализация
                for i in range(len(embeddings)):
                    norm = np.linalg.norm(embeddings[i])
                    if norm > 0:
                        embeddings[i] = embeddings[i] / norm
                    # Проверка размерности
                    if len(embeddings[i]) != self.embedding_dim:
                        logger.warning(f"Неожиданная размерность эмбеддинга: {len(embeddings[i])}, ожидалось: {self.embedding_dim}")
                        # Обрезаем или дополняем нулями
                        if len(embeddings[i]) > self.embedding_dim:
                            embeddings[i] = embeddings[i][:self.embedding_dim]
                        else:
                            padded = np.zeros(self.embedding_dim, dtype=np.float32)
                            padded[:len(embeddings[i])] = embeddings[i]
                            embeddings[i] = padded
                
                return embeddings
                
        except torch.cuda.OutOfMemoryError:
            logger.warning("OOM при обработке батча, очистка памяти...")
            self.cleanup_safe()
            time.sleep(0.1)
            
            # Рекурсивный вызов с уменьшенным батчем
            
            old_batch_size = MAX_BATCH_SIZE
            MAX_BATCH_SIZE = max(1, MAX_BATCH_SIZE // 2)
            logger.warning(f"Уменьшаем размер батча с {old_batch_size} до {MAX_BATCH_SIZE}")
            
            return self.encode_batch_safe(signals)
        
        except Exception as e:
            logger.error(f"Ошибка кодирования: {e}")
            raise
    
    def cleanup_safe(self):
        """Безопасная очистка памяти GPU с блокировкой"""
        with self._gpu_cleanup_lock:
            if self.device == "cuda":
                torch.cuda.empty_cache()
                logger.debug("Память GPU очищена")

# Инициализация менеджера моделей
model_manager = ModelManager()

# ====== ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ======

def compute_md5(data: Union[bytes, np.ndarray]) -> str:
    """Вычисление MD5 хеша"""
    if isinstance(data, bytes):
        return hashlib.md5(data).hexdigest()
    elif isinstance(data, np.ndarray):
        # Для numpy массивов используем C-contiguous представление
        return hashlib.md5(np.ascontiguousarray(data).tobytes()).hexdigest()
    else:
        raise TypeError(f"Unsupported type for MD5: {type(data)}")

def load_and_normalize_audio(file_bytes: bytes) -> Tuple[np.ndarray, int]:
    """Загрузка и нормализация аудио"""
    if not file_bytes:
        raise ValueError("Empty file bytes")
    
    try:
        with io.BytesIO(file_bytes) as bio:
            audio, sr = sf.read(bio, dtype="float32", always_2d=False)
        
        if audio is None or len(audio) == 0:
            raise ValueError("Decoded audio is empty")
        
        # Стерео -> моно
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        
        # Ресемплинг до 16kHz
        if sr != TARGET_SR:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
            sr = TARGET_SR
        
        # Нормализация пиковой амплитуды
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak
        else:
            logger.warning("Аудио сигнал имеет нулевую амплитуду")
        
        return audio.astype(np.float32), sr
        
    except Exception as e:
        raise ValueError(f"Audio processing error: {str(e)}")

def detect_speech_segments_corrected(audio: np.ndarray, sr: int, 
                                   vad_sensitivity: int = VAD_MODE) -> VADResult:
    """Корректное детектирование речевых сегментов с правильным расчетом времени"""
    if len(audio) < SAMPLES_PER_FRAME:
        return VADResult(
            speech_detected=False,
            segments=[],
            total_speech_ms=0,
            total_audio_ms=len(audio) / sr * 1000,
            speech_ratio=0,
            vad_sensitivity=vad_sensitivity
        )
    
    # Инициализация VAD
    vad = webrtcvad.Vad(vad_sensitivity)
    
    # Конвертация в 16-bit PCM
    audio_int16 = (audio * 32767).astype(np.int16)
    
    # Обработка фреймов с КОРРЕКТНЫМ расчетом времени
    speech_frames = []
    for i in range(0, len(audio_int16) - SAMPLES_PER_FRAME, SAMPLES_PER_FRAME):
        frame = audio_int16[i:i + SAMPLES_PER_FRAME]
        is_speech = vad.is_speech(frame.tobytes(), sr)
        # КОРРЕКТНЫЙ расчет времени: i / sr * 1000
        frame_time_ms = i / sr * 1000
        speech_frames.append((frame_time_ms, is_speech))
    
    # Построение сегментов речи
    segments = []
    in_speech = False
    start_ms = 0
    
    for frame_time_ms, is_speech in speech_frames:
        if is_speech and not in_speech:
            in_speech = True
            start_ms = frame_time_ms
        elif not is_speech and in_speech:
            in_speech = False
            segment = VADSegment.from_ms_samples(start_ms, frame_time_ms, sr)
            segments.append(segment)
    
    # Завершение последнего сегмента
    if in_speech:
        total_ms = len(audio) / sr * 1000
        segment = VADSegment.from_ms_samples(start_ms, total_ms, sr)
        segments.append(segment)
    
    # Фильтрация слишком коротких сегментов
    min_duration_ms = MIN_SEGMENT_DURATION * 1000
    filtered_segments = [s for s in segments if s.duration_ms >= min_duration_ms]
    
    # Статистика
    total_speech_ms = sum(s.duration_ms for s in filtered_segments)
    total_audio_ms = len(audio) / sr * 1000
    
    return VADResult(
        speech_detected=len(filtered_segments) > 0,
        segments=filtered_segments,
        total_speech_ms=total_speech_ms,
        total_audio_ms=total_audio_ms,
        speech_ratio=total_speech_ms / total_audio_ms if total_audio_ms > 0 else 0,
        vad_sensitivity=vad_sensitivity
    )

def extract_client_speech_segment(audio: np.ndarray, sr: int, 
                                  vad_result: VADResult,
                                  client_duration_sec: float = 2.0) -> Tuple[Optional[np.ndarray], dict]:
    """
    Извлекает первые N секунд речи клиента.
    Возвращает (сегмент_аудио, метаданные_сегмента)
    """
    if not vad_result.speech_detected:
        return None, {}
    
    segments = vad_result.segments
    if not segments:
        return None, {}
    
    # Найти самый ранний сегмент
    sorted_segments = sorted(segments, key=lambda x: x.start_ms)
    first_segment = sorted_segments[0]
    
    # Проверить минимальную длительность
    if first_segment.duration_ms < MIN_SEGMENT_DURATION * 1000:
        logger.warning(f"Первый сегмент слишком короткий: {first_segment.duration_ms}ms")
        return None, {}
    
    # Вычислить границы извлекаемого сегмента
    target_duration_ms = client_duration_sec * 1000
    available_duration_ms = first_segment.duration_ms
    
    if available_duration_ms < target_duration_ms:
        # Берем весь сегмент
        segment_start_ms = first_segment.start_ms
        segment_end_ms = first_segment.end_ms
        actual_duration_ms = available_duration_ms
        logger.info(f"Сегмент короче {client_duration_sec}сек: {available_duration_ms/1000:.2f}сек")
    else:
        # Берем первые target_duration_ms миллисекунд
        segment_start_ms = first_segment.start_ms
        segment_end_ms = segment_start_ms + target_duration_ms
        actual_duration_ms = target_duration_ms
    
    # Перевести время в сэмплы
    segment_start_sample = int(segment_start_ms * sr / 1000)
    segment_end_sample = int(segment_end_ms * sr / 1000)
    
    # Извлечь сегмент
    segment = audio[segment_start_sample:segment_end_sample]
    
    if len(segment) == 0:
        logger.warning("Извлечен пустой сегмент")
        return None, {}
    
    # Метаданные сегмента
    segment_metadata = {
        "segment_start_ms": segment_start_ms,
        "segment_end_ms": segment_end_ms,
        "segment_duration_ms": actual_duration_ms,
        "segment_start_sample": segment_start_sample,
        "segment_end_sample": segment_end_sample,
        "segment_source": "first_segment",
        "original_vad_segment": {
            "start_ms": first_segment.start_ms,
            "end_ms": first_segment.end_ms,
            "duration_ms": first_segment.duration_ms
        },
        "target_duration_sec": client_duration_sec,
        "extraction_logic": f"first_{client_duration_sec}s_of_client_speech"
    }
    
    logger.info(f"Извлечен сегмент клиента: {segment_start_ms/1000:.2f}с → "
                f"{segment_end_ms/1000:.2f}с ({actual_duration_ms/1000:.2f}сек)")
    
    return segment, segment_metadata

# ====== ЧИСТЫЕ ФУНКЦИИ ДЛЯ ОБРАБОТКИ ======

async def extract_fingerprint_core(
    file_bytes: bytes,
    audio_md5: str,
    vad_sensitivity: int = VAD_MODE,
    use_cache: bool = True
) -> ExtractionResult:
    """
    Чистая функция извлечения отпечатка без HTTP оберток.
    Используется и для единичной, и для пакетной обработки.
    """
    start_time = time.perf_counter()
    
    try:
        # Проверка кеша
        if use_cache:
            cached = fingerprint_cache.get(audio_md5)
            if cached is not None:
                # Преобразуем кэшированный результат в ExtractionResult
                return ExtractionResult(
                    status=cached.get("status", "unknown"),
                    audio_metadata=AudioMetadata(
                        audio_md5=audio_md5,
                        segment_md5=cached.get("segment_md5"),
                        sample_rate=cached.get("sample_rate", 0),
                        duration_ms=cached.get("duration_ms", 0),
                        normalized=cached.get("normalized", False)
                    ),
                    fingerprint=cached.get("fingerprint"),
                    vad_result=None,  # Не восстанавливаем VAD из кеша для экономии
                    processing_time_ms=round((time.perf_counter() - start_time) * 1000, 2),
                    cached=True,
                    message="Retrieved from cache",
                    segment_metadata=cached.get("segment_metadata")  # ДОБАВЛЕНО
                )
        
        # Декодирование аудио
        try:
            audio, sr = load_and_normalize_audio(file_bytes)
            duration_ms = len(audio) / sr * 1000
        except ValueError as e:
            return ExtractionResult(
                status="error",
                audio_metadata=AudioMetadata(
                    audio_md5=audio_md5,
                    segment_md5=None,
                    sample_rate=0,
                    duration_ms=0,
                    normalized=False
                ),
                fingerprint=None,
                vad_result=None,
                processing_time_ms=round((time.perf_counter() - start_time) * 1000, 2),
                cached=False,
                message=str(e),
                error_details="Audio decoding failed"
            )
        
        # VAD анализ
        vad_result = detect_speech_segments_corrected(audio, sr, vad_sensitivity)
        
        # Случай "нет речи"
        if not vad_result.speech_detected:
            result = ExtractionResult(
                status="no_speech",
                audio_metadata=AudioMetadata(
                    audio_md5=audio_md5,
                    segment_md5=None,
                    sample_rate=sr,
                    duration_ms=duration_ms,
                    normalized=True
                ),
                fingerprint=None,
                vad_result=vad_result,
                processing_time_ms=round((time.perf_counter() - start_time) * 1000, 2),
                cached=False,
                message="No speech detected in audio"
            )
            
            # КОММЕНТАРИЙ: В блоке "нет речи" мы также кешируем результат, чтобы избежать
            # повторной обработки одинаковых аудиофайлов без речи.
            if use_cache:
                fingerprint_cache.put(audio_md5, {
                    "status": "no_speech",
                    "audio_md5": audio_md5,
                    "message": "No speech detected in audio",
                    "sample_rate": sr,
                    "duration_ms": duration_ms,
                    "normalized": True,
                    "vad_metadata": vad_result.to_dict(),
                    "segment_metadata": None  # Для согласованности с успешными результатами
                })
            
            return result
        
        # Извлечение речевого сегмента
        speech_segment, segment_metadata = extract_client_speech_segment(audio, sr, vad_result, client_duration_sec=2.0)
        if speech_segment is not None:
            # MD5 сегмента
            segment_md5 = compute_md5(speech_segment)
            
            # Извлечение эмбеддинга
            fingerprint = model_manager.encode_batch_safe([speech_segment])[0]
            
            # Формирование результата с метаданными сегмента
            result = ExtractionResult(
                status="success",
                audio_metadata=AudioMetadata(
                    audio_md5=audio_md5,
                    segment_md5=segment_md5,
                    sample_rate=sr,
                    duration_ms=duration_ms,
                    normalized=True
                ),
                fingerprint=fingerprint.tolist(),
                vad_result=vad_result,
                processing_time_ms=round((time.perf_counter() - start_time) * 1000, 2),
                cached=False,
                message="Speech detected and fingerprint extracted",
                segment_metadata=segment_metadata  # ДОБАВЛЕНО
            )
            
            # КОММЕНТАРИЙ: Успешные результаты кешируются здесь, а не в основном потоке ниже.
            # Это нужно для обеспечения согласованности: в кеше должны быть все метаданные сегмента.
            if use_cache:
                fingerprint_cache.put(audio_md5, {
                    "status": "success",
                    "audio_md5": audio_md5,
                    "segment_md5": segment_md5,
                    "fingerprint": fingerprint.tolist(),
                    "fingerprint_dim": len(fingerprint),
                    "sample_rate": sr,
                    "duration_ms": duration_ms,
                    "normalized": True,
                    "vad_metadata": vad_result.to_dict(),
                    "segment_metadata": segment_metadata  # Критически важно для детерминированности
                })
            
            return result
        else:
            return ExtractionResult(
                status="no_speech",
                audio_metadata=AudioMetadata(
                    audio_md5=audio_md5,
                    segment_md5=None,
                    sample_rate=sr,
                    duration_ms=duration_ms,
                    normalized=True
                ),
                fingerprint=None,
                vad_result=vad_result,
                processing_time_ms=round((time.perf_counter() - start_time) * 1000, 2),
                cached=False,
                message="Speech segments too short or invalid"
            )
        
    except Exception as e:
        error_time = round((time.perf_counter() - start_time) * 1000, 2)
        logger.error(f"Error in extract_fingerprint_core: {e}", exc_info=True)
        
        return ExtractionResult(
            status="error",
            audio_metadata=AudioMetadata(
                audio_md5=audio_md5,
                segment_md5=None,
                sample_rate=0,
                duration_ms=0,
                normalized=False
            ),
            fingerprint=None,
            vad_result=None,
            processing_time_ms=error_time,
            cached=False,
            message=f"Internal processing error: {str(e)}",
            error_details=traceback.format_exc()
        )

# ====== HTTP ЭНДПОИНТЫ ======

@app.post("/extract_fingerprint")
async def extract_fingerprint_endpoint(
    file: UploadFile = File(...),
    vad_sensitivity: int = VAD_MODE,
    use_cache: bool = True,
    background_tasks: BackgroundTasks = None
):
    """Основной эндпоинт для извлечения голосового отпечатка"""
    try:
        file_bytes = await file.read()
        if not file_bytes:
            return JSONResponse({
                "status": "error",
                "message": "Empty file uploaded",
                "processing_time_ms": 0
            })
        
        audio_md5 = compute_md5(file_bytes)
        result = await extract_fingerprint_core(file_bytes, audio_md5, vad_sensitivity, use_cache)
        
        # Фоновая очистка памяти
        if background_tasks:
            background_tasks.add_task(model_manager.cleanup_safe)
        
        # Преобразуем в словарь для JSONResponse
        result_dict = {
            "status": result.status,
            "audio_md5": result.audio_metadata.audio_md5,
            "segment_md5": result.audio_metadata.segment_md5,
            "fingerprint": result.fingerprint,
            "fingerprint_dim": len(result.fingerprint) if result.fingerprint else 0,
            "processing_time_ms": result.processing_time_ms,
            "cached": result.cached,
            "message": result.message,
            "sample_rate": result.audio_metadata.sample_rate,
            "duration_ms": result.audio_metadata.duration_ms
        }
        
        # ДОБАВЛЕНО: Основные данные по измерениям до эмбеддингов
        if result.vad_result:
            result_dict["vad_metadata"] = result.vad_result.to_dict()
            # Добавляем время начала и конца первого речевого сегмента (даже если он был обрезан до 2 секунд)
            if result.vad_result.segments:
                first_segment = result.vad_result.segments[0]
                result_dict["first_speech_start_ms"] = first_segment.start_ms
                result_dict["first_speech_end_ms"] = first_segment.end_ms
                result_dict["first_speech_duration_ms"] = first_segment.duration_ms
        
        # ДОБАВЛЕНО: Метаданные фактически извлеченного сегмента (2 секунды)
        # Проверяем, есть ли segment_metadata в результате (для успешных случаев)
        if hasattr(result, 'segment_metadata') and result.segment_metadata:
            result_dict["segment_metadata"] = result.segment_metadata
        elif hasattr(result, 'segment_metadata') and result.segment_metadata is not None:
            result_dict["segment_metadata"] = result.segment_metadata
        
        if result.error_details:
            result_dict["error_details"] = result.error_details
        
        return JSONResponse(content=result_dict)
        
    except Exception as e:
        logger.error(f"Endpoint error: {e}", exc_info=True)
        return JSONResponse({
            "status": "error",
            "message": f"Endpoint error: {str(e)}",
            "processing_time_ms": 0
        })

@app.post("/extract_fingerprint_batch")
async def extract_fingerprint_batch(
    files: List[UploadFile] = File(...),
    vad_sensitivity: int = VAD_MODE,
    use_cache: bool = True
):
    """Пакетная обработка файлов с оптимизацией"""
    start_time = time.perf_counter()
    
    # Проверка размера батча
    if len(files) > 1000:
        logger.warning(f"Слишком большой батч: {len(files)} файлов")
        return JSONResponse({
            "status": "error",
            "message": f"Batch too large: {len(files)} files. Maximum is 1000.",
            "processing_time_ms": round((time.perf_counter() - start_time) * 1000, 2)
        })
    
    if len(files) == 0:
        logger.warning("Получен пустой батч")
        return JSONResponse({
            "status": "error",
            "message": "Empty batch received",
            "processing_time_ms": round((time.perf_counter() - start_time) * 1000, 2)
        })
    
    logger.info(f"Начата обработка батча из {len(files)} файлов")
    
    try:
        results = []
        for file in files:
            file_bytes = await file.read()
            if not file_bytes:
                results.append({
                    "status": "error",
                    "message": "Empty file",
                    "processing_time_ms": 0
                })
                continue
            
            audio_md5 = compute_md5(file_bytes)
            result = await extract_fingerprint_core(file_bytes, audio_md5, vad_sensitivity, use_cache)
            
            # Преобразуем в словарь
            result_dict = {
                "status": result.status,
                "audio_md5": result.audio_metadata.audio_md5,
                "segment_md5": result.audio_metadata.segment_md5,
                "processing_time_ms": result.processing_time_ms,
                "cached": result.cached,
                "message": result.message,
                "filename": file.filename
            }
            
            if result.fingerprint:
                result_dict["fingerprint_dim"] = len(result.fingerprint)
            
            results.append(result_dict)
        
        total_time = round((time.perf_counter() - start_time) * 1000, 2)
        
        # Статистика
        success_count = sum(1 for r in results if r.get("status") == "success")
        no_speech_count = sum(1 for r in results if r.get("status") == "no_speech")
        error_count = sum(1 for r in results if r.get("status") == "error")
        cached_count = sum(1 for r in results if r.get("cached", False))
        
        logger.info(f"Батч обработан: {success_count} успешно, {no_speech_count} без речи, "
                   f"{error_count} ошибок, {cached_count} из кеша")
        
        return JSONResponse({
            "status": "success",
            "total_files": len(files),
            "successful": success_count,
            "no_speech": no_speech_count,
            "errors": error_count,
            "cached": cached_count,
            "processing_time_ms": total_time,
            "avg_time_per_file": round(total_time / len(files), 2),
            "results": results
        })
        
    except Exception as e:
        total_time = round((time.perf_counter() - start_time) * 1000, 2)
        logger.error(f"Batch processing failed: {e}", exc_info=True)
        return JSONResponse({
            "status": "error",
            "message": f"Batch processing failed: {str(e)}",
            "processing_time_ms": total_time
        })

@app.get("/cache/info")
async def get_cache_info():
    """Информация о кеше"""
    stats = fingerprint_cache.stats()
    return {
        "status": "success",
        "cache_stats": stats,
        "model_device": model_manager.device,
        "model_embedding_dim": model_manager.embedding_dim,
        "max_batch_size": MAX_BATCH_SIZE,
        "min_segment_duration_sec": MIN_SEGMENT_DURATION
    }

@app.post("/cache/clear")
async def clear_cache_endpoint():
    """Очистка кеша"""
    fingerprint_cache.clear()
    model_manager.cleanup_safe()
    return {"status": "success", "message": "Cache and GPU memory cleared"}

@app.get("/health")
async def health_check():
    """Проверка здоровья сервиса"""
    return {
        "status": "healthy",
        "service": "ECAPA-TDNN Fingerprint Service",
        "version": "2.1.0",
        "timestamp": time.time(),
        "cache_size": fingerprint_cache.stats()["size"],
        "gpu_available": torch.cuda.is_available(),
        "model_loaded": model_manager.model is not None,
        "embedding_dim": model_manager.embedding_dim
    }

# ====== ЗАПУСК СЕРВИСА ======

if __name__ == "__main__":
    logger.info("\n" + "="*60)
    logger.info("🚀 ECAPA-TDNN Fingerprint Service v2.1.0")
    logger.info("="*60)
    logger.info(f"✅ LRU кеш: {MAX_CACHE_SIZE} записей")
    logger.info(f"✅ Размерность эмбеддинга: {model_manager.embedding_dim}")
    logger.info(f"✅ Минимальная длительность сегмента: {MIN_SEGMENT_DURATION}сек")
    logger.info("="*60)
    
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
        timeout_keep_alive=60,
        limit_concurrency=50,
        limit_max_requests=10000
    )

# ------------------ Команда запуска ------------------
# docker run -p 8000:8000 voice_fingerprint:latest
# uvicorn o_fingerprint_service_real_ecapa:app --host 0.0.0.0 --port 8000