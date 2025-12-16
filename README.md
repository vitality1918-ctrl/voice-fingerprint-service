Voice Fingerprint Extraction Service

ECAPA-TDNN + Strict WebRTC VAD

1. Назначение модуля

Данный сервис предназначен для:

детекции речи в аудиофайлах (строгий VAD),

извлечения стабильного голосового fingerprint,

кэшируемой генерации embedding-векторов для:

кластеризации,

поиска похожих голосов,

speaker verification / diarization (off-line).

Сервис спроектирован как независимый HTTP-микросервис, готовый к:

локальному использованию,

Docker-развёртыванию,

интеграции в общее backend-приложение.

2. Архитектура (high-level)
┌────────────┐
│  Client    │
│ (curl/web) │
└─────┬──────┘
      │ POST /extract_fingerprint
      ▼
┌──────────────────────────────┐
│ FastAPI Service               │
│                              │
│ 1. Audio load (librosa)       │
│ 2. Strict WebRTC VAD          │
│ 3. Speech segment selection   │
│    (first 2s of real speech)  │
│ 4. ECAPA-TDNN embedding       │
│ 5. Fingerprint validation     │
│ 6. MD5 + cache check          │
└──────────────┬───────────────┘
               ▼
        JSON response

Ограничения:

Один голос на входе (single-speaker assumption).

Диаризация и обработка фонового шума отсутствуют.

1. Запуск сервиса
1.1 Локальный запуск через Python
# Активируем виртуальное окружение
source venv/bin/activate

# Запуск сервиса
uvicorn o_fingerprint_service_real_ecapa:app --host 0.0.0.0 --port 8000 --reload


Swagger UI доступен по адресу:

http://127.0.0.1:8000/docs

1.2 Через Docker
Сборка образа
docker build -t voice_fingerprint:latest .

Запуск контейнера
docker run -p 8000:8000 voice_fingerprint:latest


При первом запуске скачиваются веса модели ECAPA-TDNN (~300 МБ).

Совет: Если используется VPN или WSL, убедитесь, что контейнер видит registry-1.docker.io.

2. API
POST /extract_fingerprint

Извлечение fingerprint из аудиофайла.

Параметры (multipart/form-data):

Поле	Тип	Описание
file	file	WAV-файл аудио

Пример запроса:

curl -X POST "http://127.0.0.1:8000/extract_fingerprint" \
  -F "file=@sample.wav"


Успешный ответ (speech detected):

{
  "status": "success",
  "audio_md5": "b9232b5395df2fc3ffcc1c2923206633",
  "segment_md5": "2c9d6834d49635d378c542d9e7efd2cf",
  "speech_start_sec": 0.12,
  "speech_end_sec": 2.12,
  "fingerprint": [0.001, 0.123, ...],
  "processing_time_ms": 445.5,
  "message": "speech detected",
  "cached": false
}


Если речь не обнаружена:

{
  "status": "success",
  "message": "no speech detected",
  "cached": false
}


Пояснение полей:

speech_start_sec / speech_end_sec — границы первых 2 секунд речи.

segment_md5 — MD5 сегмента, строго по выделенным 2 секундам.

cached — true, если fingerprint уже вычислялся ранее.

3. Тестирование

Пример структуры тестовой директории:

data_test/
├── 11/
│   ├── sample1.wav
│   └── sample2.wav
├── 12/
│   └── sample3.wav


Скрипт для пакетного теста:

import requests, os

BASE_URL = "http://127.0.0.1:8000/extract_fingerprint"

for folder in sorted(os.listdir("data_test")):
    folder_path = os.path.join("data_test", folder)
    for file in os.listdir(folder_path):
        if file.endswith(".wav"):
            with open(os.path.join(folder_path, file), "rb") as f:
                r = requests.post(BASE_URL, files={"file": f})
                print(folder, file, r.json())

4. Работа с Docker, WSL и VPN

В WSL убедитесь, что /etc/resolv.conf содержит корректные DNS-сервера (например, 8.8.8.8, 8.8.4.4).

В Docker Desktop включите IPv4 и режим DNS Auto или No Filtering.

Проверка доступности Docker Hub из контейнера:

docker run --rm alpine ping -c 4 registry-1.docker.io


Если контейнер не может достучаться до registry-1.docker.io, настройте прокси или VPN так, чтобы WSL и Docker Desktop видели интернет.

5. Поддержка и отладка

Логи сервис выводит в консоль при запуске.

Проверка работы VAD: сравнивать speech_start_sec / speech_end_sec с реальным аудио.

Для ускорения повторных запросов используйте кэширование.