# ----------------- STAGE 1: BUILD -----------------
FROM python:3.11-slim AS builder

# Установим системные зависимости для сборки аудио-библиотек
RUN apt-get update && apt-get install -y \
    build-essential \
    libsndfile1 \
    ffmpeg \
 && rm -rf /var/lib/apt/lists/*

# Копируем requirements
COPY requirements.txt /app/requirements.txt
WORKDIR /app

# Устанавливаем зависимости
RUN pip install --no-cache-dir -r requirements.txt

# ----------------- STAGE 2: RUNTIME -----------------
FROM python:3.11-slim
WORKDIR /app

# Копируем зависимости из builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Копируем код проекта
COPY . /app

# Экспонируем порт FastAPI
EXPOSE 8000

# Команда запуска FastAPI
CMD ["uvicorn", "o_fingerprint_service_real_ecapa:app", "--host", "0.0.0.0", "--port", "8000"]
