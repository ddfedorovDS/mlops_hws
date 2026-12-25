# базовый образ: Debian slim с Python 3.13, закреплён по digest (тег сам по себе плавающий)
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

# PYTHONDONTWRITEBYTECODE: не писать .pyc; PYTHONUNBUFFERED: логи сразу в вывод, без буфера;
# OMP_NUM_THREADS=1: библиотеки вычислений не плодят потоки; MODEL_*: настройки сервиса
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MODEL_NAME=cancer-tree \
    MODEL_PATH=/app/model/model.onnx \
    MODEL_VERSION=2 \
    SERVER_VERSION=0.3.0

# рабочая папка внутри образа; дальше все пути относительно /app
WORKDIR /app

# сначала только список зависимостей: этот слой кэшируется, пока requirements.txt не изменится
COPY requirements.txt .
# --require-hashes: ставить только пакеты с совпавшим хэшем; --no-cache-dir: не хранить кэш pip в образе
# pip нужен только для установки: после неё удаляем его из образа (меньше инструментов для атакующего, чище SBOM)
RUN pip install --no-cache-dir --require-hashes -r requirements.txt \
    && pip uninstall --yes pip

# код и модель — после зависимостей: их правка не заставит переустанавливать библиотеки
COPY app/ app/
COPY model/model.onnx model/model.onnx

# пользователь без прав администратора; --no-create-home: домашняя папка не нужна
RUN useradd --uid 10001 --no-create-home app
USER 10001

# документирует порт; публикуется он флагом -p при запуске
EXPOSE 8080

# один процесс uvicorn; 0.0.0.0 — принимать подключения не только изнутри контейнера
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--timeout-graceful-shutdown", "10"]
