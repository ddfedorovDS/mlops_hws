# loadtest/report.py
# собирает CSV locust из loadtest/results в таблицу и пишет loadtest/REPORT.md
import csv
import os
import platform
import subprocess
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
IMAGE = os.environ.get('IMAGE', 'ghcr.io/ddfedorovds/cancer-oip:0.1.0')


def cpu_model():
    # строка 'model name' из /proc/cpuinfo — процессор машины, на которой шёл тест
    for line in Path('/proc/cpuinfo').read_text().splitlines():
        if line.startswith('model name'):
            return line.split(':', 1)[1].strip()
    return platform.processor()


def image_digest():
    # digest образа, на котором шёл тест; если docker недоступен — пустая строка
    try:
        out = subprocess.run(['docker', 'image', 'inspect', '--format', '{{index .RepoDigests 0}}', IMAGE],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return ''


rows = []
for workers in (1, 4):
    for users in (1, 10, 50):
        path = RESULTS / f'w{workers}_u{users}_stats.csv'
        if not path.exists():
            continue
        with path.open() as f:
            # DictReader: каждая строка CSV — словарь {заголовок: значение}; берём итоговую строку
            agg = [r for r in csv.DictReader(f) if r['Name'] == 'Aggregated'][0]
        n = int(agg['Request Count'])
        fails = int(agg['Failure Count'])
        rps = float(agg['Requests/s'])
        avg_ms = float(agg['Average Response Time'])
        little = rps * avg_ms / 1000                       # закон Литтла: L = λ·W, должно быть близко к числу пользователей
        rows.append(f"| {workers} | {users} | {rps:.0f} | {agg['50%']} | {agg['95%']} | {agg['99%']} "
                    f"| {float(agg['Max Response Time']):.0f} | {100 * fails / max(n, 1):.2f}% | {little:.1f} |")

report = f"""# Нагрузочный тест сервиса инференса

Дата: {date.today().isoformat()}. Образ: `{image_digest() or IMAGE}`.
Машина: {cpu_model()}, {os.cpu_count()} логических ядер; контейнер ограничен как у проверяющего: `--cpus=4 --memory=16g`.

## Метод

- Инструмент: Locust (`loadtest/locustfile.py`), 4 процесса генератора на той же машине.
- Запрос: `examples/infer_request.json` (3 строки × 30 признаков) на `POST /v2/models/cancer-tree/infer`.
- Пользователи шлют запросы подряд без пауз (замкнутая нагрузка); каждая точка — 30 секунд.
- Две конфигурации сервиса: 1 процесс uvicorn (как в образе по умолчанию) и 4 процесса (`--workers 4`).
- Задержка — перцентили p50, p95, p99 в миллисекундах, не среднее.

## Результаты

| Процессов uvicorn | Пользователей | RPS | p50, мс | p95, мс | p99, мс | max, мс | Ошибки | L = λ·W |
|---|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

Последний столбец — проверка законом Литтла: среднее число запросов в системе = RPS × среднее время ответа.
При замкнутой нагрузке без пауз оно должно быть близко к числу пользователей.

## Выводы

(заполняются по результатам)
"""
(HERE / 'REPORT.md').write_text(report)
print(report)
