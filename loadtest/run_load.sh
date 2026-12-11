#!/usr/bin/env bash
# нагрузочный тест опубликованного образа: 1 и 4 процесса uvicorn, 1/10/50 пользователей по 30 секунд
# set -euo pipefail: остановиться при первой ошибке и при обращении к несуществующей переменной
set -euo pipefail
IMAGE=${IMAGE:-ghcr.io/ddfedorovds/cancer-oip:0.1.0}
OUT=loadtest/results
mkdir -p "$OUT"
# trap ... EXIT: при любом завершении скрипта удалить контейнер, даже если что-то упало
trap 'docker rm -f oip-load >/dev/null 2>&1 || true' EXIT

for W in 1 4; do
  # команда после имени образа заменяет CMD из Dockerfile: тот же uvicorn, но с W процессами
  docker run -d --rm --name oip-load -p 127.0.0.1:8080:8080 --cpus=4 --memory=16g "$IMAGE" \
    uvicorn app.main:app --host 0.0.0.0 --port 8080 --workers "$W" --timeout-graceful-shutdown 10
  # ждать готовности до 30 секунд
  for i in $(seq 1 30); do curl -sf localhost:8080/v2/health/ready >/dev/null && break; sleep 1; done
  for U in 1 10 50; do
    echo "=== процессов uvicorn: $W, пользователей: $U ==="
    # --headless: без веб-интерфейса; -u: пользователей; -r: сколько запускать в секунду; -t: длительность
    # --csv: куда писать статистику; --only-summary: печатать только итог; --processes 4: 4 процесса генератора
    uv run locust -f loadtest/locustfile.py --headless -u "$U" -r "$U" -t 30s \
      --host http://localhost:8080 --csv "$OUT/w${W}_u${U}" --only-summary --processes 4
  done
  docker stop oip-load
done

uv run python loadtest/report.py
