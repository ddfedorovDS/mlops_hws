# MLOps, НИУ ВШЭ: сервис инференса по Open Inference Protocol

![ci](https://github.com/ddfedorovDS/mlops_hws/actions/workflows/ci.yml/badge.svg)

Домашнее задание 1: модель с Hugging Face → ONNX → веб-сервис по [Open Inference Protocol](https://github.com/kserve/open-inference-protocol) (REST) → Docker-образ → CI/CD → публичный registry → нагрузочный тест.
Домашнее задание 2 (Kubernetes) — раздел «ДЗ 2: Kubernetes» в конце файла, манифесты в `k8s/`.

## Коротко

| | |
|---|---|
| Образ | `ghcr.io/ddfedorovds/cancer-oip:0.1.0` (публичный) |
| Digest | `sha256:612bda1c76a9e95be2524ac80889836774a76c44e2cc3d49b9277726330af699` |
| Модель | `cancer-tree`: DecisionTreeClassifier, рак груди, 30 числовых признаков, переведён в ONNX |
| Протокол | Open Inference Protocol v2, REST, порт 8080 |
| Размер в registry | около 99 МБ |

## Запуск

~~~bash
docker run --rm -p 8080:8080 ghcr.io/ddfedorovds/cancer-oip:0.1.0

curl localhost:8080/v2/models/cancer-tree
curl -X POST localhost:8080/v2/models/cancer-tree/infer \
  -H 'Content-Type: application/json' -d @examples/infer_request.json
~~~

Ответ на пример (`examples/infer_request.json`, три строки из `example_input` модели): `label` = `[0, 1, 0]`, `probabilities` = `[1.0, 0.0, 0.0, 1.0, 1.0, 0.0]` (по две вероятности на строку: класс 0 и класс 1).

## API

| Метод и путь | Что делает |
|---|---|
| `GET /v2/health/live` | процесс жив: `{"live": true}` |
| `GET /v2/health/ready` | модель загружена: `{"ready": true}`, иначе 503 |
| `GET /v2` | метаданные сервера: имя, версия |
| `GET /v2/models/cancer-tree` | метаданные модели: входы, выходы, типы, формы |
| `GET /v2/models/cancer-tree/ready` | готовность модели |
| `POST /v2/models/cancer-tree/infer` | инференс |

Все пути модели есть и в варианте с версией: `/v2/models/cancer-tree/versions/<версия>/...` (версия 1 у образов 0.1.0 и 0.2.0, версия 2 у 0.3.0). Схема API — `GET /openapi.json`, интерактивно — `/docs`.

- Вход: `input`, `FP32`, форма `[-1, 30]`; `data` плоский (row-major) или вложенный по строкам; от 1 до 1024 строк за запрос.
- Выходы: `label` (`INT64`, `[-1]`; 0 — злокачественная, 1 — доброкачественная) и `probabilities` (`FP32`, `[-1, 2]`). Можно запросить только нужные через `outputs`.
- Любой неверный запрос — `400` и `{"error": "..."}` до вызова модели: не тот тип или имя входа, несовпадение формы и числа значений, не числа, `NaN` и бесконечности, значения вне диапазона FP32, неизвестное имя модели или версии.
- Настройки — переменные окружения: `MODEL_NAME`, `MODEL_PATH`, `MODEL_VERSION`, `SERVER_VERSION`.

## Модель и её проверка

- Источник: [scikit-learn/cancer-prediction-trees](https://huggingface.co/scikit-learn/cancer-prediction-trees), ревизия `42ec3e776b54c79057eddc0bf52b5dd1975cd440`, SHA256 `model.pkl` `63d7dab53252fa382eef394c93d5768be35eacbb0416ca85fa125386b52e8a16`.
- Пикл проверен без загрузки (`convert/inspect_pickle.py`): сохранён через joblib, протокол 3, импорты только из sklearn, numpy и joblib. Версия sklearn — 0.24.1; в `config.json` модели она не указана и найдена в самом артефакте.
- Конвертация (`convert/`, Python 3.9 + sklearn 0.24.1 + skl2onnx 1.16, версии закреплены в `convert/uv.lock`): вход FP32, как и в самих деревьях sklearn. SHA256 `model/model.onnx` — `f0979a704d57a9e8b87af527081b881ea8fda9162387aa78bfd9d04e5c04c4fe`.
- Сверка: ONNX на onnxruntime 1.32 и сервис по HTTP совпадают с sklearn на всех 569 строках датасета (`model/reference.npz`).
- Замечания:
  - в карточке модели указана подрезка дерева (CCP), но `ccp_alpha = 0.0`;
  - дерево выращено до чистых листьев, поэтому вероятности только 0 и 1, модель некалибрована;
  - доля верных ответов 0.9842 на всех 569 строках — не оценка качества: модель видела часть этих строк при обучении.

## Конвейер CI/CD

`.github/workflows/ci.yml`, при каждом push и pull request:

1. `test`: окружение строго по `uv.lock`, 24 теста (метаданные, сверка 569 строк с sklearn через HTTP, 18 видов неверных запросов, мини-фаззер на 500 случайных запросов), проверка, что `requirements.txt` совпадает с `uv.lock`.
2. `image`: сборка образа, запуск и проверка ответа и размера (меньше 1 ГБ), публикация в GHCR (теги `sha-<коммит>` и версия по git-тегу `v*`), SBOM в артефактах запуска. Для git-тега версия в `GET /v2` обязана совпадать с тегом, иначе образ не публикуется.

## Нагрузочный тест

Locust, контейнер с `--cpus=4 --memory=16g`. Подробности и выводы — в [`loadtest/REPORT.md`](loadtest/REPORT.md).

| Процессов uvicorn | Пользователей | RPS | p99, мс |
|---|---|---|---|
| 1 | 50 | 764 | 110 |
| 4 | 50 | 1945 | 48 |

Ошибок — 0 на 177 тысячах запросов.

## Состав образа

- База: `python:3.13-slim`, закреплена по digest; запуск не от root (uid 10001).
- Прямые зависимости: `fastapi`, `uvicorn`, `onnxruntime`, `numpy`. Остальные Python-пакеты в образе — их транзитивные зависимости: `pydantic`, `pydantic-core`, `starlette`, `anyio`, `h11`, `click`, `idna`, `typing-extensions`, `typing-inspection`, `annotated-types`, `annotated-doc`, `opentelemetry-api` (от fastapi), `protobuf`, `flatbuffers`, `packaging` (от onnxruntime). Плюс `pip` из базового образа; в версии 0.2.0 он удалён (сверху лёг слой с пометкой удаления, поэтому размер образа не изменился).
- Устанавливаются по `requirements.txt` с хэшами (`pip --require-hashes`).
- `pytest`, `httpx2`, `locust`, sklearn и skl2onnx в образ не входят.

## Структура

~~~text
app/main.py              сервис
model/                   model.onnx, metadata.json (паспорт модели), reference.npz (эталон sklearn)
convert/                 проверка пикла и конвертация (отдельное окружение Python 3.9)
tests/                   автотесты
examples/                пример запроса
loadtest/                сценарий, скрипт прогона, результаты, REPORT.md
Dockerfile, requirements.txt, pyproject.toml, uv.lock
.github/workflows/ci.yml
~~~

## Как воспроизвести

~~~bash
uv sync && uv run pytest                            # тесты сервиса
docker build -t cancer-oip:dev .                    # образ
cd convert && uv sync && uv run python inspect_pickle.py && uv run python convert.py   # конвертация
bash loadtest/run_load.sh                           # нагрузочный тест (из корня репозитория)
~~~

## ДЗ 2: Kubernetes

Сервис из ДЗ 1 в локальном кластере kind. Манифесты — в `k8s/`, параметры для скрипта проверки — в `check.yaml`. Namespace в манифестах не указан: проверка применяет их в своём.

| Файл | Объект | Что делает |
|---|---|---|
| `k8s/01-configmap.yaml` | ConfigMap `inference-config` | `MODEL_NAME=cancer-tree`, `MODEL_PATH=/models/model.onnx` |
| `k8s/02-pvc.yaml` | PVC `inference-data` | диск 100Mi для файлов модели |
| `k8s/03-job.yaml` | Job `model-download` | скачивает `model.onnx` с git-тега `v0.1.0`, сверяет SHA256, пишет на PVC; если верный файл уже есть, не качает |
| `k8s/04-deployment.yaml` | Deployment `inference` | 2 реплики, образ по digest, requests 250m/128Mi, limits 1 CPU/256Mi, readiness и liveness, том `/models` только для чтения |
| `k8s/05-service.yaml` | Service `inference` | ClusterIP, порт 8080 |
| `k8s/06-hpa.yaml` | HPA `inference` | от 2 до 3 реплик, цель 70% CPU от requests |

### Запуск

~~~bash
kind create cluster --config cluster/kind.yaml          # kind v0.33.0, Kubernetes 1.34.11
# metrics-server для HPA; в kind сертификаты kubelet самоподписанные, отсюда флаг --kubelet-insecure-tls
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/download/v0.9.0/components.yaml
kubectl patch deployment metrics-server -n kube-system --type json \
  -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'

kubectl create namespace hw2
kubectl apply -n hw2 -f k8s/
kubectl -n hw2 wait --for=condition=complete job/model-download --timeout=300s
kubectl -n hw2 rollout status deployment/inference --timeout=180s

kubectl -n hw2 port-forward service/inference 8080:8080 &
curl -X POST localhost:8080/v2/models/cancer-tree/infer \
  -H 'Content-Type: application/json' -d @examples/infer_request.json
~~~

Внутри кластера сервис доступен по имени `inference` (полное имя `inference.<namespace>.svc.cluster.local`, порт 8080).

### Версии образа, обновление и откат

| Версия | Digest | Чем отличается |
|---|---|---|
| 0.1.0 | `sha256:612bda1c76a9e95be2524ac80889836774a76c44e2cc3d49b9277726330af699` | в манифестах; `GET /v2` → `"version": "0.1.0"` |
| 0.2.0 | `sha256:4a5c8f6d30e9f526d3b4b9d132d262d268de60efc4f0f2aa388b1dfdf67d2dbe` | `GET /v2` → `"version": "0.2.0"`; pip удалён из образа |
| 0.3.0 | `sha256:dd17a12d224d8d23f67283028377ecd0be0d21fb8f35e4308f58b881826a8592` | `GET /v2` отвечает `"version": "0.3.0"`; метаданные модели `GET /v2/models/cancer-tree` отвечают `"versions": ["2"]`, у 0.1.0 и 0.2.0 было `["1"]` |

Программа проверки курса при обновлении сравнивает метаданные модели, а не сервера. У 0.1.0 и 0.2.0 они одинаковые, поэтому в `check.yaml` для обновления указан 0.3.0.

~~~bash
kubectl set image deployment/inference server=ghcr.io/ddfedorovds/cancer-oip:0.3.0@sha256:dd17a12d224d8d23f67283028377ecd0be0d21fb8f35e4308f58b881826a8592
kubectl rollout status deployment/inference
kubectl rollout undo deployment/inference
~~~

### Проверка HPA под нагрузкой

Генератор нагрузки `loadtest/hpa_load.py` запускается отдельным подом внутри кластера и 2 минуты шлёт в Service запросы по 200 строк в 8 потоков:

~~~bash
kubectl -n hw2 run hpa-load --restart=Never \
  --image="$(kubectl -n hw2 get deploy inference -o jsonpath='{.spec.template.spec.containers[0].image}')" \
  --command -- python -c "$(cat loadtest/hpa_load.py)"
kubectl -n hw2 get hpa inference -w      # реплик станет 3; через 1–2 минуты после конца нагрузки снова 2 (Ctrl+C — выйти)
kubectl -n hw2 logs hpa-load             # итог: число запросов и ошибок
kubectl -n hw2 delete pod hpa-load
~~~

### Что проверено вручную (12.12.2026)

- Обе реплики готовы через 8 секунд после применения; в EndpointSlice Service оба пода.
- Из отдельного пода имя `inference` разрешается в ClusterIP, инференс отвечает `[0, 1, 0]`; через port-forward работают метаданные и инференс.
- Смена `MODEL_NAME` в ConfigMap и `kubectl rollout restart` → новое имя в метаданных, старое отвечает 400.
- Job отработал один раз, примерно за 20 секунд. Под, созданный после удаления реплики, видит тот же файл (то же время записи и SHA256), Job при этом не перезапускался. Запись в `/models` из пода запрещена.
- После удаления пода Deployment возвращается к 2/2 примерно за 8 секунд; в событиях видно, что readiness не пускала трафик, пока uvicorn не поднялся.
- Обновление 0.1.0 → 0.2.0 и откат подтверждены по `GET /v2`, причины записаны в `kubectl rollout history`.
- 25.12.2026: программа проверки курса, пробный прогон с `-no-upload`: 12 из 13 баллов. Обновление проверено на 0.1.0 и 0.3.0; не сделано только доп. задание с базой признаков.
- HPA: под нагрузкой из `loadtest/hpa_load.py` (418 запросов в секунду по 200 строк) реплик стало 3 примерно через 30 секунд; через 75 секунд после снятия нагрузки снова 2. CPU пода под нагрузкой 750–930m, память 50–55Mi.

### Решения и ограничения

- PVC `ReadWriteOnce`: на одноузловом кластере его делят все поды. В многоузловом понадобится хранилище с `ReadOnlyMany` или привязка подов к одному узлу.
- `scaleDown.stabilizationWindowSeconds: 60` вместо 300 по умолчанию, чтобы проверка не ждала 5 минут. В проде такое короткое окно приводит к частой смене числа реплик.
- В Deployment оставлено `replicas: 2`, как требует условие. `kubectl apply` сбрасывает число реплик к 2, дальше им снова управляет HPA.
- Ключи `check.yaml` восстановлены по самой программе проверки: шаблона от курса не было, а неизвестные ключи программа отклоняет.
- Образы 0.1.0, 0.2.0 и 0.3.0 содержат варианты linux/amd64 и linux/arm64 (Mac на чипах M1–M4). У 0.1.0 и 0.2.0 вариант arm64 добавлен workflow `add-arm64` из исходников тех же git-тегов, вариант amd64 не пересобирался; 0.3.0 CI сразу собрал под обе архитектуры.
- Версия модели 2 в образе 0.3.0 означает только номер: файл модели тот же. Номер задан в образе (`MODEL_VERSION`), а файл кладёт на PVC Job, поэтому номер описывает образ, а не файл. Надёжнее выводить версию из SHA256 файла модели.
- Доп. задание с базой признаков не делалось.

### Самопроверка

`bash scripts/selfcheck_hw2.sh` повторяет критерии проверки в новом namespace `hw2-check`: применяет `k8s/`, проверяет реплики, DNS, port-forward, ConfigMap, PVC и Job, пробы, обновление и откат, метрики HPA, а в конце удаляет namespace (`KEEP=1` оставляет его). Нагрузку для проверки HPA даёт `loadtest/hpa_load.py`.
