#!/usr/bin/env bash
# самопроверка ДЗ 2: повторяет критерии скрипта курса в новом временном namespace
# запуск из корня репозитория: bash scripts/selfcheck_hw2.sh [namespace]; KEEP=1 — не удалять namespace в конце
set -Eeuo pipefail          # -E: ловушка ERR срабатывает и внутри функций

NS=${1:-hw2-check}
IMG1=ghcr.io/ddfedorovds/cancer-oip:0.1.0@sha256:612bda1c76a9e95be2524ac80889836774a76c44e2cc3d49b9277726330af699
IMG2=ghcr.io/ddfedorovds/cancer-oip:0.3.0@sha256:dd17a12d224d8d23f67283028377ecd0be0d21fb8f35e4308f58b881826a8592
K="kubectl -n $NS"          # все команды kubectl в проверочном namespace
PF_PID=''

# при любой ошибке: напечатать строку, на которой упали
trap 'echo "ПРОВАЛ: строка $LINENO"' ERR
# при выходе: закрыть туннель port-forward, если открыт
trap '[ -n "$PF_PID" ] && kill "$PF_PID" 2>/dev/null; true' EXIT

# достать поле из JSON на входе: jget "['outputs'][0]['data']"
jget() { python3 -c "import json, sys; print(json.load(sys.stdin)$1)"; }

# поднять туннель к Service на localhost:18080 и дождаться ответа
pf_start() {
  $K port-forward service/inference 18080:8080 >/tmp/pf-check.log 2>&1 &
  PF_PID=$!
  for i in $(seq 1 30); do curl -sf localhost:18080/v2/health/ready >/dev/null && return 0; sleep 0.5; done
  cat /tmp/pf-check.log
  return 1
}
pf_stop() { kill "$PF_PID" 2>/dev/null || true; wait "$PF_PID" 2>/dev/null || true; PF_PID=''; }

# дождаться, пока подов сервиса станет ровно два (старые успели завершиться)
wait_two_pods() {
  $K rollout status deployment/inference --timeout=180s >/dev/null
  for i in $(seq 1 60); do
    [ "$($K get pods -l app=inference --no-headers | wc -l)" = 2 ] && break
    sleep 1
  done
  [ "$($K get pods -l app=inference --no-headers | wc -l)" = 2 ]
  $K wait --for=condition=Ready pod -l app=inference --timeout=120s >/dev/null
}
pods() { $K get pods -l app=inference -o jsonpath='{.items[*].metadata.name}'; }

# инференс изнутри конкретного пода (запрос к самому себе на localhost)
infer_in_pod() {
  $K exec -i "$1" -- python -c "
import json, sys, urllib.request
req = urllib.request.Request('http://localhost:8080/v2/models/cancer-tree/infer', data=sys.stdin.buffer.read(), headers={'Content-Type': 'application/json'})
print(json.load(urllib.request.urlopen(req, timeout=5))['outputs'][0]['data'])
" < examples/infer_request.json
}

echo "== 0. кластер и права"
echo "контекст: $(kubectl config current-context)"
test "$(kubectl auth can-i '*' '*' --all-namespaces)" = yes
echo 'OK: права администратора кластера'

echo "== применение манифестов в новом namespace $NS"
kubectl delete namespace "$NS" --ignore-not-found --wait=true
kubectl create namespace "$NS"
$K apply -f k8s/
$K wait --for=condition=complete job/model-download --timeout=300s
wait_two_pods

echo "== 1. реплики, образ, ресурсы"
test "$($K get deploy inference -o jsonpath='{.status.readyReplicas}')" = 2
$K get deploy inference -o jsonpath='{.spec.template.spec.containers[0].image}' | grep -q '@sha256:'
$K get deploy inference -o jsonpath='{.spec.template.spec.containers[0].resources}'; echo
echo 'OK: 2 готовые реплики, образ по digest, ресурсы заданы'

echo "== 2. DNS из отдельного пода и port-forward"
out=$($K run dns-check --rm -i --restart=Never --image="$IMG1" --command -- python -c "
import json, socket, sys, urllib.request
print('inference ->', socket.gethostbyname('inference'))
base = 'http://inference:8080'
meta = json.load(urllib.request.urlopen(base + '/v2/models/cancer-tree', timeout=5))
req = urllib.request.Request(base + '/v2/models/cancer-tree/infer', data=sys.stdin.buffer.read(), headers={'Content-Type': 'application/json'})
out = json.load(urllib.request.urlopen(req, timeout=5))
assert meta['name'] == 'cancer-tree' and out['outputs'][0]['data'] == [0, 1, 0]
print('DNS_OK')
" < examples/infer_request.json) || { echo "$out"; false; }
echo "$out" | grep -E 'inference ->|DNS_OK'
echo "$out" | grep -q DNS_OK
pf_start
test "$(curl -sf localhost:18080/v2/models/cancer-tree | jget "['name']")" = cancer-tree
test "$(curl -sf -X POST localhost:18080/v2/models/cancer-tree/infer -H 'Content-Type: application/json' -d @examples/infer_request.json | jget "['outputs'][0]['data']")" = '[0, 1, 0]'
pf_stop
echo 'OK: DNS из отдельного пода, метаданные и инференс через port-forward'

echo "== 3. MODEL_NAME и MODEL_PATH из ConfigMap"
test "$($K exec deploy/inference -- printenv MODEL_PATH)" = /models/model.onnx
$K patch configmap inference-config --type merge -p '{"data":{"MODEL_NAME":"cancer-tree-check"}}'
$K rollout restart deployment/inference
wait_two_pods
pf_start
test "$(curl -sf localhost:18080/v2/models/cancer-tree-check | jget "['name']")" = cancer-tree-check
pf_stop
$K apply -f k8s/01-configmap.yaml
$K rollout restart deployment/inference
wait_two_pods
echo 'OK: имя модели меняется через ConfigMap и перезапуск, MODEL_PATH из ConfigMap'

echo "== 4. модель на PVC, обе реплики, новая реплика без повторной загрузки"
test "$($K get job model-download -o jsonpath='{.status.succeeded}')" = 1
test "$($K get deploy inference -o jsonpath='{.spec.template.spec.containers[0].volumeMounts[?(@.mountPath=="/models")].readOnly}')" = true
for p in $(pods); do
  test "$(infer_in_pod "$p")" = '[0, 1, 0]'
  echo "инференс в $p: OK"
done
BEFORE=$($K exec deploy/inference -- stat -c '%Y %s' /models/model.onnx)
$K delete pod "$(pods | awk '{print $1}')"
wait_two_pods
NEW=$($K get pods -l app=inference --sort-by=.metadata.creationTimestamp -o jsonpath='{.items[-1].metadata.name}')
test "$($K exec "$NEW" -- stat -c '%Y %s' /models/model.onnx)" = "$BEFORE"
test "$(infer_in_pod "$NEW")" = '[0, 1, 0]'
test "$($K get pods -l job-name=model-download --no-headers | wc -l)" = 1
echo "OK: новая реплика $NEW видит тот же файл, Job не перезапускался"

echo "== 5. пробы и восстановление после удаления пода"
$K get deploy inference -o jsonpath='{.spec.template.spec.containers[0].readinessProbe.httpGet.path} {.spec.template.spec.containers[0].livenessProbe.httpGet.path}'; echo
test -n "$($K get deploy inference -o jsonpath='{.spec.template.spec.containers[0].readinessProbe.httpGet.path}')"
test -n "$($K get deploy inference -o jsonpath='{.spec.template.spec.containers[0].livenessProbe.httpGet.path}')"
$K delete pod "$(pods | awk '{print $1}')"
wait_two_pods
test "$($K get deploy inference -o jsonpath='{.status.readyReplicas}')" = 2
echo 'OK: обе пробы заданы, после удаления пода снова 2 готовые реплики'

echo "== доп. 6. обновление и откат по метаданным"
$K set image deployment/inference server="$IMG2"
wait_two_pods
pf_start
test "$(curl -sf localhost:18080/v2 | jget "['version']")" = 0.3.0
test "$(curl -sf localhost:18080/v2/models/cancer-tree | jget "['versions'][0]")" = 2
pf_stop
$K rollout undo deployment/inference
wait_two_pods
pf_start
test "$(curl -sf localhost:18080/v2 | jget "['version']")" = 0.1.0
test "$(curl -sf localhost:18080/v2/models/cancer-tree | jget "['versions'][0]")" = 1
pf_stop
echo 'OK: обновление до 0.3.0 и откат на 0.1.0 видны в GET /v2 и в метаданных модели'

echo "== доп. 7. HPA получает метрики (нагрузочный тест: loadtest/hpa_load.py)"
for i in $(seq 1 24); do
  [ -n "$($K get hpa inference -o jsonpath='{.status.currentMetrics[0].resource.current.averageUtilization}')" ] && break
  sleep 5
done
$K get hpa inference
test -n "$($K get hpa inference -o jsonpath='{.status.currentMetrics[0].resource.current.averageUtilization}')"
echo 'OK: HPA видит загрузку CPU'

if [ "${KEEP:-0}" != 1 ]; then
  kubectl delete namespace "$NS" --wait=true
fi
echo "ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ"
