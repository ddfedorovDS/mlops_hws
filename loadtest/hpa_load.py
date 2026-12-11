# нагрузка изнутри кластера для проверки HPA: несколько потоков шлют в Service батчи по 200 строк
import json, threading, time, urllib.request

URL = 'http://inference:8080/v2/models/cancer-tree/infer'
SECONDS = 120     # сколько секунд держать нагрузку
THREADS = 8       # сколько запросов одновременно
ROWS = 200        # строк в одном запросе: чем больше, тем дороже запрос для сервиса

body = json.dumps({'inputs': [{'name': 'input', 'shape': [ROWS, 30], 'datatype': 'FP32', 'data': [1.0] * (ROWS * 30)}]}).encode()
stop = time.time() + SECONDS
ok = [0] * THREADS
failed = [0] * THREADS


def worker(i):
    while time.time() < stop:
        req = urllib.request.Request(URL, data=body, headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                resp.read()
            ok[i] += 1
        except Exception:
            failed[i] += 1


threads = [threading.Thread(target=worker, args=(i,)) for i in range(THREADS)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(f'успешных запросов {sum(ok)}, ошибок {sum(failed)}, за {SECONDS} с, {sum(ok) / SECONDS:.0f} в секунду')
