# loadtest/locustfile.py
# сценарий нагрузки для Locust: каждый пользователь без пауз шлёт пример запроса на инференс
import json
from pathlib import Path

from locust import FastHttpUser, task

# тело запроса — тот же пример, что в examples/ (3 строки × 30 признаков)
BODY = json.loads((Path(__file__).resolve().parent.parent / 'examples' / 'infer_request.json').read_text())


class InferUser(FastHttpUser):
    # FastHttpUser — быстрый HTTP-клиент Locust: генератор тратит меньше CPU и меньше искажает замер
    # wait_time не задан: пауз нет, следующий запрос уходит сразу после ответа

    @task
    def infer(self):
        # name='infer' — под этим именем запрос попадёт в статистику
        self.client.post('/v2/models/cancer-tree/infer', json=BODY, name='infer')
