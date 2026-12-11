# tests/test_service.py
# проверки сервиса: здоровье, метаданные, совпадение с sklearn, отказы на сломанных запросах, мини-фаззер.
# запуск из корня репозитория: uv run pytest
import copy
import json
import random
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import MODEL_NAME, app

ROOT = Path(__file__).resolve().parent.parent       # корень репозитория
INFER = f'/v2/models/{MODEL_NAME}/infer'
REF = np.load(ROOT / 'model' / 'reference.npz')     # 569 строк и ответы sklearn


def request_for(x):
    # собрать тело запроса протокола из матрицы строк × признаков
    return {'inputs': [{'name': 'input', 'shape': list(x.shape), 'datatype': 'FP32',
                        'data': x.ravel().tolist()}]}


GOOD = request_for(REF['X'][:2])                    # корректный запрос на 2 строки — основа для порчи


@pytest.fixture(scope='module')
def client():
    # with TestClient(app): запускает lifespan, то есть загружает модель, как при настоящем старте
    with TestClient(app) as c:
        yield c                                     # yield отдаёт клиента тестам, после них закрывает


def test_health(client):
    assert client.get('/v2/health/live').json() == {'live': True}
    assert client.get('/v2/health/ready').status_code == 200
    assert client.get(f'/v2/models/{MODEL_NAME}/ready').json()['ready'] is True


def test_metadata(client):
    meta = client.get(f'/v2/models/{MODEL_NAME}').json()
    assert meta['inputs'] == [{'name': 'input', 'datatype': 'FP32', 'shape': [-1, 30]}]
    assert [o['name'] for o in meta['outputs']] == ['label', 'probabilities']
    assert client.get('/v2').json()['name'] == 'cancer-oip'


def test_all_rows_match_sklearn(client):
    # все 569 строк одним запросом: ответы сервиса должны совпасть с ответами sklearn до последнего знака
    r = client.post(INFER, json=request_for(REF['X']))
    assert r.status_code == 200
    out = {o['name']: o for o in r.json()['outputs']}   # словарь: имя выхода -> выход
    assert out['label']['data'] == REF['label'].tolist()
    proba = np.array(out['probabilities']['data']).reshape(out['probabilities']['shape'])
    assert np.array_equal(proba, REF['proba'])


def test_example_request(client):
    body = json.loads((ROOT / 'examples' / 'infer_request.json').read_text())
    r = client.post(INFER, json=body)
    assert r.status_code == 200
    assert r.json()['id'] == 'example-1'
    assert r.json()['outputs'][0]['data'] == [0, 1, 0]


def broken(**changes):
    # копия корректного запроса с испорченными полями входа
    body = copy.deepcopy(GOOD)                      # deepcopy: копия со всеми вложенными списками
    body['inputs'][0].update(changes)
    return body


BAD_REQUESTS = {
    'мало значений': broken(data=[1.0] * 59),
    'NaN': broken(data=[float('nan')] * 60),
    'вне диапазона FP32': broken(data=[1e300] * 60),
    'огромное целое': broken(data=[10 ** 400] * 60),
    'true вместо чисел': broken(data=[True] * 60),
    'строки': broken(data=['1'] * 60),
    'null': broken(data=[None] * 60),
    'ноль строк': broken(shape=[0, 30], data=[]),
    'огромный shape': broken(shape=[10 ** 12, 30]),
    'отрицательный shape': broken(shape=[-1, 30]),
    'одномерный shape': broken(shape=[60]),
    'чужой тип': broken(datatype='FP64'),
    'чужое имя входа': broken(name='x'),
    'нет входов': {'inputs': []},
    'два входа': {'inputs': GOOD['inputs'] * 2},
    'нет поля inputs': {},
    'неизвестный выход': {**GOOD, 'outputs': [{'name': 'zzz'}]},
    'список вместо объекта': [1, 2, 3],
}


# parametrize: один тест прогоняется для каждого сломанного запроса; ids — подписи в отчёте
@pytest.mark.parametrize('body', BAD_REQUESTS.values(), ids=BAD_REQUESTS.keys())
def test_bad_request_gets_400(client, body):
    # json.dumps вручную: стандартный json пишет NaN как есть, как прислал бы небрежный клиент
    r = client.post(INFER, content=json.dumps(body), headers={'content-type': 'application/json'})
    assert r.status_code == 400
    assert 'error' in r.json()


def test_wrong_paths(client):
    assert client.post('/v2/models/nope/infer', json=GOOD).status_code == 400
    assert client.post(f'{INFER}', content=b'{not json', headers={'content-type': 'application/json'}).status_code == 400
    assert client.get('/nope').json() == {'error': 'Not Found'}
    assert client.get(INFER).status_code == 405


def random_value(rnd, depth=0):
    # случайное значение любого типа JSON, иногда с вложенностью
    kind = rnd.choice(['int', 'float', 'str', 'bool', 'null', 'big', 'nan', 'list', 'dict'])
    if kind == 'int':
        return rnd.randint(-10 ** 6, 10 ** 6)
    if kind == 'float':
        return rnd.uniform(-1e6, 1e6)
    if kind == 'str':
        return 'x' * rnd.randint(0, 5)
    if kind == 'bool':
        return rnd.random() < 0.5
    if kind == 'null':
        return None
    if kind == 'big':
        return rnd.choice([10 ** 50, 1e308, -1e308])
    if kind == 'nan':
        return rnd.choice([float('nan'), float('inf')])
    if kind == 'list':
        return [random_value(rnd, depth + 1) for _ in range(rnd.randint(0, 4))] if depth < 3 else []
    return {'k': random_value(rnd, depth + 1)} if depth < 3 else {}


def test_mini_fuzz_never_5xx(client):
    # 500 случайных порч корректного запроса: сервис обязан отвечать 200 или 400, но никогда 5xx
    rnd = random.Random(0)                          # фиксированное зерно: падение воспроизводится
    for _ in range(500):
        body = copy.deepcopy(GOOD)
        tensor = body['inputs'][0]
        field = rnd.choice(['name', 'shape', 'datatype', 'data', 'element', 'drop', 'outputs', 'id'])
        if field == 'element':
            tensor['data'][rnd.randrange(60)] = random_value(rnd)
        elif field == 'drop':
            tensor.pop(rnd.choice(list(tensor)))    # удалить случайное поле
        elif field == 'outputs':
            body['outputs'] = random_value(rnd)
        elif field == 'id':
            body['id'] = random_value(rnd)
        else:
            tensor[field] = random_value(rnd)
        r = client.post(INFER, content=json.dumps(body), headers={'content-type': 'application/json'})
        assert r.status_code in (200, 400), (field, r.status_code, r.text[:200])
