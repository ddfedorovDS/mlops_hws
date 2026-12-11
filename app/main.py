# app/main.py
# сервис инференса по Open Inference Protocol (REST, v2) для ONNX-модели дерева решений.
# запуск: uv run uvicorn app.main:app --host 0.0.0.0 --port 8080
import math
import os
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

# ---------- настройки из переменных окружения (в ДЗ 2 их подставит ConfigMap) ----------
# os.environ.get(имя, значение_по_умолчанию): взять переменную окружения или значение по умолчанию
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / 'model' / 'model.onnx'
MODEL_NAME = os.environ.get('MODEL_NAME', 'cancer-tree')
MODEL_PATH = os.environ.get('MODEL_PATH', str(DEFAULT_MODEL_PATH))
MODEL_VERSION = os.environ.get('MODEL_VERSION', '1')
SERVER_NAME = 'cancer-oip'
SERVER_VERSION = os.environ.get('SERVER_VERSION', '0.1.0')
MAX_BATCH = 1024                      # больше строк за запрос не принимаем: защита памяти от огромных shape

# Enum с одним значением: в OpenAPI-схеме путь получит ровно одно допустимое имя модели и версию,
# поэтому генератор запросов по схеме сразу попадёт в нашу модель
ModelName = Enum('ModelName', {'model': MODEL_NAME}, type=str)
ModelVersion = Enum('ModelVersion', {'version': MODEL_VERSION}, type=str)

# типы onnxruntime -> названия типов в протоколе
ORT_TO_OIP = {'tensor(float)': 'FP32', 'tensor(double)': 'FP64', 'tensor(int64)': 'INT64',
              'tensor(int32)': 'INT32', 'tensor(bool)': 'BOOL', 'tensor(string)': 'BYTES'}


# ---------- схемы запросов и ответов (по ним FastAPI строит OpenAPI и /docs) ----------
class RequestInput(BaseModel):
    name: str
    shape: list[int]
    datatype: str
    data: list[Any]                    # плоский список или вложенные списки: проверяем вручную ниже
    parameters: dict[str, Any] | None = None


class RequestOutput(BaseModel):
    name: str
    parameters: dict[str, Any] | None = None


class InferRequest(BaseModel):
    id: str | None = None
    parameters: dict[str, Any] | None = None
    inputs: list[RequestInput]
    outputs: list[RequestOutput] | None = None


class ResponseOutput(BaseModel):
    name: str
    shape: list[int]
    datatype: str
    data: list[Any]


class InferResponse(BaseModel):
    model_name: str
    model_version: str | None = None
    id: str | None = None
    outputs: list[ResponseOutput]


class TensorMetadata(BaseModel):
    name: str
    datatype: str
    shape: list[int]


class ModelMetadata(BaseModel):
    name: str
    versions: list[str]
    platform: str
    inputs: list[TensorMetadata]
    outputs: list[TensorMetadata]


class ServerMetadata(BaseModel):
    name: str
    version: str
    extensions: list[str]


class Live(BaseModel):
    live: bool


class Ready(BaseModel):
    ready: bool


class ModelReady(BaseModel):
    name: str
    ready: bool


class ErrorResponse(BaseModel):
    error: str


# коды ошибок, которые объявляем в OpenAPI для каждого пути
ERRORS = {400: {'model': ErrorResponse}, 404: {'model': ErrorResponse}}


def error(status, message):
    # единый формат ошибки протокола: {"error": "текст"}
    return JSONResponse(status_code=status, content={'error': message})


def tensor_meta(node):
    # node.shape у onnxruntime: числа и None/строки для свободных измерений; в протоколе свободное = -1
    shape = [d if isinstance(d, int) else -1 for d in node.shape]
    return {'name': node.name, 'datatype': ORT_TO_OIP.get(node.type, node.type), 'shape': shape}


# ---------- жизненный цикл: модель грузится один раз при старте ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1     # модель крошечная: один поток на запрос, параллелизм — за счёт запросов
    # ошибка загрузки (нет файла, битый файл) остановит старт: лучше не подняться, чем отвечать без модели
    session = ort.InferenceSession(MODEL_PATH, sess_options=opts, providers=['CPUExecutionProvider'])
    inp = session.get_inputs()[0]
    n_features = inp.shape[1]
    session.run(None, {inp.name: np.zeros((1, n_features), dtype=np.float32)})   # прогрев одним запросом
    app.state.session = session
    app.state.input_name = inp.name
    app.state.n_features = n_features
    app.state.metadata = {
        'name': MODEL_NAME,
        'versions': [MODEL_VERSION],
        'platform': 'onnx_onnxv1',
        'inputs': [tensor_meta(t) for t in session.get_inputs()],
        'outputs': [tensor_meta(t) for t in session.get_outputs()],
    }
    yield                              # здесь сервис работает и принимает запросы
    app.state.session = None


app = FastAPI(title=SERVER_NAME, version=SERVER_VERSION, lifespan=lifespan)


# ---------- ошибки FastAPI и Starlette приводим к формату протокола ----------
@app.exception_handler(RequestValidationError)
async def on_validation_error(request: Request, exc: RequestValidationError):
    # по умолчанию FastAPI отвечает 422 в своём формате; протокол ждёт 400 и {"error": ...}
    first = exc.errors()[0]
    where = '.'.join(str(p) for p in first.get('loc', []))
    return error(400, f'invalid request at {where}: {first.get("msg", "validation error")}')


@app.exception_handler(StarletteHTTPException)
async def on_http_error(request: Request, exc: StarletteHTTPException):
    # несуществующий путь (404), неверный метод (405) и т. п. — тоже в формате {"error": ...}
    return error(exc.status_code, str(exc.detail))


def is_ready():
    # getattr с None по умолчанию: до старта атрибута session ещё нет
    return getattr(app.state, 'session', None) is not None


# ---------- здоровье ----------
@app.get('/v2/health/live', response_model=Live)
def health_live():
    return {'live': True}


@app.get('/v2/health/ready', response_model=Ready, responses={503: {'model': Ready}})
def health_ready():
    if not is_ready():
        return JSONResponse(status_code=503, content={'ready': False})
    return {'ready': True}


# ---------- метаданные ----------
@app.get('/v2', response_model=ServerMetadata)
def server_metadata():
    return {'name': SERVER_NAME, 'version': SERVER_VERSION, 'extensions': []}


@app.get('/v2/models/{model_name}', response_model=ModelMetadata, responses=ERRORS)
def model_metadata(model_name: ModelName):
    return app.state.metadata


@app.get('/v2/models/{model_name}/versions/{model_version}', response_model=ModelMetadata, responses=ERRORS)
def model_metadata_version(model_name: ModelName, model_version: ModelVersion):
    return app.state.metadata


@app.get('/v2/models/{model_name}/ready', response_model=ModelReady, responses=ERRORS)
def model_ready(model_name: ModelName):
    return {'name': MODEL_NAME, 'ready': is_ready()}


@app.get('/v2/models/{model_name}/versions/{model_version}/ready', response_model=ModelReady, responses=ERRORS)
def model_ready_version(model_name: ModelName, model_version: ModelVersion):
    return {'name': MODEL_NAME, 'ready': is_ready()}


# ---------- инференс ----------
def flatten(data):
    # протокол разрешает и плоский список, и вложенный по строкам [[...], [...]]
    if data and all(isinstance(row, list) for row in data):
        return [x for row in data for x in row]
    return data


def run_infer(body: InferRequest):
    n_features = app.state.n_features
    input_name = app.state.input_name

    if len(body.inputs) != 1:
        return error(400, f'expected exactly 1 input, got {len(body.inputs)}')
    tensor = body.inputs[0]
    if tensor.name != input_name:
        return error(400, f'unknown input "{tensor.name}", expected "{input_name}"')
    if tensor.datatype != 'FP32':
        return error(400, f'input datatype must be FP32, got "{tensor.datatype}"')
    if len(tensor.shape) != 2 or tensor.shape[1] != n_features:
        return error(400, f'input shape must be [rows, {n_features}], got {tensor.shape}')
    rows = tensor.shape[0]
    if not 1 <= rows <= MAX_BATCH:
        return error(400, f'rows must be between 1 and {MAX_BATCH}, got {rows}')

    values = flatten(tensor.data)
    expected = math.prod(tensor.shape)  # math.prod — произведение без переполнения (целые Python)
    if len(values) != expected:
        return error(400, f'shape {tensor.shape} needs {expected} values, got {len(values)}')
    # type(x) in (int, float): числа, но не bool (bool в Python — подкласс int) и не строки/null/списки
    if not all(type(x) in (int, float) for x in values):
        return error(400, 'all input values must be numbers')
    try:
        # errstate(over='ignore'): не печатать предупреждение о переполнении; такие значения отсеем ниже
        with np.errstate(over='ignore'):
            x = np.asarray(values, dtype=np.float32).reshape(rows, n_features)
    except (OverflowError, ValueError):
        return error(400, 'input values do not fit into FP32')
    # NaN, Infinity и числа вне диапазона float32 (после приведения становятся inf) не принимаем
    if not np.isfinite(x).all():
        return error(400, 'input values must be finite FP32 numbers')

    output_meta = app.state.metadata['outputs']
    known = [o['name'] for o in output_meta]
    wanted = [o.name for o in body.outputs] if body.outputs else known
    unknown = [n for n in wanted if n not in known]
    if unknown:
        return error(400, f'unknown outputs: {unknown}')
    if len(set(wanted)) != len(wanted):  # set убирает повторы: если длина изменилась, были дубли
        return error(400, 'outputs must not repeat')

    results = app.state.session.run(wanted, {input_name: x})   # один вызов модели на запрос
    datatypes = {o['name']: o['datatype'] for o in output_meta}
    outputs = []
    for name, arr in zip(wanted, results):
        outputs.append({
            'name': name,
            'shape': list(arr.shape),
            'datatype': datatypes[name],
            # ravel() разворачивает массив в строку (row-major); tolist() даёт обычные числа Python для JSON
            'data': arr.ravel().tolist(),
        })
    return {'model_name': MODEL_NAME, 'model_version': MODEL_VERSION, 'id': body.id, 'outputs': outputs}


@app.post('/v2/models/{model_name}/infer', response_model=InferResponse, responses=ERRORS)
def infer(model_name: ModelName, body: InferRequest):
    # обычный def (не async): FastAPI выполнит его в пуле потоков и не заблокирует приём запросов
    return run_infer(body)


@app.post('/v2/models/{model_name}/versions/{model_version}/infer', response_model=InferResponse, responses=ERRORS)
def infer_version(model_name: ModelName, model_version: ModelVersion, body: InferRequest):
    return run_infer(body)
