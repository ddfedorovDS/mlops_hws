# convert/convert.py
# переводит model.pkl (sklearn 0.24.1) в ONNX и сохраняет эталон для сверки.
# запуск из папки convert: uv run python convert.py
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import onnx
import skl2onnx
import sklearn
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType
from sklearn.datasets import load_breast_cancer

REPO = 'scikit-learn/cancer-prediction-trees'
REVISION = '42ec3e776b54c79057eddc0bf52b5dd1975cd440'

HERE = Path(__file__).parent              # папка convert/
SRC = HERE / 'source' / 'model.pkl'
OUT = HERE.parent / 'model'               # папка model/ в корне репозитория
OUT.mkdir(exist_ok=True)


def sha256(path):
    # хэш файла: по нему потом проверяем, что в образе ровно этот артефакт
    return hashlib.sha256(path.read_bytes()).hexdigest()


model = joblib.load(SRC)

# 1. конвертация
onx = to_onnx(
    model,
    # вход по имени 'input': None строк (любое число) × 30 признаков, float32
    initial_types=[('input', FloatTensorType([None, 30]))],
    # zipmap=False: вероятности матрицей [строки × классы], а не списком словарей
    options={id(model): {'zipmap': False}},
    target_opset=17,                       # версия набора операций ONNX
)
onnx.checker.check_model(onx)              # проверка, что файл — корректный ONNX
onnx_path = OUT / 'model.onnx'
onnx_path.write_bytes(onx.SerializeToString())   # SerializeToString — модель в байты

# 2. эталон: все 569 строк во float32 и ответы sklearn на них
X, _ = load_breast_cancer(return_X_y=True)  # _ — метки не нужны, выбрасываем
X32 = X.astype(np.float32)
# np.savez сохраняет несколько массивов в один файл под именами X, proba, label
np.savez(OUT / 'reference.npz', X=X32, proba=model.predict_proba(X32), label=model.predict(X32))

# 3. паспорт модели
metadata = {
    'source': {'hf_repo': REPO, 'revision': REVISION, 'file': 'model.pkl', 'sha256': sha256(SRC)},
    'onnx_sha256': sha256(onnx_path),
    'versions': {'sklearn': sklearn.__version__, 'skl2onnx': skl2onnx.__version__,
                 'onnx': onnx.__version__, 'target_opset': 17},
    'features': [f'x{i}' for i in range(30)],   # порядок совпадает с load_breast_cancer
    'classes': {'0': 'malignant', '1': 'benign'},
    'notes': ['ccp_alpha = 0.0: подрезки CCP нет, хотя карточка модели её указывает',
              'дерево выращено до чистых листьев: вероятности только 0 и 1'],
}
# indent=2 — с отступами; ensure_ascii=False — русские буквы как есть, а не \u041a...
(OUT / 'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False))

# 4. что получилось
for t in onx.graph.input:
    print('вход:', t.name)
for t in onx.graph.output:
    print('выход:', t.name)
print('размер model.onnx:', onnx_path.stat().st_size, 'байт')
print('sha256 model.onnx:', metadata['onnx_sha256'])
