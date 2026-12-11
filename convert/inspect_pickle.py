# convert/inspect_pickle.py
# скачивает model.pkl по зафиксированной ревизии и проверяет его БЕЗ загрузки:
# ищет в байтах файла импорты и строки пикла, ничего не выполняя.
# модель сохранена joblib, протокол пикла 3; для протокола 4+ строки записаны иначе
import hashlib
import re
import urllib.request
from pathlib import Path

REPO = 'scikit-learn/cancer-prediction-trees'
REVISION = '42ec3e776b54c79057eddc0bf52b5dd1975cd440'   # коммит, которым добавлены model.pkl и config.json
EXPECTED_SHA256 = '63d7dab53252fa382eef394c93d5768be35eacbb0416ca85fa125386b52e8a16'  # со страницы файла на HF
URL = f'https://huggingface.co/{REPO}/resolve/{REVISION}/model.pkl'

# Path(__file__).parent — папка, где лежит этот скрипт, откуда бы его ни запустили
out_dir = Path(__file__).parent / 'source'
out_dir.mkdir(exist_ok=True)          # exist_ok=True: не падать, если папка уже есть
pkl_path = out_dir / 'model.pkl'      # оператор / у Path склеивает части пути

if not pkl_path.exists():             # скачивать, только если файла ещё нет
    urllib.request.urlretrieve(URL, pkl_path)
data = pkl_path.read_bytes()          # весь файл как bytes

# 1. хэш: совпал — значит у нас ровно тот файл, что на странице
sha = hashlib.sha256(data).hexdigest()
print('sha256:', sha)
print('совпадает с HF:', sha == EXPECTED_SHA256)
# файл начинается с инструкции PROTO (байт 0x80), за ней номер протокола
print('протокол пикла:', data[1] if data[0] == 0x80 else 'ниже 2')

# 2. импорты: инструкция GLOBAL = байт 'c', затем 'модуль\nимя\n'
#    код при загрузке выполняется только через импортированное, поэтому это главная проверка
pairs = re.findall(rb'c([A-Za-z_][\w.]*)\n([A-Za-z_]\w*)\n', data)
imports = sorted({(m + b'.' + n).decode() for m, n in pairs})   # {...} — множество без повторов

SAFE_ROOTS = ('sklearn', 'numpy', 'joblib')
print('\nимпорты при загрузке:')
for imp in imports:
    mark = 'ok' if imp.split('.')[0] in SAFE_ROOTS else 'ПРОВЕРИТЬ ВРУЧНУЮ'
    print(f'  {mark:18} {imp}')      # :18 дополняет пробелами до 18 символов

# 3. строки: 'X' + длина в 4 байтах + строка + 'q' или 'r' (инструкция «запомнить»)
strings = []
for i in range(len(data) - 5):
    if data[i] == 0x58:                                   # 0x58 — буква 'X', инструкция BINUNICODE
        n = int.from_bytes(data[i + 1:i + 5], 'little')   # длина: 4 байта, младший первым
        end = i + 5 + n
        if 0 < n < 100 and end < len(data) and data[end] in (0x71, 0x72):
            s = data[i + 5:end]
            if s.isascii():                               # только текст, не случайные байты
                strings.append(s.decode())

# 4. версия sklearn лежит сразу после ключа '_sklearn_version'
if '_sklearn_version' in strings:
    print('\nsklearn, которым сохранена модель:', strings[strings.index('_sklearn_version') + 1])
else:
    print('\nверсия sklearn не найдена')
print('обучена на DataFrame с именами колонок:', 'feature_names_in_' in strings)
