# 📥 sam3al.py — загрузка SAM 3.1

Пока модуль отвечает только за скачивание весов SAM 3.1 с ModelScope.
Инференс SAM3 живёт в ноутбуке [SAM3.ipynb](../../PreAnnotation/SAM3.ipynb)
и использует Ultralytics; обёртка в этом модуле появится позже.

**Зависимости:** `modelscope` (опционально), `clip`,
[`utils.py`](utils/README.md).

## 🚀 Примеры

```python
# Скачать веса в ~/models
from pathlib import Path

from sam3al import download_sam3

model_path = download_sam3(Path.home() / 'models')
```

```bash
# Скачать модель по умолчанию из консоли
python sam3al.py
```

## ⬇️ Модель

### Скачать модель

```python
from pathlib import Path

from sam3al import download_sam3

model_path = download_sam3(Path.home() / 'models')
print(model_path)  # .../models/sam3.1_multiplex.pt
```

Если путь заканчивается на `.pt`, он считается именем файла. Иначе это папка,
в которую добавляется `sam3.1_multiplex.pt`. Существующий файл не
перекачивается, даже если его имя не входит в список известных моделей.

Без аргумента модель кладётся в `~/models/sam3.1_multiplex.pt`. При запуске
`python sam3al.py` вызывается та же загрузка без аргумента.

## ⚠️ Ограничения

- `modelscope` не входит в обязательные зависимости. Если пакета нет, а модели
  на диске тоже нет, `download_sam3` пробросит `ModuleNotFoundError`.
- `clip` импортируется при загрузке модуля: без него не работает даже
  `download_sam3`.
- Если файла с таким именем нет и имя не `sam3.1_multiplex.pt`,
  `download_sam3` бросает `ValueError`. Существующий `.pt` с другим именем
  возвращается как есть.
- Во время скачивания рядом создаётся временная папка `.temp_download`, она
  удаляется после перемещения файла.
- Модуль ещё не предоставляет инференс. Готовый сценарий — `SAM3.ipynb`; для
  разметки без SAM3 используйте [sam2al.py](sam2al.md) или
  [samal.py](samal.md).
