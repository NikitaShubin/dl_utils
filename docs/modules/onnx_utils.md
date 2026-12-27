# 🔄 onnx_utils.py — ONNX-модели

Конвертация Keras в ONNX, упрощение до float16, динамическая и статическая
квантизация, а также инференс ONNX как обычной функции изображение → маска.

**Зависимости:** `onnx`, `onnxmltools`, `onnxruntime`, `onnxconverter-common`,
`numpy`, `tqdm`, [`ml_utils.py`](ml_utils.md), [`utils.py`](utils/README.md);
`tf2onnx` — только для `keras2onnx`.

## 🚀 Примеры

Создайте папку `exports/`: `keras2onnx` не создаёт её сам. Нужен сохранённый
файл `model.keras`.

```python
# Конвертировать Keras-модель в набор ONNX-вариантов
import keras

from onnx_utils import keras2onnx

model = keras.models.load_model('model.keras')
f32, f16, dyn, stc = keras2onnx(
    model,
    f32='exports/model_f32.onnx',
    f16='exports/model_f16.onnx',
    dyn='exports/model_uint8.onnx',
    stc=None,
)
```

```python
# Запустить инференс ONNX-модели на изображении
import cv2
import numpy as np

from onnx_utils import ONNXModel

model = ONNXModel('exports/model_f16.onnx')
image = cv2.imread('frame_01.jpg')[..., ::-1]
image = image.astype(np.float32) / 255
mask = model(image)
print(mask.shape)
```

Для примера нужны ONNX-файл и изображение. Нормируйте вход так же, как при
обучении: `ONNXModel` меняет только тип, но не диапазон значений.

```python
# Достать веса из ONNX-файла
from onnx_utils import get_weights

weights = get_weights('exports/model_f32.onnx')
print([w.shape for w in weights])
```

## 🔄 Модели ONNX

### Конвертировать Keras-модель

Функция всегда конвертирует модель в float32 и возвращает кортеж из четырёх
элементов `(f32, f16, dyn, stc)`:

- `f32` — обычная float32-модель. Путь задаёт только файл для сохранения.
- `f16` — та же модель в float16;
- `dyn` — динамическая квантизация в uint8;
- `stc` — статическая int8-квантизация, требует путь и непустой набор `ds`.

Путь `None` отключает сохранение файла. Для `f32` модель всё равно возвращается,
а для отсутствующих `f16`, `dyn` и `stc` возвращается `None`. Без непустого `ds`
статическая модель не создаётся. Пример есть в разделе
[«Примеры»](#-примеры).

### Статическая квантизация

Для `stc` передайте путь и коллекцию `ds` с парами «вход — целевое значение».
`DataReader` создаёт `InferenceSession`, берёт имя первого входа и подаёт
батчи по одному, используя `batch[0]`. Калибровочных примеров должно быть
достаточно, чтобы покрыть диапазоны активаций.

Нужен ONNX-файл `exports/model_f32.onnx`:

```python
import numpy as np

from onnx_utils import DataReader

batch = (np.zeros((1, 224, 224, 3), dtype=np.float32), None)
reader = DataReader([batch], 'exports/model_f32.onnx')
```

### Инференс ONNX-модели

`ONNXModel` сам определяет порядок осей входа, приводит изображение к типу
модели и возвращает результат в раскладке, обратной входной. Для NCHW-входа
изображение HWC переставляется в CHW, а выход — обратно.

Нормализацию обёртка не выполняет: если модель обучалась на `[0, 1]`,
разделите изображение на 255; если на `[0, 255]`, оставьте значения как есть.
Пример есть в разделе [«Примеры»](#-примеры).

### Достать веса

`get_weights` возвращает список массивов из `graph.initializer` ONNX-модели.
Пример есть в разделе [«Примеры»](#-примеры).

## ⚠️ Ограничения

- `keras2onnx` требует `tf2onnx`. Без пакета модуль импортируется, но вызов
  бросает `ImportError`.
- `ONNXModel` поддерживает только float32 и float16 на входе; другие типы
  дают `ValueError`.
- `ONNXModel` не нормализует вход и не проверяет диапазон значений.
- `ONNXModel` определяет раскладку через `is_channel_first`. При `None` в
  пространственных размерах сравнение падает с `TypeError`.
- Обёртка использует первый вход и первый выход модели. Многовходовые модели
  требуют собственного кода.
- Статическая квантизация пишет временный `tmp.onnx` и удаляет его только
  после успешного завершения.
