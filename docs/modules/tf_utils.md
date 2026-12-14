# 🧮 tf_utils.py — утилиты TensorFlow

Инициализация TensorFlow, работа с несколькими GPU и готовые `tf.data`
конвейеры для сегментационных датасетов.

**Зависимости:** `tensorflow`, [`alb_utils.py`](alb_utils.md),
[`utils.py`](utils/README.md).

## 🚀 Примеры

```python
# Инициализировать TensorFlow с ростом памяти GPU
from tf_utils import TFInit

TFInit(less_gpu_mem=True, log_level='ERROR')
```

```python
# Собрать модель под все доступные GPU
import tensorflow as tf

from tf_utils import MultiGPU

gpus = MultiGPU()
print(gpus.num, gpus.multi, gpus.any)
batch_size = gpus.batch_size_multiplier(8)
with gpus.strategy.scope():
    model = tf.keras.Sequential([
        tf.keras.layers.Input((4,)),
        tf.keras.layers.Dense(1),
    ])
print(batch_size)
```

Примеры ниже читают папку `dataset/` со структурой `train/inp`, `train/out`,
`val`, `test`; замените путь своим.

```python
# Прочитать train/val/test из папки датасета
from tf_utils import get_datasets

train_ds, val_ds, test_ds = get_datasets(
    'dataset', num_classes=4, im_size=(608, 800)
)
```

```python
# Прочитать один датасет без разбиения
from tf_utils import get_dataset

ds = get_dataset('dataset/train', num_classes=4, target_size=(608, 800))
```

## ⚙️ Инициализация TensorFlow

### Инициализировать TensorFlow

`TFInit` настраивает TensorFlow уже в конструкторе. `with TFInit(...)` не
возвращает прежний уровень логирования: `__init__` вызывает `__enter__`, а
`with` вызывает его повторно и запоминает уже изменённый уровень. Если
уровень нужно вернуть, сохраните его до создания объекта и восстановите
вручную.

`less_gpu_mem=True` включает рост памяти GPU по мере необходимости вместо
захвата всей памяти сразу. Пример есть в разделе [«Примеры»](#-примеры).

### Учесть несколько GPU

`MultiGPU` считает доступные GPU и создаёт `MirroredStrategy`, если их больше
одной. В остальных случаях используется стратегия по умолчанию.
`batch_size_multiplier` умножает размер батча на число GPU. Если GPU нет,
целое значение `default` задаёт новый размер, а дробное — коэффициент.
Пример есть в разделе [«Примеры»](#-примеры).

## 📥 Загрузка датасета

### Загрузить датасет из папок

Ожидается структура:

```text
dataset/
    train/
        inp/   # изображения
        out/   # маски
    val/
    test/
```

Изображения читаются из `inp`, маски — из `out`. Маски переводятся в one-hot
по `num_classes`. `num_classes` — число каналов, включая фон; значения маски
должны укладываться в `0..num_classes-1`, иначе `tf.one_hot` вернёт для такого
пикселя нулевой вектор.

Пары файлов сопоставляются по позиции в порядке, который возвращает
`tf.data.Dataset.list_files(..., shuffle=False)`; явной сортировки нет.
Совпадение имён не проверяется, а лишние файлы отбрасываются `zip`. При
расхождении имён пары могут перепутаться.

`im_size` задаётся как `(высота, ширина)` и должен совпадать с
`input_shape[:2]` модели [`UNet`](keras_utils/models.md#собрать-u-net).
Изображение ресайзится `bilinear`, маска — `nearest`, чтобы не появились
дробные номера классов. Аугментации получают изображение в `uint8` до деления
на 255; в [`SegDataLoader`](keras_utils/data.md) порядок другой — сначала
нормализация в `[0, 1]`, потом преобразования.

### Один датасет без разбиения

`get_dataset` принимает путь к одной папке с `inp` и `out`. Параметр
`target_size` соответствует `im_size` из `get_datasets`, `batch_size`
включает группировку, а `shuffle=True` перемешивает файлы и отбрасывает
последний неполный батч.

## ⚠️ Ограничения

- `get_dataset` ориентирован на сегментацию: маска обязана быть одноканальным
  изображением, иначе `tf.one_hot` возьмёт только первый канал.
- `get_datasets` всегда делает one-hot по `num_classes`, поэтому бинарный режим
  `UNet(out_filters=1)` с ним не работает. Для бинарной сегментации берите
  [`SegDataLoader`](keras_utils/data.md).
- При `shuffle=True` последний неполный батч отбрасывается, чтобы не ломать
  `BatchNormalization`.
- `MultiGPU.strategy` фиксируется в конструкторе; менять число видимых GPU
  после создания объекта бессмысленно.
- `TFInit` не выбирает GPU и не ограничивает их видимость — используйте
  `CUDA_VISIBLE_DEVICES` до импорта TensorFlow.
- `TFInit` вызывает `set_memory_growth` при создании, если `less_gpu_mem=True`;
  если GPU уже инициализированы, TensorFlow может бросить ошибку.
