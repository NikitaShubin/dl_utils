# 🗃️ keras_utils: данные

[← Индекс keras_utils](README.md)

`SegDataLoader` — `keras.utils.Sequence` для сегментационных датасетов с
папками `inp` и `out`.

## 🚀 Примеры

Нужен датасет с папками `inp` и `out`; путь `dataset/train` замените на свой.

```python
from keras_utils import SegDataLoader

train_loader = SegDataLoader(
    'dataset/train',
    num_classes=4,
    batch_size=8,
    shuffle=True,
)
print(len(train_loader), train_loader[0][0].shape)
```

Добавить аугментацию Albumentations. Изображения должны быть не меньше
512×512: `RandomCrop` не увеличивает их.

```python
import albumentations as A

from keras_utils import SegDataLoader

transforms = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomCrop(512, 512),
])

loader = SegDataLoader(
    'dataset/train',
    num_classes=4,
    transforms=transforms,
    batch_size=8,
)
```

Повторить семплы в эпохе и посмотреть случайный батч:

```python
from keras_utils import SegDataLoader

loader = SegDataLoader(
    'dataset/train',
    num_classes=4,
    batch_size=8,
    epoch_multiplier=3,
)
loader.show()
```

## 🗃️ Структура датасета

### Папки inp и out

```text
dataset/train/
    inp/
        00000001.png
        00000002.png
    out/
        00000001.png
        00000002.png
```

Файлы в `inp` и `out` сортируются по имени и сопоставляются по позиции.
Совпадение имён без расширения не проверяется: при расхождении пары
перепутаются. Если файлов в `inp` больше, чем в `out`, пары в конце остаются
без выхода: при `drop_incomplete_batch=False` чтение такого семпла закончится
`IndexError`; при `True` хвост, не попавший в полные батчи, отбрасывается.
Ошибка останется, если `out` заканчивается раньше последнего полного батча.
Лишние файлы в `out` в конце игнорируются. Нумерация с ведущими нулями
(`00000001.png`) сохраняет числовой порядок при лексикографической сортировке.

### Загрузить датасет

`num_classes` — число каналов one-hot, включая фон. Маска читается как
одноканальная (цветная потеряет каналы) и должна содержать целые индексы
`0..num_classes-1`; значение `0` обычно означает фон. Если в маске есть
значение больше `num_classes-1`, `keras.utils.to_categorical` выбросит
`IndexError`.

Например, если четыре класса включают фон, маска содержит `0..3`, а
`num_classes=4`. Если четыре класса — это объекты, а фон идёт отдельно, маска
содержит `0..4`, и нужно `num_classes=5`.

Максимум нужно смотреть по всему датасету или по спецификации классов, а не по
одной маске: редкий класс может отсутствовать в конкретном файле.

```python
from pathlib import Path

import cv2

out_dir = Path('dataset/train/out')
max_label = max(
    cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE).max()
    for mask_file in out_dir.glob('*.png')
)
num_classes = int(max_label) + 1
```

Изображение читается как BGR, переводится в RGB и масштабируется в `[0, 1]`
до аугментации. Без `num_classes` маска остаётся одноканальной и делится на
255, поэтому бинарная маска должна храниться как `0/255`. Если у вас маска
`0/1`, приведите её к `0/255` или используйте `num_classes=2` и one-hot.

### Проверить батч

`show()` берёт случайный батч и рисует пары «изображение — маска» через
`matplotlib`. Пример вызова есть в разделе [«Примеры»](#-примеры).

## 🎯 Лосс

- `num_classes` задан → one-hot маска → `categorical_crossentropy`;
- `num_classes` не задан → маска `0/255` после деления на 255 →
  `binary_crossentropy`.

Для двух классов (фон и объект) используйте бинарный режим: не задавайте
`num_classes`, используйте маску `0/255` и модель с `out_filters=1`.

`sparse_categorical_crossentropy` для этого загрузчика не подходит: он не
отдаёт целочисленные индексы классов. Модель и её выход описаны в разделе
[«Модели»](models.md), метрики и колбеки — в [«Обучение»](training.md).

## 🎲 Аугментация

Преобразователь вызывается как `transforms(image=inp, mask=out)` и должен
вернуть объект с методом `.values()`, в котором ровно два значения —
изображение и маска. Так работает `A.Compose`. Геометрические операции
применяются к маске синхронно с изображением. `inp` уже имеет тип `float32` и
диапазон `[0, 1]`, `out` остаётся `uint8`; one-hot выполняется после
преобразований.

[`AlbTransforms`](../alb_utils.md), созданный из `A.Compose` или списка
преобразований, подходит: его `__call__` возвращает словарь. Без `transform`
объект не вызывайте. Метод `AlbTransforms.image_mask_func()` возвращает
кортеж и напрямую в `transforms` не подходит — используйте `A.Compose`, сам
`AlbTransforms` или обёртку, которая возвращает словарь с ключами `image` и
`mask`.

## 🧭 Чем отличается от tf_utils

[`tf_utils.get_datasets`](../tf_utils.md) читает те же папки, но всегда делает
one-hot по `num_classes`, ресайзит маску `nearest` и не поддерживает бинарный
режим. Для `UNet(out_filters=1)` остаётся `SegDataLoader`; для многоклассовой
сегментации подойдёт любой из двух конвейеров.

## 🔁 Эпоха

Параметр `epoch_multiplier` повторяет семплы несколько раз за эпоху; при
`shuffle=True` порядок перемешивается. За счёт повторов маленький датасет даёт
больше шагов на эпоху. Пример есть в разделе [«Примеры»](#-примеры).

## ⚠️ Ограничения

- Папки `inp` и `out` обязательны; при их отсутствии будет `FileNotFoundError`.
- Загрузчик не меняет размер изображений: это должна делать аугментация.
- При `drop_incomplete_batch=False` последний батч может быть короче
  `batch_size`; для `BatchNormalization` это иногда нежелательно.
- Параметр называется `use_multitherading` (опечатка сохранена в API).
- `show()` передаёт one-hot маску в `plt.imshow`: 3–4 канала трактуются как
  RGB/RGBA, остальные дают ошибку. Для проверки классов берите `argmax` по
  каналам или бинарный режим.
