# 🧠 keras_utils.py — модели, слои и обучение Keras

Сборка сегментационных моделей из backbone-ов `keras.applications`, готовые
слои-блоки, метрики, колбеки и загрузчик датасета `inp`/`out`.

**Зависимости:** `keras` (или `tf_keras`, `tf.keras`, `tfmot` — см. ниже),
`tensorflow` — для вариантов на его основе, `numpy`, `tensorboard`,
`matplotlib`, `pandas`, `opencv-python`, `albumentations` — для примеров
аугментации, [`utils.py`](../utils/README.md).

## 🚀 Примеры

Модуль читает переменную окружения `KERAS_MODULE` при импорте:

```python
# Выбрать реализацию Keras до первого импорта
import os

os.environ['KERAS_MODULE'] = 'tf_keras'  # keras | tf_keras | tf.keras | tfmot
from keras_utils import UNet
```

Значение по умолчанию — `keras`. Переменную нужно выставить до первого импорта
`keras_utils`; позже она не перечитывается. [`tfmot_utils`](../tfmot_utils.md)
выставляет её при импорте, если `keras_utils` ещё не загружен.

В примере ниже изображения в `inp/` и `out/` должны быть 512×512: загрузчик
не меняет размер, а `UNet` собран под такой вход. Для другой модели размер
изображений должен совпадать с её `input_shape`. Для `MobileNetV3Large` нужны
веса ImageNet — интернет или заранее скачанный кэш.

```python
# Собрать и обучить U-Net на датасете inp/out
from keras_utils import SegDataLoader, UNet

train_loader = SegDataLoader('dataset/train', num_classes=4, batch_size=8)

model = UNet(
    backbone='MobileNetV3Large',
    input_shape=(512, 512, 3),
    out_filters=4,
)
model.compile(optimizer='adam', loss='categorical_crossentropy')
model.fit(train_loader, epochs=20)
```

Число классов и режим активации задаёт `out_filters`; подробности — в
[«Моделях»](models.md#собрать-u-net). Загрузчик описан в
[«Данных»](data.md).

Если датасет создан через [`seg.save_tasks2segmentation_dataset`](../seg.md),
фон уже занимает `0`, а объектные классы сдвинуты на `1`. Проверьте максимум
по всему `out/`, а не по одной маске, и возьмите `num_classes = max + 1`; в
примере выше маска содержит классы `0..3`.

Сохранение модели и получение маски из предсказания описаны в разделе
[«Обучение»](training.md).

## 🗂️ Разделы

- [Модели](models.md) — backbone-ы, `UNet`, `Deeplabv3Plus`, замена головы
- [Слои](layers.md) — строительные блоки для собственных архитектур
- [Обучение](training.md) — метрики, колбеки, история, дистилляция
- [Данные](data.md) — `SegDataLoader` для папок `inp`/`out`

## 🔧 Как устроено

Модуль импортирует выбранный Keras и сразу выставляет короткие псевдонимы:
`layers`, `models`, `applications`, `callbacks`, `optimizers`, `losses`,
`backend`. Дальше код пользуется ими, не заботясь о том, какой именно пакет
подключён:

```python
from keras_utils import layers, models

inp = layers.Input((256, 256, 3))
out = layers.Conv2D(1, 1, activation='sigmoid')(inp)
model = models.Model(inp, out)
```

## ⚠️ Ограничения

- `KERAS_MODULE=tf.keras` и `KERAS_MODULE=tfmot` дают разные API; ограничения
  режимов обучения — в [«Обучении»](training.md).
- Модели ожидают размер входа, кратный степени двойки числа пулингов
  backbone-а; иначе не совпадут размеры на skip-соединениях.
- `UNet` и `Deeplabv3Plus` не обучаются сами: нужен компилятор, лосс и
  датасет.
- Модуль импортирует `tensorboard` и `matplotlib` даже если обучение не
  запускается; в минимальном окружении их всё равно придётся поставить.
