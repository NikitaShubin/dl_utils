# 🏗️ keras_utils: модели

[← Индекс keras_utils](README.md)

Готовые сегментационные архитектуры и обвязка вокруг предобученных
backbone-ов из `keras.applications`.

## 🚀 Примеры

Для сборки нужны веса ImageNet — интернет или заранее скачанный кэш; при
передаче готовой модели загрузка не нужна.

```python
# Собрать Deeplabv3+ с пирамидальным пулингом
from keras_utils import Deeplabv3Plus

input_shape = (512, 512, 3)
model = Deeplabv3Plus(
    backbone='MobileNetV3Large',
    bb_preprop_kwargs={'input_shape': input_shape},
    input_shape=input_shape,
    out_filters=4,
    en_lvl_4_dec=2,
    spp_dilations=[0, 6, 12, 18],
)
model.summary()
```

```python
# Рассчитать размер входа backbone-а
from keras_utils import BackboneShapes

shapes = BackboneShapes(
    true_input_shape=(1200, 1600),
    desirable_scale=1 / 1.6,
    num_poolings=5,
)
print(shapes.input_shape, shapes.output_shape)
```

```python
# Заменить голову модели
from keras_utils import layers, models, replace_head

inp = layers.Input((32, 32, 3))
features = layers.Conv2D(8, 3, padding='same')(inp)
model = models.Model(inp, layers.Conv2D(2, 1)(features))
model = replace_head(model, filters=10, activation='softmax')
```

```python
# Найти свёрточные слои внутри подмодели
from keras_utils import get_all_layers, get_model_elements, layers, models

inp = layers.Input((32, 32, 3))
inner = models.Model(inp, layers.Conv2D(2, 1)(inp), name='inner')
outer_inp = layers.Input((32, 32, 3))
outer = models.Model(outer_inp, inner(outer_inp))

convs = get_model_elements(outer, element_class=layers.Conv2D)
print(len(convs), len(get_all_layers(outer)))
```

Данные и загрузчик описаны в разделе [«Данные»](data.md), метрики и
колбеки — в [«Обучение»](training.md).

## 📏 Backbone

### Рассчитать размеры backbone-а

`BackboneShapes` подбирает входной размер так, чтобы после всех пулингов
остались целые размеры, и считает размер выходной карты признаков. Пример с
конкретными числами есть в разделе [«Примеры»](#-примеры).

### Взять backbone с предобработкой

```python
from keras_utils import backbone_with_preprop

backbone = backbone_with_preprop(
    'MobileNetV3Large',
    input_shape=(512, 512, 3),
    trainable=False,
)
```

Функция создаёт модель без головы, добавляет `Rescaling` в диапазон `[-1, 1]`
и по умолчанию замораживает веса. Предобученные веса берутся из `imagenet`;
при первом вызове без кэша нужен доступ к ImageNet.

### Получить многомасштабные признаки

```python
import numpy as np

from keras_utils import backbone2encoder, backbone_with_preprop

backbone = backbone_with_preprop(
    'MobileNetV3Large', input_shape=(512, 512, 3), as_submodel=False)
encoder = backbone2encoder(backbone)

features = encoder.predict(np.zeros((1, 512, 512, 3)))
print([f.shape for f in features])
```

`backbone2encoder` оставляет выходы слоёв, размер которых уменьшается ровно в
два раза. Это входы для skip-соединений U-Net-подобных сетей. Функция
работает с раскрытыми слоями, поэтому в примере `as_submodel=False`: иначе
верхний уровень модели скрывает промежуточные выходы.

## 🧱 Модели Keras

У `Deeplabv3Plus` и `UNet` общие параметры выхода. `out_filters` — число
классов, включая фон. В многоклассовом режиме оно должно совпадать с
`num_classes` в [`SegDataLoader`](data.md), иначе форма one-hot маски не
сойдётся с выходом модели. При `activation='auto'` и `out_filters > 2`
включается `softmax`, при `out_filters <= 2` — `sigmoid`. Для бинарной
сегментации берите `out_filters=1` и не задавайте `num_classes`.
`out_filters=2` даёт два независимых `sigmoid`-канала, а не
`softmax`-распределение, поэтому для пары «фон + объект» обычно используют
бинарный режим. `activation='argmax'` возвращает номера классов вместо
вероятностей. Используйте это только на инференсе. У `UNet` значения `None` и
`linear` оставляют выход без активации, а `Deeplabv3Plus` для неизвестной
активации поднимает `ValueError`.

`input_shape` задаётся в порядке Keras: `(высота, ширина, каналы)`. Например,
`(512, 512, 3)` — RGB-изображение 512×512. `SegDataLoader` уже отдаёт
`float32` в `[0, 1]`, поэтому делить на 255 не нужно. `BackboneShapes` при этом
принимает `true_input_shape=(высота, ширина)` и возвращает `input_shape` в том
же порядке `[высота, ширина]`.

### Собрать U-Net

В Keras 3 `UNet` с реальным backbone не собирается. `backbone2encoder` уже
добавляет в список признаков полноразмерный вход backbone, а `UNet`
дополнительно вставляет `img_input`. На последнем шаге дешифратора
`Concatenate` получает карту 1024×1024 и вход 512×512 и падает с `ValueError`.
Рабочий пример сборки `UNet` поэтому не приводится. Тесты проверяют сборку
только с подменённым encoder из пяти масштабов. Для новой модели используйте
[`Deeplabv3Plus`](#собрать-deeplabv3).

Параметры `UNet` сохраняются в сигнатуре: `use_submodels=True` вызывает
backbone как отдельную подмодель, `input_tensor` заменяет новый вход,
`pool_filters=0` отключает глобальный пулинг. `UNet` собирает backbone через
`backbone_with_preprop` с `trainable=False`, то есть по умолчанию веса
заморожены. Чтобы дообучить backbone, разморозьте нужные слои и вызовите
[`recompile_model`](training.md#перекомпилировать-после-разморозки) — иначе
Keras продолжит использовать старый граф обучения.

### Собрать Deeplabv3+

`bb_preprop_kwargs` передаётся в `backbone_with_preprop`. `input_shape` самой
модели в него автоматически не попадает, поэтому для статического входа
задайте размер в обоих параметрах, как в примере выше. Функция добавляет
`as_encoder=True` в переданный словарь и меняет его.

`en_lvl_4_dec` задаёт уровень низкоуровневой карты признаков для обходного
пути. Отрицательное значение прибавляется к числу карт `len(features_list)`.
`None` и индекс последней карты (`-1` или `len - 1`) отключают обходной путь.
Для обходного пути подходят индексы `0..len - 2` и отрицательные значения
`-len..-2`. Индекс `len` и больше даёт `IndexError`, индекс меньше `-len`
приводит к отрицательному индексу и ошибке сборки.

### Заменить голову

Функция ищет последний `Conv2D` только на верхнем уровне. Если фильтры
отличаются, она берёт модель до слоя перед найденным, добавляет новую свёртку
и отбрасывает всё, что шло после; предыдущие слои замораживаются. Если фильтры
совпадают, меняется активация, а слои после найденного также отбрасываются.
Вызывайте функцию, только когда `Conv2D` — последний слой модели. Пример есть
в разделе [«Примеры»](#-примеры).

### Фрактальная U-Net

```python
from keras_utils import make_fractal_unet

model = make_fractal_unet('MobileNetV3Large', im_size=(256, 256))
```

Архитектура с несколькими проходами по skip-соединениям. Требует backbone не
меньше чем с шестью уровнями признаков; лишние уровни не используются. Всегда
выдаёт три класса. У `MobileNetV3Large` пространственные размеры входа
динамические, поэтому `im_size` может отличаться от 224×224.

## 🔍 Поиск слоёв

[`get_model_elements`](#-примеры) возвращает словарь `путь_индексов → слой` и
умеет искать по части имени. [`get_all_layers`](#-примеры) разворачивает
подмодели в плоский список. Пример с обоими функциями есть в разделе
[«Примеры»](#-примеры).

## ⚠️ Ограничения

- `backbone2encoder` при неопределённом входе прогоняет нулевой тензор через
  модель; это замедляет сборку и требует памяти.
- `backbone_with_preprop` добавляет `Rescaling(2, -1)`, то есть ожидает вход
  в диапазоне `[0, 1]`, а не `[0, 255]`.
- `UNet` с реальным backbone в Keras 3 падает с `ValueError` на `Concatenate`
  из-за дублирования полноразмерного входа. Пример сборки не приводится.
- `UNet` не проверяет, что размер входа делится на число пулингов; ошибка
  проявится при сборке skip-соединений.
- `Deeplabv3Plus` добавляет `as_encoder=True` в переданный
  `bb_preprop_kwargs` и меняет этот словарь.
- `Deeplabv3Plus` при передаче готовой модели требует не меньше пяти выходов:
  если передать обычный backbone, сборка упадёт с `ValueError`. При передаче
  имени энкодер строится автоматически.
- `make_fractal_unet` жёстко задаёт три выходных класса и число уровней;
  аргумент `out_filters` влияет только на промежуточные слои.
- `replace_head` ищет `Conv2D` только на верхнем уровне и обрезает модель после
  найденного слоя; модели с другой головой он не адаптирует.
