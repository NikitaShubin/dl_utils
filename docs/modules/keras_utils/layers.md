# 🧱 keras_utils: слои и блоки

[← Индекс keras_utils](README.md)

Функции, собирающие фрагменты вычислительного графа Keras. Фабрики слоёв
(`NamingLayer`, `Resizing2DLike`) возвращают слой. Блоки (`res_block`,
`spatial_pyramid_pooling`, `global_pool_2D_with_bottleneck`,
`global_pool_conv2D`) принимают тензор и возвращают тензор. `fractal_unet_node`
может вернуть кортеж, `InputModel` — пару, а `global_pool_conv2D` при
`filters=0` — `None`.

## 🚀 Примеры

```python
# Назвать тензор для поиска в графе
from keras_utils import NamingLayer, layers

inp = layers.Input((256, 256, 3))
named = NamingLayer('features')(inp)
```

```python
# Собрать остаточный блок из готовых слоёв
from keras_utils import layers, res_block

inp = layers.Input((64, 64, 64))

def conv(x):
    return layers.Conv2D(64, 3, padding='same')(x)

out = res_block(inp, conv)
```

```python
# Масштабировать глубокий тензор под skip-соединение
from keras_utils import Resizing2DLike, layers

skip = layers.Input((128, 128, 64))
deep = layers.Input((32, 32, 256))
resized = Resizing2DLike(skip)(deep)
```

```python
# Создать новый вход и вернуть его вместе с тензором
from keras_utils import InputModel

img_input, inputs = InputModel(None, input_shape=(512, 512, 3))
```

## 🧱 Слои

### Дать тензору имя

```python
from keras_utils import NamingLayer, layers, models

inp = layers.Input((256, 256, 3))
named = NamingLayer('features')(inp)
model = models.Model(inp, named)

print(model.get_layer('features'))
```

`NamingLayer` — `Lambda`-слой без вычислений. Имя пригодится для поиска узла
в графе через [`get_model_elements`](models.md#-поиск-слоёв).

### Глобальный пулинг с bottleneck

```python
from keras_utils import global_pool_2D_with_bottleneck, layers

inp = layers.Input((64, 64, 128))
out = global_pool_2D_with_bottleneck(
    inp,
    bottleneck_size=0.25,
    out_size=1.0,
    mode='both',
)
```

Дробные `bottleneck_size` и `out_size` считаются как доли от числа каналов
входа. `mode` выбирает `avg`, `max` или `both`.

### Res-блок

`res_block` складывает вход и результат переданной функции. Число каналов и
размер должны совпадать, иначе `Add` бросит ошибку. Пример есть в разделе
[«Примеры»](#-примеры).

### Пирамидальный пулинг

```python
from keras_utils import layers, spatial_pyramid_pooling

inp = layers.Input((64, 64, 256))
out = spatial_pyramid_pooling(
    inp,
    dilation_rates=[0, 6, 12, 18],
    num_channels=256,
    dropout=0.1,
)
```

`0` в списке `dilation_rates` означает свёртку `1×1`; остальные значения —
`3×3` с прореживанием. Пустой список, скалярный `0` и `None` отключают ветки
пирамиды: вход проходит через `BatchNormalization` и активацию. Ветка
глобального среднего пулинга строится всегда. Ветка пирамиды и ветка
глобального пулинга проходят через `Conv2D(num_channels, 1, use_bias=False)`,
складываются, проходят `BN`, активацию и `Dropout`, если `dropout` не равен
`0`.

### Глобальная карта признаков

```python
from keras_utils import global_pool_conv2D, layers

inp = layers.Input((64, 64, 256))
out = global_pool_conv2D(inp, mode='both', filters=512)
```

Функция строит вектор из глобальных пулингов, выбранных через `mode`,
прогоняет его через `Conv2D + BN + ReLU` и растягивает обратно до размера
входа.

### Масштабировать под образец

Слой приводит пространственные размеры `deep` к размерам `skip`, не меняя
число каналов. Требует полностью определённых размеров у образца. Пример есть
в разделе [«Примеры»](#-примеры).

### Узел фрактальной U-Net

```python
from keras_utils import fractal_unet_node, layers

skip = layers.Input((64, 64, 32))
down = layers.Input((32, 32, 64))

out, new_skip = fractal_unet_node(
    skip_connection=skip,
    donwsampled=down,
    out_filters=32,
    latent_filters=16,
    use_out_skip=True,
)
```

Узел объединяет до трёх входов (`skip_connection`, `upsampled`,
`donwsampled`) и применяет `1×1 → DepthwiseConv → 1×1`. При
`use_out_skip=True` он возвращает результат и новый skip-тензор, при `False` —
только результат. Имя параметра `donwsampled` сохранено как в исходном коде.

### Универсальный вход

Если `input_tensor` задан, функция возвращает его и исходный вход графа.
Используйте это, когда модель встраивается в чужую предобработку. Если
передан `None`, создаётся новый вход с размером `input_shape`. Пример есть
в разделе [«Примеры»](#-примеры).

## ⚠️ Ограничения

- В `Sequential` встраиваются только функции, возвращающие слой
  (`NamingLayer`, `Resizing2DLike` после выбора образца). Блоки, принимающие
  тензор, используйте в функциональной модели.
- `global_pool_2D_with_bottleneck` и `Resizing2DLike` требуют определённого
  числа каналов или размера; при `None` в shape будет ошибка.
- `res_block` не подгоняет число каналов: несовпадение размеров — ошибка
  сборки.
- `fractal_unet_node` не проверяет согласованность размеров входов.
- `global_pool_conv2D` при `filters=0` возвращает `None`; вызывающий код
  должен это учитывать.
- У `InputModel` первый аргумент `input_tensor` обязателен: вызов только с
  `input_shape=` даёт `TypeError`. Передайте `None`, чтобы создать новый вход.
