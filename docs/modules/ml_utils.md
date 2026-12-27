# 📈 ml_utils.py — общие ML-помощники

Пути к моделям, one-hot, перестановка осей тензора и разбиение выборки.

**Зависимости:** `numpy`, `scikit-learn`, [`utils.py`](utils/README.md).

## 🚀 Примеры

```python
# Найти модель в ~/models
from ml_utils import model2home

model_path = model2home('sam_hq_vit_h.pth')
print(model_path.name)  # sam_hq_vit_h.pth
```

Если файла нет в текущей папке, `model_path` указывает на
`~/models/sam_hq_vit_h.pth`.

```python
# Сделать one-hot из масок
import numpy as np

from ml_utils import ohe

masks = np.array([[0, 1], [2, 0]], dtype=np.int64)
one_hot = ohe(masks, num_classes=3)
print(one_hot.shape)  # (2, 2, 3)
```

```python
# Переставить оси тензора
import numpy as np

from ml_utils import nchw2nhwc

batch_nhwc = nchw2nhwc(np.zeros((1, 3, 224, 224)))
print(batch_nhwc.shape)  # (1, 224, 224, 3)
```

```python
# Разбить выборку на train/val/test
from ml_utils import train_val_test_split

samples = list(range(100))
train, val, test = train_val_test_split(samples, val_size=0.2, test_size=0.1)
print(len(train), len(val), len(test))  # 70 20 10
```

## 🔍 Поиск модели

### Найти модель в `~/models`

`model2home` принимает имя файла или путь. Если передан только имя, а такого
файла нет в текущей папке, путь достраивается до `~/models/<имя>`. Папка
`~/models` создаётся автоматически. Если файл существует или путь содержит
директории, он возвращается без изменений.

## 🔢 Работа с тензорами

### Переставить оси тензора

```python
import numpy as np

from ml_utils import chw2hwc, hwc2chw

image_chw = np.zeros((3, 512, 1024))
print(chw2hwc(image_chw).shape)          # (512, 1024, 3)
print(hwc2chw(chw2hwc(image_chw)).shape)  # (3, 512, 1024)
```

Доступны `nchw2nhwc`, `nhwc2nchw`, `chw2hwc`, `hwc2chw`. Все функции
возвращают представление без копирования, если позволяет раскладка памяти.

### Понять, где каналы

```python
from ml_utils import is_channel_first

print(is_channel_first((1, 3, 512, 1024)))  # True
print(is_channel_first((1, 512, 1024, 3)))  # False
```

Функция смотрит на форму: канал считается первым, если его размер меньше
остальных измерений и входит в `{1, 2, 3, 4}`. Для четырёхмерной формы
первое измерение считается батчем и отбрасывается.

### One-hot для масок

```python
import numpy as np

from ml_utils import ohe

masks = np.array([0, 2], dtype=np.int64)
print(ohe(masks, num_classes=3).shape)  # (2, 3)
```

`ohe` индексирует единичную матрицу значениями маски, поэтому форма входа
сохраняется и добавляется ось классов.

## ✂️ Выборка

### Разбить выборку

Пример есть в разделе [«Примеры»](#-примеры). Абсолютные размеры задаются
так же, как доли: `val_size=20, test_size=10`.

`train_val_test_split` принимает доли или абсолютные размеры. Оба размера
должны быть одного типа: два целых числа или две доли. Сумма проверяется по
длине выборки или по единице.

`soft_train_test_split` делит выборку на две части и вызывает
`sklearn.model_selection.train_test_split`. Если sklearn бросает `ValueError`
(например, при `test_size=0` или слишком маленькой выборке), функция не
прерывает работу: она отдаёт все данные одной стороне — тестовой, если
запрошенная доля больше 0.5, иначе обучающей. Для пустого входа возвращаются
пустые объекты того же типа, если тип создаётся без аргументов (`list`,
`tuple`). Например, `numpy.ndarray()` падает с `TypeError`.
`train_val_test_split` вызывает её дважды.

```python
from ml_utils import soft_train_test_split

train, test = soft_train_test_split(list(range(10)), test_size=0.2)
print(len(train), len(test))  # 8 2
```

## ⚠️ Ограничения

- `model2home` не скачивает модели и не проверяет существование файла после
  подстановки: он только строит путь. Загрузку выполняет вызывающий код.
- `is_channel_first` — эвристика по форме, а не по смыслу тензора. Для
  маленьких изображений с большим числом каналов она может ошибиться, а для
  формы не из 3–4 измерений или с неоднозначным каналом бросает `ValueError`.
- `ohe` возвращает `float32`; для экономии памяти приводите результат к
  `uint8` самостоятельно. Отрицательные значения маски трактуются как
  индексы с конца.
- `train_val_test_split` требует, чтобы `val_size` и `test_size` были одного
  типа; иначе бросает `ValueError`.
