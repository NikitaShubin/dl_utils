# 🔥 pt_utils.py — утилиты PyTorch

Выбор устройства, безопасная дисперсия, датасет сегментации и пара слоёв для
адресной передачи признаков.

**Зависимости:** `torch`, `numpy`, `opencv-python`.

## 🚀 Примеры

```python
# Выбрать доступное устройство и перенести тензор
import torch

from pt_utils import AutoDevice

device = AutoDevice()
tensor = device.to(torch.randn(2, 3))
print(device)  # cuda, mps или cpu
```

Для примера подготовьте датасет с подпапками `inp` и `out`. Путь
`dataset/train` — заглушка, замените его на свой путь.

```python
# Загрузить сегментационный датасет
from pt_utils import SegDataset

dataset = SegDataset('dataset/train', num_classes=4)
image, mask = dataset[0]
print(image.shape, mask.shape)  # (H, W, 3) (H, W, 4)
```

```python
# Посчитать дисперсию без NaN на коротких осях
import torch

from pt_utils import safe_var

tensor = torch.randn(4, 4)
variance = safe_var(tensor, dim=-1)
print(variance.shape)  # torch.Size([4])
```

```python
# Передать признаки между ветками разного масштаба
import torch

from pt_utils import Receiver, Sender

sender = Sender(in_channels=64, out_channels=128, kernel_size=2)
receiver = Receiver(in_channels=128, out_channels=64, kernel_size=2)
message = receiver(sender(torch.randn(1, 64, 32, 32)))
print(message.shape)  # torch.Size([1, 64, 32, 32])
```

## 🖥️ Устройство

### Выбрать устройство

```python
from pt_utils import AutoDevice

device = AutoDevice('cpu')
print(device.device)  # cpu
```

`AutoDevice` при инициализации настраивает TF32 для GPU Ampere и новее.
Метод `to()` переносит на выбранное устройство и тензоры, и модули `torch`.

## 📥 Загрузка датасета

`SegDataset(path, transforms=None, num_classes=None)` читает пары из
`path/inp` и `path/out`: изображение как BGR, маску как одноканальное
изображение. Изображение переводится в RGB и остаётся `uint8`.

Если задан `num_classes`, маска возвращается в one-hot виде. Перед
кодированием она делится на 255, поэтому в файлах должны быть только
значения `0` и `255`; индексы классов `0..N-1` не поддерживаются. Значения
`1..254` после деления тоже дают `0`.

`transforms` вызывается как `transforms(image=image, mask=mask)` и должен
вернуть отображение с ключами `image` и `mask`.

## 🎲 Дисперсия

### Безопасная дисперсия

```python
import torch

from pt_utils import safe_var

short = torch.randn(4, 1)
print(safe_var(short, dim=-1)[0].item())  # 0.0
print(safe_var(short, dim=-1, default_value=-1.)[0].item())  # -1.0
```

Обычный `torch.var` возвращает `NaN`, если элементов меньше двух. `safe_var`
проверяет число элементов по форме и подставляет `default_value` вместо
такого результата. `correction` задаёт поправку на степени свободы; в NumPy
этот параметр называется `ddof`.

### Вспомогательные функции

```python
import torch

from pt_utils import get_redused_shape, has_var_sufficient_elements

tensor = torch.zeros(2, 3)
print(get_redused_shape(tensor, dim=1))  # torch.Size([2])
print(has_var_sufficient_elements(tensor, dim=1, correction=1))  # True
```

`get_redused_shape` повторяет форму результата reduction без его вычисления.
`has_var_sufficient_elements` проверяет, что элементов по выбранным осям
больше `correction`; обе функции вызывает `safe_var`.

## 🧱 Слои

### Слои Sender и Receiver

`Sender` повышает разрешение транспонированной свёрткой с шагом
`kernel_size`, `Receiver` понижает его свёрткой с прореживанием. Используйте
пару в архитектурах, где признаки передаются между ветками разного масштаба.

```python
from pt_utils import Receiver

print(Receiver.pair([2, 4]))  # (2, 4)
```

`Receiver.pair` возвращает пару значений. Список или кортеж длины 1 он
дублирует, пару передаёт как есть, а для списка или кортежа другой длины
поднимает `ValueError`. Скаляр и значение другого типа возвращаются парой
без проверки.

## ⚠️ Ограничения

- `AutoDevice.get_avliable_device` проверяет CUDA, затем MPS, затем CPU.
  Конкретный номер GPU не выбирается, а TF32 настраивается по возможностям
  GPU 0, даже если выбран другой индекс.
- `SegDataset` сопоставляет файлы по алфавиту и требует совпадения имён без
  расширения. Лишние файлы в конце одного из списков молча отбрасываются
  через `zip`; лишний файл в середине сдвигает пары и вызывает `ValueError`.
- `SegDataset` с `num_classes` понимает только маски `0/255`: маска `0/1`
  после деления на 255 станет полностью фоновой.
- `safe_var` не заменяет `torch.var` в автотрассировке: ветвление по размеру
  тензора может быть невидимо для графа.
- `Receiver` принимает целое или список/кортеж из одного или двух размеров
  `kernel_size`. Список или кортеж другой длины поднимает `ValueError` в
  `Receiver.pair`.
