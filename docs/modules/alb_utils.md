# 🌫️ alb_utils.py — расширения Albumentations

Обёртка для совместных преобразований изображения и маски и пылевая взвесь.

**Зависимости:** `albumentations`, `numpy`, [`utils.py`](utils/README.md).

Примеры читают локальный файл `frame_01.jpg`: это заглушка, подставьте свой
путь.

## 🚀 Примеры

```python
# Применить аугментации к изображению и маске
import albumentations as A
import cv2
import numpy as np

from alb_utils import AlbTransforms

image = cv2.imread('frame_01.jpg')[..., ::-1]
mask = np.zeros(image.shape[:2], np.uint8)

transform = AlbTransforms([A.HorizontalFlip(p=0.5)])
image, mask = transform.image_mask_func(image, mask)
```

```python
# Наложить пыль на изображение
import cv2

from alb_utils import RandomDust

image = cv2.imread('frame_01.jpg')[..., ::-1]
dust = RandomDust(color=(210, 190, 160), fog_coef_range=(0.1, 0.3))
image_with_dust = dust(image=image)['image']
```

## 🧩 Преобразования

### Преобразовать изображение и маску вместе

`AlbTransforms` принимает один функтор или список преобразований. Список
объединяется через `A.Compose`, поэтому изображение и маска преобразуются
согласованно. `image_mask_func(image, mask)` возвращает пару в том же порядке.
Такую пару можно передавать в [`mpmap`](utils/parallel.md): она ожидает
позиционные аргументы:

```python
import albumentations as A
import cv2
import numpy as np

from alb_utils import AlbTransforms
from utils import mpmap

transform = AlbTransforms([A.HorizontalFlip(p=1)])
image = cv2.imread('frame_01.jpg')[..., ::-1]
mask = np.zeros(image.shape[:2], np.uint8)

results = mpmap(
    transform.image_mask_func,
    [image, image],
    [mask, mask],
    desc='Аугментация',
)
```

### Собрать преобразование без обёртки

```python
import albumentations as A

from alb_utils import AlbTransforms

transform = AlbTransforms.compose_transforms(
    [A.HorizontalFlip(p=0.5), A.RandomBrightnessContrast(p=0.2)],
    return_None=True,
)
```

`compose_transforms` возвращает готовый `A.Compose` из списка, пропускает
готовый функтор и обрабатывает `None`. При `return_None=True` для `None`
возвращается `None`, иначе — функция, возвращающая аргументы без изменений.
Этот вариант используют [`tf_utils.py`](tf_utils.md) для необязательных
аугментаций.

## 🌫️ Пыль

### Наложить пыль на изображение

`RandomDust` наследуется от `A.RandomFog`, но не размывает картинку и
принимает цвет пыли. `color` задаётся в RGB, `fog_coef_range` — доля
запылённости. Результат возвращается в словаре Albumentations под ключом
`image`.

## ⚠️ Ограничения

- `AlbTransforms` не проверяет, что все преобразования поддерживают маску;
  `A.Compose` молча пропустит лишние цели.
- `AlbTransforms()` без преобразования оставляет `transform=None`;
  `image_mask_func` и вызов экземпляра после этого падают.
- `RandomDust` требует трёхканальное изображение: цвет пыли раскладывается по
  каналам RGB.
- Параметры `fog_coef_range` и другие общие параметры относятся к
  `A.RandomFog`; их поведение меняется вместе с версией Albumentations.
- `image_mask_func` ожидает от преобразования словарь с ключами `image` и
  `mask`, как у `A.Compose`.
