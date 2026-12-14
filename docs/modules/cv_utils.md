# 📷 cv_utils.py — маски, рамки и метрики совпадения

Модуль собирает `Mask` и `BBox`: арифметику, морфологию и метрики масок и
рамок, матрицы попарных значений и NMS, а также конвертацию COCO и GIF.

**Зависимости:** [`utils.py`](utils/README.md), NumPy, OpenCV, Matplotlib,
IPython, Pillow, `tqdm`. Matplotlib, IPython, Pillow и `tqdm` импортируются
на уровне модуля, даже если графика и GIF не используются.

## 🚀 Примеры

```python
# Маска из массива: площадь, рамка и перевод в BBox
import numpy as np
from cv_utils import Mask

mask = Mask(np.zeros((100, 100), dtype=bool))
mask.array[20:60, 30:70] = True

print(mask.area())                       # 1600
print(mask.rectangle())                  # (30, 20, 70, 60)
print(mask.asbbox())                     # (30, 20, 40, 40)
print(mask.asBBox().xyxy)                # [30 20 70 60]
```

```python
# Рамка из YOLO-координат и её IoU с эталоном
from cv_utils import BBox

prediction = BBox.from_yolo((0.5, 0.45, 0.2, 0.3), imsize=(1080, 1920))
target = BBox.from_format((900, 450, 1100, 800), format='xyxy')
print(round(prediction.Jaccard_with(target), 3))  # 0.256
```

```python
# Подавить дубликаты детекций одной метки
from cv_utils import BBox, NMS

detections = [
    BBox.from_format((10, 10, 50, 50), format='xywh',
                     attribs={'label': 'car', 'confidence': 0.9}),
    BBox.from_format((12, 12, 50, 50), format='xywh',
                     attribs={'label': 'car', 'confidence': 0.7}),
]
kept = NMS(minIoU=0.5)(detections)
print(len(kept))  # 1
```

## 🖌️ Маски

`Mask(array, area='auto', rect='auto', attribs={})` принимает только
двумерный `numpy.ndarray` и копирует его. `area()` считает число ненулевых
пикселей, а не сумму значений. `rectangle()` возвращает `(x0, y0, x1, y1)`,
где правые границы исключающие; для пустой маски — `None`. `asbbox(format)`
возвращает `xywh` или `xyxy`, `asBBox()` — объект `BBox` с теми же `attribs`.
`to_image(dtype)` принимает маски `bool`, `uint8` и `float`: `bool` в `uint8`
даёт 0/255, `uint8` в `float` — 0..1, `float` приводится к запрошенному типу.
`astype(dtype)` возвращает новую маску, `copy()` — копию массива и тот же
словарь `attribs`.

### Морфология

Операторы `&`, `|`, `-`, `~`; `*` — дилатация, `/` — эрозия, `**` — закрытие,
`//` — открытие. Целое `kernel` задаёт диаметр круглого ядра, дробное — долю
эквивалентного диаметра сегмента, массив используется как есть; `morphology()`
принимает тип операции OpenCV. `edges(external=True)` возвращает внешнюю
морфологическую границу маски, `external=False` — внутреннюю; есть также
`rot90`, `flip`, `fliplr`, `flipud`.

```python
# Дилатация и эрозия бинарной маски
import numpy as np
from cv_utils import Mask

mask = Mask(np.zeros((50, 50), dtype=bool))
mask.array[10:40, 10:40] = True

dilated = mask * 3
eroded = mask / 3
print(mask.area(), dilated.area(), eroded.area())  # 900 1024 784
```

### Метрики

`Jaccard_with` — IoU, `Dice_with` — `2J/(J+1)`, `Overlap_with` — доля меньшей
маски в пересечении. `JaccardDiceOverlap_with` возвращает все три значения
`(J, D, O)`; всегда `J <= D <= O`. `is_rect_intersection_with()` проверяет
только обрамляющие рамки.

```python
# Сравнить две пересекающиеся маски по трём метрикам
import numpy as np
from cv_utils import Mask

mask_a = Mask(np.zeros((100, 100), dtype=bool))
mask_b = Mask(np.zeros((100, 100), dtype=bool))
mask_a.array[10:50, 10:50] = True
mask_b.array[20:60, 20:60] = True

iou, dice, overlap = mask_a.JaccardDiceOverlap_with(mask_b)
print(f'{iou:.3f} {dice:.3f} {overlap:.3f}')  # 0.391 0.562 0.562
```

### Сегменты и эллипсы

`split_segments()` находит связные компоненты и возвращает список `Mask`.
`fitEllipse()` аппроксимирует эллипсами все контуры длиной не меньше 10
точек; `est=True` добавляет к эллипсу исходную и целевую маски и метрики
`IoU`, `Dice`, `Overlap`.

```python
# Найти сегмент и аппроксимировать его эллипсом
import cv2
import numpy as np
from cv_utils import Mask

array = np.zeros((100, 100), dtype=np.uint8)
cv2.ellipse(array, (50, 50), (30, 20), 0, 0, 360, 255, -1)
mask = Mask(array)

print(len(mask.split_segments()))  # 1
print(mask.fitEllipse()[0][0])     # (~50, 50)
```

Центр эллипса близок к `(50, 50)`; точное значение зависит от аппроксимации
контура.

### COCO

`as_COCO_annotation()` возвращает `segmentation`, `bbox` в `xywh` и `area`;
`from_COCO_annotation()` читает те же поля. `segmentation` должен быть готовым
двумерным массивом, как у [`SAM`](samal.md), а не списком полигонов.

```python
# Сохранить и восстановить COCO-аннотацию
import numpy as np
from cv_utils import Mask

mask = Mask(np.eye(10, dtype=bool))
annotation = mask.as_COCO_annotation()
restored = Mask.from_COCO_annotation(annotation)
print(annotation['bbox'], restored.area())  # (0, 0, 10, 10) 10
```

## 🔲 Рамки

`BBox(xyxy=None, imsize=None, attribs={})` хранит координаты в `xyxy`, размер
изображения в `imsize` и метаданные в `attribs`. `from_format(...,
format='xywh')` принимает `xywh` и `xyxy`; `from_yolo` — нормализованные
`cx, cy, w, h`, где `imsize=(height, width)`, как `frame.shape[:2]`. Без
`imsize` координаты остаются относительными. `area()` не нормализует углы:
при произвольном порядке вызывайте `straight()`. `copy()` дублирует рамку и
`attribs`. `&` даёт пересечение (`None`, только если рамки не пересекаются и
не касаются; касание — рамка нулевой площади), `|` — объединение.

```python
# Площадь, пересечение, объединение и IoU двух рамок
from cv_utils import BBox

box = BBox.from_format((10, 10, 50, 50), format='xywh')
other = BBox.from_format((30, 30, 30, 30), format='xywh')

print(box.area())                 # 2500
print((box & other).xyxy)         # [30 30 60 60]
print((box | other).xyxy)         # [10 10 60 60]
print(box.Jaccard_with(other))    # 0.36
```

Метрики `BBox` те же, что у `Mask`; `intersection_area_with` возвращает
площадь пересечения.

## 📊 Матрицы связности

`build_IoU_matrix(objs1, objs2=None, diag_val=1., desc=None, num_procs=0)`
принимает список `Mask` или `BBox` и возвращает матрицу попарных IoU; без
второго списка матрица квадратная, на диагонали стоит `diag_val`.
`build_JaccardDiceOverlap_matrixs(..., diag_val=(1., 1., 1.),
**mpmap_kwargs)` возвращает три матрицы `(J, D, O)`.

```python
# Матрицы IoU и Jaccard/Dice/Overlap для списка масок
import numpy as np
from cv_utils import (
    Mask,
    build_IoU_matrix,
    build_JaccardDiceOverlap_matrixs,
)

masks = [Mask(np.zeros((100, 100), dtype=bool)) for _ in range(2)]
masks[0].array[10:50, 10:50] = True
masks[1].array[20:60, 20:60] = True

iou = build_IoU_matrix(masks, num_procs=1)
j_mat, d_mat, o_mat = build_JaccardDiceOverlap_matrixs(
    masks, num_procs=1,
)
print(iou.shape, round(j_mat[0, 1], 3))  # (2, 2) 0.391
```

Для масок `num_procs=0` запускает [`mpmap`](utils/parallel.md) на всех ядрах:
в скрипте нужен `if __name__ == '__main__':` или `num_procs=1`. Матрицы рамок
всегда считаются в одном процессе, `num_procs` для них игнорируется.
Специализированные варианты — `build_masks_*` и `build_bboxes_*`.

## 🧹 NMS

`NMS(minIoU=0.5)` группирует объекты по `attribs['label']` и подавляет
пересечения только внутри группы, а объекты без `label` попадают в общую
группу. Пары с IoU не меньше `minIoU` считаются дубликатами. `confidence`
нужен только группе из двух и более объектов: без него `sort_by_attrib`
бросает `ValueError`.

```python
# Разные метки не подавляют друг друга
from cv_utils import BBox, NMS

detections = [
    BBox.from_format((10, 10, 50, 50), format='xywh',
                     attribs={'label': 'car', 'confidence': 0.9}),
    BBox.from_format((12, 12, 50, 50), format='xywh',
                     attribs={'label': 'truck', 'confidence': 0.8}),
]
kept = NMS(minIoU=0.5)(detections)
print(len(kept))  # 2
```

`NMS` работает с `Mask` и `BBox`; список должен быть однородным. Для `Mask`
он строит матрицу IoU через [`mpmap`](utils/parallel.md): в скрипте нужен
`if __name__ == '__main__':`, а параметра `num_procs` у `NMS` нет. Он подходит
как фильтр постобработки [`GDino`](gdinoal.md).

## 🎨 Визуализация

```python
# Наложить маску на цветной кадр
import numpy as np
from cv_utils import Mask

mask = Mask(np.zeros((100, 100), dtype=bool))
mask.array[20:60, 30:70] = True
image = np.zeros((100, 100, 3), dtype=np.uint8)

image = mask.draw(image, color=(0, 255, 0), alpha=0.4)
```

```python
# Нарисовать рамку на отдельном полотне
from cv_utils import BBox

box = BBox.from_format(
    (10, 10, 50, 50), format='xywh', imsize=(120, 160))
canvas = box.draw(color=(0, 255, 0), thickness=2)
```

`draw()` возвращает изображение и не показывает его; `show()` выводит через
Matplotlib. Оба `draw` принимают `color` и `alpha`; `BBox.draw` также принимает
`thickness` и создаёт полотно, если `img` не передан: размер берётся из
`imsize` объекта.

## 🧩 Служебные функции

`split_by_attrib(objs, attrib='label', as_dict=False)` делит список по
значению атрибута: без `as_dict` возвращает список групп и добавляет группу
объектов без атрибута, с `as_dict=True` — `(словарь, остаток)`.
`sort_by_attrib(objs, attrib='confidence', key=None, descending=True,
nonmarked='first')` сортирует по атрибуту; `nonmarked='first'` или `'last'`
задаёт место объектов без атрибута, иначе при их наличии будет `ValueError`.
На них держится `NMS`.

```python
# Сгруппировать, отсортировать и замерить время
from cv_utils import BBox, PrintInfo, sort_by_attrib, split_by_attrib

boxes = [
    BBox.from_format((0, 0, 10, 10), format='xywh',
                     attribs={'label': 'car', 'confidence': 0.8}),
    BBox.from_format((20, 20, 10, 10), format='xywh',
                     attribs={'label': 'bus', 'confidence': 0.9}),
]
groups = split_by_attrib(boxes)
ordered = PrintInfo(sort_by_attrib, 'sort')(boxes)
print([len(group) for group in groups])              # [1, 1, 0]
print([box.attribs['confidence'] for box in ordered])  # [0.8, 0.9]
```

`PrintInfo` — декоратор: печатает размер списка до и после и время.
`float2uin8` умножает `float`-изображение на 255 и приводит к `uint8`.
`video2gif` собирает кадры `H×W` или `H×W×C` в GIF; `duration` задаёт
миллисекунды на кадр.

```python
# Собрать GIF из массива кадров
import numpy as np
from cv_utils import float2uin8, video2gif

frames = [float2uin8(np.random.rand(32, 32, 3)) for _ in range(4)]
video2gif(frames, 'preview.gif', duration=100)
```

## 🔧 Как устроено

- `Mask` хранит копию массива; операторы возвращают новый объект, но не
  переносят `attribs`.
- `BBox` хранит `xyxy`; `&` и `|` возвращают новые объекты и копируют
  `attribs` исходной рамки.
- `build_masks_*` передают `num_procs` в [`mpmap`](utils/parallel.md), версии
  для рамок принудительно ставят `num_procs=1`.
- `NMS` строит матрицу IoU внутри каждой группы меток и исключает объекты,
  которые идут позже в порядке обхода.

## ⚠️ Ограничения

- Конструктор `Mask` принимает только двумерный массив. При передаче
  изображения `Mask.draw` требует совпадения размера; без изображения
  создаётся отдельное полотно. Цветность результата зависит от изображения и
  `color`.
- `area()` и `rectangle()` кешируются: прямое изменение `mask.array` после
  первого вызова не обновляет результат.
- Пустая маска: `rectangle()` возвращает `None`, а `asbbox()` и `asBBox()` на
  ней падают.
- `&`, `|` и `-` требуют одинаковый `dtype` у масок.
- `attribs={}` — общий изменяемый аргумент по умолчанию: объекты без своего
  словаря делят его; `Mask.copy()` сохраняет тот же словарь, `BBox.copy()`
  копирует.
- `fitEllipse()` пропускает контуры короче 10 точек.
- `float2uin8` не обрезает значения: вне диапазона 0..1 они переполняются.
- `from_COCO_annotation()` доверяет полям `bbox` и `area` и не пересчитывает
  их.
- `BBox.draw()` без `img` и `imsize` создаёт полотно `(y1, x1)`, а не
  `(height, width)`.
- `sort_by_attrib(descending=True)` сейчас сортирует по возрастанию, поэтому
  `NMS` оставляет объект с меньшей уверенностью.
- `NMS` не реализует soft-NMS и не подавляет вложенные объекты разных классов.
- Попиксельные метрики дороже сравнения рамок.
