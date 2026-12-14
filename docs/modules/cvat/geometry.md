# 📐 cvat: геометрия контуров

[← Индекс cvat](README.md)

`CVATPoints` — единый класс для прямоугольников, полигонов, эллипсов, точек и
ломаных. Он хранит координаты, тип и поворот, умеет конвертировать форматы и
рисовать себя на изображении.

## 🚀 Примеры

```python
# Создать прямоугольник и полигон из YOLO-формата
from cvat import CVATPoints

rectangle = CVATPoints.from_yolobbox(0.5, 0.4, 0.2, 0.3, imsize=(1080, 1920))
polygon = CVATPoints.from_yoloseg(
    [0.1, 0.1, 0.4, 0.1, 0.4, 0.4, 0.1, 0.4],
    imsize=(1080, 1920),
)
print(rectangle.flatten().tolist())  # [768.0, 270.0, 1152.0, 594.0]
print(polygon.points.shape)          # (4, 2)
```

```python
# Обрезать прямоугольник областью изображения
from cvat import CVATPoints

rectangle = CVATPoints([200, 200, 400, 400], 'rectangle')
cropped = rectangle.crop([100, 100, 300, 300])
print(cropped.flatten().tolist())  # [100, 100, 200, 200]
```

## 📐 Контуры CVAT

### Создать контур

```python
from cvat import CVATPoints

polygon = CVATPoints([100, 100, 200, 100, 200, 200], type_='polygon')
rectangle = CVATPoints.from_bbox(
    [100, 100, 200, 150],
    imsize=(1080, 1920),
    format='xyxy',
)
print(polygon.type, rectangle.type)  # polygon rectangle
```

`CVATPoints(points, type_='polygon')` принимает вектор координат или матрицу
`(n, 2)`. `from_bbox` по умолчанию ждёт формат `'xywh'`, поэтому `'xyxy'`
нужно указывать явно. Маску можно векторизовать через
`CVATPoints.from_mask` — на выходе получится полигон.

### Сменить тип

```python
from cvat import CVATPoints

polygon = CVATPoints([100, 100, 200, 100, 200, 200], type_='polygon')
rectangle = polygon.asrectangle()
back = rectangle.aspolygon()
print(rectangle.type, len(back.points))  # rectangle 4
```

`asrectangle` вписывает контур в минимальный прямоугольник, `aspolygon`
превращает прямоугольник в четырёхточечный полигон. `astype` делает то же
через строковое имя типа.

### Переместить и масштабировать

```python
from cvat import CVATPoints

rectangle = CVATPoints([100, 100, 200, 200], 'rectangle', imsize=(1080, 1920))
shifted = rectangle.shift([10, 20])
scaled = rectangle.scale([0.5, 0.5])
rotated = rectangle.rot90(1)
flipped = rectangle.fliplr()
print(shifted.flatten().tolist())  # [110, 120, 210, 220]
```

Все методы возвращают новый объект. `shift` и `scale` принимают пару
`(по x, по y)`; `scale` пропорционально меняет и `imsize`. `rot90` принимает
число поворотов на 90 градусов, `flip` — ось (`0` или `1`), а `fliplr` и
`flipud` — готовые обёртки.

### Обрезать

```python
from cvat import CVATPoints

rectangle = CVATPoints([200, 200, 400, 400], 'rectangle')
missing = rectangle.crop([500, 500, 600, 600])
print(missing)  # None
```

`crop` возвращает `None`, если пересечения нет. Метод работает только с
прямоугольниками: внутри вызывается пересечение `rectangle & rectangle`,
которое проверяет типы обоих операндов. Для полигона или эллипса `crop`
выбросит `AssertionError`; сначала приведите фигуру через `asrectangle`.

### Площадь и центр

```python
from cvat import CVATPoints

rectangle = CVATPoints([100, 100, 200, 200], 'rectangle')
print(rectangle.size())             # 10000
print(rectangle.center().tolist())  # [150.0, 150.0]
```

Для полигона `size` возвращает знаковую площадь через триангуляцию, для
`ellipse` — площадь эллипса, для `polyline` — длину, для `points` — число
точек. У самопересекающихся полигонов результат может быть некорректным.

### Склеить многоконтурный объект

```python
from cvat import CVATPoints

points = [100, 100, 300, 100, 300, 300, 100, 300, 100, 100]
polygon = CVATPoints(points, 'polygon')
fused = polygon.fuse_multipoly()
smart = polygon.smart_fuse_multipoly()
print(len(fused.points), len(smart.points))
```

CVAT иногда хранит объект с дырками как один контур с повторяющимися точками.
`fuse_multipoly` грубо убирает повторы, `smart_fuse_multipoly` пытается
сохранить форму.

### Упростить контур

```python
from cvat import CVATPoints

polygon = CVATPoints.from_yoloseg(
    [0.1, 0.1, 0.4, 0.1, 0.4, 0.4, 0.1, 0.4],
    imsize=(1080, 1920),
)
simplified = polygon.reducepoly(epsilon=2.0)
print(len(polygon.points), len(simplified.points))
```

`epsilon` — максимальное отклонение в пикселях. Чем больше значение, тем
меньше точек останется. Метод работает только с полигонами.

### Конвертировать в объект

```python
from cvat import CVATPoints
from cv_utils import BBox, Mask

polygon = CVATPoints(
    [100, 100, 200, 100, 200, 200],
    'polygon',
    imsize=(1080, 1920),
)
rectangle = polygon.asrectangle()
mask = Mask(**polygon.to_Mask_kwargs())
bbox = BBox(**rectangle.to_BBox_kwargs())
print(mask.array.shape, bbox.xyxy.tolist())
```

`to_Mask_kwargs` и `to_BBox_kwargs` возвращают словари для конструкторов
`cv_utils.Mask` и `cv_utils.BBox`; оба используют `asrectangle`, поэтому
`points` не поддерживают. Обратные конструкторы — `CVATPoints.from_mask` и
`CVATPoints.from_bbox`.

### Нарисовать

```python
import numpy as np
from cvat import CVATPoints

image = np.zeros((1080, 1920, 3), dtype=np.uint8)
points = CVATPoints.from_yolobbox(0.5, 0.4, 0.2, 0.3, image.shape[:2])
image = points.draw(image, color=(255, 0, 0), thickness=2)
print(image.shape)  # (1080, 1920, 3)
```

`draw` возвращает изображение; `show` выводит его через `matplotlib`.
Изображение должно быть в RGB.

### Треугольники

```python
from cvat import CVATPoints, Triangle

polygon = CVATPoints([100, 100, 200, 100, 200, 200], 'polygon')
triangles = Triangle.poly2triangles(polygon.points)
print(len(triangles), Triangle.triangles_area(triangles))
```

`Triangle` используется внутри `CVATPoints.size()` для полигонов. Вручную его
удобно применять для проверки площади сложных полигонов.

## ⚠️ Ограничения

- `crop` поддерживает только прямоугольники: `__and__` требует, чтобы оба
  операнда имели тип `rectangle`.
- `size` для полигона возвращает знаковую площадь; при обходе контура в
  обратную сторону значение будет отрицательным.
- `reducepoly` требует тип `polygon` и не упрощает другие фигуры.
- `asrectangle` не поддерживает `points`; для `tag` нужен `imsize`, иначе
  метод бросает `ValueError`. `to_Mask_kwargs` и `to_BBox_kwargs` наследуют
  это ограничение.
- Поворот применяется при создании, если не передан
  `rotate_immediately=False`; повёрнутый прямоугольник или эллипс при этом
  становится полигоном.
- `fuse_multipoly` эвристичен: на сложных дырках результат может отличаться от
  ожидаемого.
- `CVATPoints` не хранит метку: она передаётся в `to_dfrow(label=...)` и
  попадает в датафрейм.
