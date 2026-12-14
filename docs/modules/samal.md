# 🪄 samal.py — автоматическая сегментация SAM

Segment Anything Model HQ для разметки изображений: модель предлагает маски
объектов и возвращает готовую CVAT-подзадачу.

**Зависимости:** `segment-anything-hq`, `torch`, `numpy`, `opencv-python`,
`pandas`, `tqdm`, [`cvat.py`](cvat/README.md), [`cv_utils.py`](cv_utils.md),
[`pt_utils.py`](pt_utils.md), [`ml_utils.py`](ml_utils.md),
[`utils.py`](utils/README.md).

## 🚀 Примеры

Замените `frame_01.jpg` своим изображением; `sam_hq_vit_h.pth` при первом
запуске скачается в `~/models` (нужна сеть).

```python
# Разметить изображение
import cv2

from samal import SAM

image = cv2.imread('frame_01.jpg')[..., ::-1]
sam = SAM(model_path='sam_hq_vit_h.pth', use_tta=False)
df = sam.img2df(image)
print(df[['label', 'points']])
```

```python
# Собрать CVAT-подзадачу из файла
from samal import SAM

sam = SAM(model_path='sam_hq_vit_h.pth')
subtask = sam.img_file2subtask('frame_01.jpg')
df, file, true_frames = subtask
```

## 🏷️ Разметка кадров

### Маски и датафрейм

```python
import cv2

from samal import SAM

image = cv2.imread('frame_01.jpg')[..., ::-1]
sam = SAM(model_path='sam_hq_vit_h.pth')
masks = sam.img2masks(image)
df = SAM.masks2df(masks, label='object')
```

`img2df` объединяет два шага: `img2masks` возвращает маски в формате COCO, а
`SAM.masks2df` переводит их в строки CVAT. Если масок нет, `masks2df` падает
на объединении пустого списка, а не возвращает пустой датафрейм.

`masks2df` принимает `label`, чтобы сразу проставить метку всем объектам.
Без него `label` остаётся `None`: SAM не различает классы.

### Подзадача из файла

`img_file2subtask` читает изображение, применяет модель и возвращает кортеж
`(df, file, true_frames)` — ровно то, что ждут функции [`cvat.py`](cvat/README.md).
Для одного изображения `true_frames` равен `{0: 0}`.

## ⚙️ Постобработка масок

```python
from samal import SAM
from seg import DropByArea, Morphology

sam = SAM(
    model_path='sam_hq_vit_h.pth',
    postprocess_filters=[
        DropByArea(min_area=0.001),
        Morphology('close', 5),
    ],
)
```

Фильтры получают список [`Mask`](cv_utils.md) и возвращают новый список.
Фильтр может принимать `(masks)` или `(masks, img)`.

### Сбросить состояние

```python
from samal import SAM

sam = SAM(model_path='sam_hq_vit_h.pth')
sam.reset()
```

`reset()` вызывает `reset()` только у фильтров постобработки, у которых он
есть; модели и настройки TTA он не затрагивает.

## 🧩 Модели SAM

### Несколько моделей

```python
from samal import SAM

sam = SAM(
    model_path=['sam_hq_vit_h.pth', 'sam_hq_vit_l.pth'],
)
```

Маски всех моделей складываются в один список. Ровно один тип модели —
`vit_h`, `vit_l`, `vit_b` или `vit_tiny` — должен встречаться в полном пути к
файлу; иначе `SAM` не сможет выбрать архитектуру и бросит `ValueError`.

По умолчанию включён TTA: изображение отражается и поворачивается 8 способами,
а маски всех вариантов складываются в общий список без слияния и
дедупликации. Поэтому на выходе бывает несколько почти одинаковых масок, а
времени тратится примерно в 8 раз больше. Для обычной разметки отключайте
TTA через `use_tta=False`.

## ⚠️ Ограничения

- Модель скачивается в `~/models`, только если передано имя файла без папки
  и файла ещё нет. Путь с папкой используется как есть.
- `masks2df([])` бросает `ValueError`: пустой результат нужно обрабатывать
  до вызова функции.
- `SAM` не различает классы: в датафрейме заполняется `source='SAM'`, а
  `label` остаётся пустым (`None`). Метку можно задать аргументом `label` в
  `masks2df` или через [`LabelsConvertor`](labels.md).
- TTA улучшает контуры, но требует много памяти и времени; для больших
  изображений и пакетной обработки отключайте его (`use_tta=False`).
- `masks2df` векторизует маски в полигоны; для сложных объектов контур может
  содержать тысячи точек.
- Модуль предназначен для изображений; для видео используйте
  [sam2al.py](sam2al.md).
