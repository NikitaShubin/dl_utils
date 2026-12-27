# 🖌️ seg.py — сегменты и сегментационные датасеты

Фильтры списков масок, подгонка контуров и сохранение CVAT-задач в датасет
`inp`/`out` для обучения сегментации.

**Зависимости:** `numpy`, `opencv-python`, `pandas`, `tqdm`, `numba`;
файлы [`cv_utils.py`](cv_utils.md), [`cvat.py`](cvat/README.md),
[`utils.py`](utils/README.md). Через `cvat.py` нужен и
[`video_utils.py`](video_utils.md); внешние пакеты этих файлов ставятся
отдельно. Для примера сохранения нужен ещё [`labels.py`](labels.md) с
`openpyxl`; сам `seg.py` его не импортирует.

Примеры используют локальные папки и файлы как заглушки: `backups/` с
распакованными бекапами CVAT, таблицы `labels.xlsx` и `superlabels.xlsx`,
пути `dataset/segmentation/...`. Подставьте свои пути.

## 🚀 Примеры

```python
# Подогнать контуры двух объектов одной группы
from cvat import add_row2df
from seg import fit_segments_in_df

df = add_row2df(
    None,
    label='object',
    frame=0,
    true_frame=0,
    type='polygon',
    points=[10, 10, 50, 10, 50, 50, 10, 50],
    group=1,
)
df = add_row2df(
    df,
    label='object',
    frame=0,
    true_frame=0,
    type='polygon',
    points=[30, 30, 60, 30, 60, 60, 30, 60],
    group=1,
)
df = fit_segments_in_df(df, imsize=(64, 64), fuse_by_groups=True)
```

```python
# Отфильтровать маски по площади
import numpy as np

from cv_utils import Mask
from seg import DropByArea, Morphology

mask = Mask(np.zeros((64, 64), np.uint8))
mask.array[16:48, 16:48] = 1
masks = Morphology('close', kernel=5)([mask])
masks = DropByArea(min_area=100)(masks)
```

```python
# Сохранить задачи в датасет segmentation
from cvat import cvat_backups2tasks
from labels import LabelsConvertor
from seg import save_tasks2segmentation_dataset

tasks = cvat_backups2tasks('backups')
labels_convertor = LabelsConvertor(
    'labels.xlsx',
    'superlabels.xlsx',
    main_dict='label2superind',
    values2raise=[],  # -2 обрабатывает seg, а не конвертор
)
save_tasks2segmentation_dataset(
    tasks[:8],
    'dataset/segmentation/train',
    labels_convertor,
    make_preview=True,
)
```

## ✏️ Подгонка контуров

### Подогнать контуры в датафрейме

```python
from cvat import add_row2df
from seg import fit_segments_in_df

df = add_row2df(
    None,
    label='object',
    frame=0,
    true_frame=0,
    type='polygon',
    points=[10, 10, 50, 10, 50, 50, 10, 50],
    group=0,
)
df = add_row2df(
    df,
    label='object',
    frame=0,
    true_frame=0,
    type='polygon',
    points=[20, 20, 40, 20, 40, 40, 20, 40],
    group=0,
)
df = fit_segments_in_df(df, imsize=(64, 64), drop_small_parts=True)
```

Функция делает так, чтобы каждый пиксель принадлежал ровно одному сегменту.
`fuse_by_groups=True` объединяет сегменты одной группы и метки в один объект;
при `fuse_by_groups=False` вложенные сегменты вычитаются, но строки остаются
раздельными. `drop_small_parts=True` выбрасывает мелкие осколки после
вычитания.

`imsize` обязателен: функция не угадывает размер изображения из данных.
Работает с датафреймами без интерполяции или после
[`interpolate_df`](cvat/processing.md). Многоугольники с менее чем тремя
точками после подгонки удаляются, а число удалённых строк печатается.

## 🧹 Фильтрация

### Фильтровать маски

```python
import numpy as np

from cv_utils import Mask
from seg import DropByArea, DropDuplicates

masks = []
for x0, y0 in [(10, 10), (30, 30)]:
    mask = Mask(np.zeros((64, 64), np.uint8))
    mask.array[y0:y0 + 30, x0:x0 + 30] = 1
    masks.append(mask)

masks = DropByArea(min_area=0.001, max_area=0.4)(masks)
masks = DropDuplicates(max_iou=0.85)(masks)
```

`DropByArea` считает долей площади изображения только значение строго между
`0` и `1`. Остальные значения, включая `0`, `1` и отрицательные, сравниваются
с площадью в пикселях напрямую. `DropDuplicates` сравнивает пары масок по
площади и IoU и оставляет одну из почти совпадающих. `Morphology` сглаживает
или утончает контуры. Тип операции задаётся строкой (`'close'`, `'open'`,
`'dilate'`, `'erode'`), а ядро — целым числом, долей или матрицей.

`masks` — список объектов [`Mask`](cv_utils.md). Получить его из
CVAT-датафрейма можно через [`df2masks`](cvat/dataframes.md); фильтры не
принимают голые numpy-массивы.

## 🧩 Вложенные маски

### Разложить вложенные маски

```python
import numpy as np

from cv_utils import Mask
from seg import Cutter, Decompose

outer = Mask(np.zeros((64, 64), np.uint8))
outer.array[8:56, 8:56] = 1

inner = Mask(np.zeros((64, 64), np.uint8))
inner.array[24:40, 24:40] = 1

masks = Cutter(min_overlap=0.9)([outer, inner])
masks = Decompose(min_overlap=0.9, steps=2)(masks)
```

`Cutter` вычитает меньшие сегменты из больших. `Decompose` перебирает
варианты вычитания.

### Выбрать главный сегмент

```python
import numpy as np

from cv_utils import Mask
from seg import MajorSegment

mask_of_interest = Mask(np.zeros((64, 64), np.uint8))
mask_of_interest.array[16:48, 16:48] = 1

masks = [
    Mask(np.zeros((64, 64), np.uint8)),
    Mask(np.zeros((64, 64), np.uint8)),
]
masks[0].array[8:56, 8:56] = 1
masks[1].array[32:48, 32:48] = 1
masks = MajorSegment(mask_of_interest)(masks)
```

Оставляется маска с максимальным IoU к шаблону; вложенные в неё меньшие
сегменты удаляются, а из больших она вычитается.

## 💾 Сохранение датасета

### Сохранить датасет

```python
from cvat import cvat_backups2tasks
from labels import LabelsConvertor
from seg import save_tasks2segmentation_dataset

# Задачи из распакованных бекапов CVAT:
tasks = cvat_backups2tasks('backups')

# Делим по задачам, чтобы кадры одного видео не попали в train и test:
train_tasks, val_tasks, test_tasks = tasks[:8], tasks[8:9], tasks[9:]

labels_convertor = LabelsConvertor('labels.xlsx', 'superlabels.xlsx', values2raise=[])

subsets = [
    ('train', train_tasks),
    ('val', val_tasks),
    ('test', test_tasks),
]
for subset, subset_tasks in subsets:
    save_tasks2segmentation_dataset(
        subset_tasks,
        f'dataset/segmentation/{subset}',
        labels_convertor,
        make_preview=True,
        desc=f'Сохранение {subset}',
    )
```

`tasks` — список задач из распакованных бекапов, а не серверные объекты
[`CVATSRV`](cvat_srv/README.md). Как получить бекапы и разобрать их, описано в
[cvat: бекапы](cvat/backups.md). Разбиение на подвыборки делайте на уровне
задач или сцен: иначе кадры одного видео попадут в обучение и проверку.

`labels_convertor` должен иметь метод `apply2df(df)` и заменить строковые
`label` на числовые номера суперклассов. Готовая реализация —
[`LabelsConvertor`](labels.md) с `main_dict='label2superind'` и
`values2raise=[]`: иначе `apply2df` бросит `ForbiddenLabelError` на кадре с
`-2`, не дав `seg` его пропустить. Функция рисует маску по числу
`superind + 1`. Значения `-1` (неиспользуемый класс) не попадают в маску, а
кадры с `-2` (запрещённый класс) не попадают в `inp/out`; при
`make_preview=True` для них всё равно сохраняется `prv/`.

В каждой папке появятся `inp/` с изображениями, `out/` с масками классов и,
если `make_preview=True`, `prv/` с цветными превью. Имена файлов — сквозные
номера семплов.

В маску записывается `superind + 1`: `0` — фон, объектные классы начинаются с
`1`. Поэтому `num_classes` должно быть на единицу больше максимального значения
по всему `out/`, а не равно числу объектных классов и не максимуму одной маски:

```python
from pathlib import Path

import cv2

out_dir = Path('dataset/segmentation/train/out')
max_label = max(
    int(cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE).max())
    for mask_file in out_dir.glob('*.png')
)
print(max_label)  # num_classes = max_label + 1
```

Дальше датасет читает [`SegDataLoader`](keras_utils/data.md).

### Построить превью готового датасета

```python
from seg import make_seg_dataset_colored_preview

make_seg_dataset_colored_preview(
    'dataset/segmentation',
    num_classes=5,
    make_video=True,
)
```

Функция обходит подпапки `train/`, `val/` и `test/` и склеивает новое превью
слева с существующим файлом в `prv/`: старый файл не заменяется, а при
повторном запуске ширина превью растёт. `num_classes` — число значений маски,
включая фон: для маски со значениями `0..4` это `5`. Подвыборка без `inp/`,
`out/` или `prv/` пропускается. Если папки есть, но файла превью для кадра нет,
функция даёт `ValueError`.

### Убрать однородные кадры

```python
from seg import drop_homogeneous_labeled_frames

drop_homogeneous_labeled_frames('dataset/segmentation')
```

Функция удаляет семплы, в которых маска состоит из одного класса. Это не
только пустой кадр: полностью занятый одним объектом кадр тоже удаляется. Она
также удаляет соответствующие файлы из `inp/`, `out/` и `prv/`. При наличии
однородного кадра файл превью обязан существовать: если файла или папки `prv/`
нет, функция падает на `AssertionError`.

## ⚠️ Ограничения

- Фильтры `seg` рассчитаны на объекты [`Mask`](cv_utils.md); обычные
  numpy-массивы нужно обернуть заранее.
- `DropByArea` с двумя `None` бросает `ValueError`: нужен хотя бы один порог.
- `fit_segments_in_df` с `fuse_by_groups=True` несовместим со скрытыми
  объектами (`outside=True`) и бросает `ValueError`.
- `make_seg_dataset_colored_preview` ищет подпапки `train`, `val`, `test`.
  Отсутствующие подпапки и подкаталоги `inp/`, `out/`, `prv/` пропускаются.
- `drop_homogeneous_labeled_frames` удаляет файлы без подтверждения.
- `Decompose` экспоненциально растёт по числу масок; ограничивайте `steps`.
