# 📦 yolo.py — экспорт задач в YOLO-датасет

Разбиение задач на train/val/test, статистика классов и сохранение выборок в
формате YOLO для детекции и сегментации.

**Зависимости:** `pandas`, `numpy`, `opencv-python`,
[`cvat.py`](cvat/README.md), [`ml_utils.py`](ml_utils.md),
[`utils.py`](utils/README.md). [`labels.py`](labels.md) нужен только для
примеров: `yolo.py` получает готовый конвертор.

Примеры используют локальные папки и файлы как заглушки: `backups/` с
распакованными бекапами CVAT, таблицы `labels.xlsx` и `superlabels.xlsx`,
пути `dataset/yolo/...`. Подставьте свои пути.

## 🚀 Примеры

```python
# Собрать статистику и разбить задачи
from cvat import cvat_backups2tasks
from labels import LabelsConvertor
from yolo import sources2statistic_and_train_val_test_tasks

tasks = cvat_backups2tasks('backups')
converter = LabelsConvertor('labels.xlsx', 'superlabels.xlsx')

train_tasks, val_tasks, test_tasks = (
    sources2statistic_and_train_val_test_tasks(
        {'cvat': tasks},
        'dataset/yolo',
        converter,
        val_size=0.2,
        test_size=0.1,
    )
)
```

```python
# Нарисовать метки на кадре
import numpy as np
import pandas as pd

from yolo import YOLOLabels

frame_df = pd.DataFrame({
    'label': [0],
    'type': ['rectangle'],
    'points': [[10, 20, 110, 220]],
    'rotation': [0],
    'outside': [False],
})
labels = YOLOLabels(frame_df, mode='box', imsize=(1080, 1920))
image = np.zeros((1080, 1920, 3), np.uint8)
preview = labels.draw_labels(image)
```

## 📊 Статистика

### Собрать статистику и разбить задачи

`source_name2tasks` — словарь «имя источника → список задач». Для источника
`cvat` деление идёт по имени папки бекапа: проверяются символы с 9-го по
12-й (`backup_dir_name[8:12]`), а не вхождение `test` в любое место имени.
Задачи с таким совпадением попадают в проверочную выборку, остальные — в
обучающую. Тестовая выборка для `cvat` остаётся пустой, а `val_size` и
`test_size` для него не используются.

Статистика сохраняется в `dataset/yolo/statistics` в трёх видах: `.cst` с
табуляцией, `.xlsx` и `.png`.

### Посчитать статистику отдельно

```python
from cvat import cvat_backups2tasks
from labels import LabelsConvertor
from yolo import class_statistic2superclass_statistic, tasks2statistic

tasks = cvat_backups2tasks('backups')
converter = LabelsConvertor('labels.xlsx', 'superlabels.xlsx')

stat = tasks2statistic(tasks, 'cvat', converter)
super_stat = class_statistic2superclass_statistic(stat, converter)
print(super_stat.head())
```

`df2statistic` делает то же для одного датафрейма.
`class_statistic2superclass_statistic` схлопывает статистику классов в
суперклассы.

## 💾 Сохранение датасета

### Сохранить YOLO-датасет

```python
from cvat import cvat_backups2tasks
from labels import LabelsConvertor
from yolo import tasks2yolo

tasks = cvat_backups2tasks('backups')
converter = LabelsConvertor('labels.xlsx', 'superlabels.xlsx')

tasks2yolo(
    mode='seg',
    tasks=tasks,
    labels_convertor=converter,
    images_dir='dataset/yolo/images/train',
    lablels_dir='dataset/yolo/labels/train',
    preview_dir='dataset/yolo/preview/train',
    scale=1,
    max_imsize=(1080, 1920),
    desc='Сохранение train',
)
```

`mode='box'` сохраняет прямоугольники, `mode='seg'` — полигоны. Параметр
называется `lablels_dir` (с опечаткой в API). Для больших кадров изображение
разрезается на части по `max_imsize`, но только в режиме `mode='seg'`; в
`box` кадр сохраняется целиком.

Параметр `scale` может быть числом, списком, кортежем или множеством. Список
и кортеж перебирают все масштабы, множество выбирает один случайный масштаб
для каждого кадра. Элемент списка может быть парой чисел — тогда масштаб
берётся случайно из этого интервала.

### Сгенерировать `data.yaml`

```python
from labels import LabelsConvertor
from yolo import gen_yaml

converter = LabelsConvertor('labels.xlsx', 'superlabels.xlsx')
superclasses = {
    index: name for name, index in converter.superlabels2superinds.items()
}

gen_yaml(
    'dataset/yolo/data.yaml',
    'dataset/yolo',
    'dataset/yolo/images/train',
    'dataset/yolo/images/val',
    'dataset/yolo/images/test',
    superclasses,
)
```

Файл содержит абсолютный путь к датасету, относительные пути к выборкам и
словарь `index → имя класса`. Отрицательные индексы в `names` не попадают.

## 🎨 Визуализация

### Нарисовать метки

`YOLOLabels` собирает разметку одного кадра из CVAT-датафрейма в
YOLO-координаты и умеет наносить рамки или полигоны на изображение.
`frame_df` — строки датафрейма для этого кадра, включая `outside`. Метод
`save(file)` записывает строки `label x1 y1 ...`; объекты с меткой `-1`
пропускаются, а при метке меньше `-1` файл удаляется и семпл не сохраняется.

`draw_labels` требует готовое изображение: при `image=None` функция читает
`image.shape` до создания массива и падает.

## ⚠️ Ограничения

- Датасет YOLO не содержит разбиения на сцены: каждый кадр — отдельный
  семпл, поэтому соседние кадры одного видео могут попасть в train и val.
- `tasks2yolo` использует `mpmap` и параллелит задачи; при большом числе
  процессов память заканчивается.
- Имена классов в `data.yaml` берутся из конвертора; метки, которых нет в
  таблице суперклассов, вызывают `KeyError` при экспорте. Индекс `-1` получают
  только известные метки неиспользуемых суперклассов; такие объекты не попадают
  в файл. Кадры с меткой `-2` пропускаются целиком: файл метки удаляется,
  изображение не сохраняется.
- Для `mode='seg'` контуры должны быть полигонами; прямоугольники
  преобразуются в четырёхточечные полигоны, их границы не искажаются.
- `max_imsize` разрезает кадры только в `mode='seg'`; в `mode='box'`
  параметр не действует.
- `gen_yaml` не создаёт папку для выходного файла: каталог для `data.yaml`
  должен существовать заранее. Папки выборок могут ещё не существовать: пути
  записываются строками. Если `file_name` — существующая папка, файл
  получает имя `data.yaml`.
- Для источника `cvat` проверяется фиксированная позиция `test` в имени
  папки бекапа. При другом шаблоне имени задача попадёт в train.
