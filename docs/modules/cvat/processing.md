# ⚙️ cvat: постобработка разметки

[← Индекс cvat](README.md)

Интерполяция, разбиение по сценам, склейка многоконтурных объектов, обрезка
и вспомогательные операции над задачами.

## 🚀 Примеры

```python
# Интерполировать контуры между ключевыми кадрами
from cvat import add_row2df, interpolate_df, new_df

df = new_df()
for frame, true_frame in ((0, 0), (2, 20)):
    df = add_row2df(
        df, label='car', frame=frame, true_frame=true_frame, track_id=0,
        type='rectangle', points=[100, 100, 200, 200],
    )
dense = interpolate_df(df, {0: 0, 1: 10, 2: 20})
print(dense.sort_values('frame')['frame'].tolist())  # [0, 1, 2]
```

```python
# Обрезать разметку по области и отбросить мелкие пересечения
from cvat import add_row2df, crop_df_labels, new_df

df = add_row2df(
    new_df(), label='car', frame=0, true_frame=0,
    type='rectangle', points=[200, 200, 400, 400],
)
cropped = crop_df_labels(df, bbox=[100, 100, 300, 300], area_part_th=0.2)
print(cropped.loc[0, 'points'].tolist())  # [100, 100, 200, 200]
```

```python
# Разрезать большое изображение и разметку на тайлы
import numpy as np
from cvat import add_row2df, new_df, split_image_and_labels2tiles

image = np.zeros((120, 160, 3), dtype=np.uint8)
df = add_row2df(
    new_df(), label='car', frame=0, true_frame=0,
    type='rectangle', points=[0, 0, 160, 120],
)
tiles = split_image_and_labels2tiles(
    df, image, max_im_size=(100, 100), area_part_th=0.5,
)
print(len(tiles))  # 4
```

## 🔄 Интерполяция и сцены

### Интерполировать контуры

CVAT хранит только ключевые кадры. `interpolate_df` добавляет контуры для
промежуточных кадров, чтобы датафрейм был плотным. `interpolated_only=True`
возвращает только добавленные строки. `interpolate_tasks_df` применяет
функцию ко всем подзадачам списка задач.

Интерполяция требует, чтобы все номера кадров из `df` были ключами
`true_frames`: по нему функция переводит кадры в индексы и при отсутствии
ключа бросает `KeyError`. Промежуточные кадры между ключевыми могут не
встречаться в `df`, но должны быть в `true_frames`, чтобы получить строки.

### Разбить по сценам

```python
from cvat import (
    cvat_backups2raw_tasks,
    interpolate_tasks_df,
    split_true_frames_in_tasks,
)

tasks = cvat_backups2raw_tasks('backups')
tasks = interpolate_tasks_df(tasks)
scenes = split_true_frames_in_tasks(tasks, desc='Разбиение по сценам')
```

Метки `scene-start` и `scene-finish` задают границы.
`split_true_frames_in_tasks` разбивает после интерполяции; иначе границы могут
попасть между ключевыми кадрами. Для
примера нужна папка с распакованным бекапом CVAT: функция читает `task.json`
рядом с файлом задачи.

### Склеить многоконтурные объекты

```python
from cvat import add_row2df, new_df, task_fuse_multipoly

df = add_row2df(
    new_df(), label='car', frame=0, true_frame=0, type='polygon',
    points=[100, 100, 300, 100, 300, 300, 100, 300, 100, 100],
)
task = [(df, 'video.mp4', {0: 0})]
fused = task_fuse_multipoly(task, smart=True)
print(len(fused[0][0].loc[0, 'points']))
```

`task_fuse_multipoly` обрабатывает одну задачу; `tasks_fuse_multipoly`
применяет её к списку задач через `mpmap`.

CVAT хранит объект с дырками как один контур с повторяющимися точками.
`smart=True` расщепляет контур на части и соединяет их перемычками между
ближайшими точками; `smart=False` удаляет только соседние повторяющиеся точки.

## 🧹 Фильтрация и исправление

### Удалить дубли

```python
from cvat import add_row2df, new_df

df = new_df()
df = add_row2df(df, label='car', frame=0, true_frame=0)
df = add_row2df(df, label='car', frame=0, true_frame=0)
clean = df[~df.astype(str).duplicated()]
print(len(clean))  # 1
```

`drop_label_duplicates_in_task` и `drop_label_duplicates_in_tasks` в текущей
версии не работают на обычном датафрейме: столбец `attribs` хранит словарь,
а `DataFrame.drop_duplicates` не умеет хешировать словари и падает с
`TypeError: unhashable type: 'dict'`. Пока используйте ручную очистку, как в
примере, или удаляйте дубли до заполнения `attribs`. В ветке с найденными
дублями функция к тому же возвращает исходный `df` вместо очищенного `df_`.

### Удалить неразмеченные кадры

```python
from cvat import add_row2df, drop_unlabeled_frames, new_df

df = add_row2df(new_df(), label='car', frame=0, true_frame=10)
tasks = [[(df, 'video.mp4', {0: 10, 1: 20})]]
filtered = drop_unlabeled_frames(tasks)
print(sorted(filtered[0][0][2]))  # [0]
```

Используйте `drop_unlabeled_frames`, если в кадре не может не быть объектов,
а разметчик пропустил несколько кадров.

### Исправить противоречия

```python
from cvat import add_row2df, autofix_df, new_df

df = new_df()
for frame, label in ((0, 'car'), (1, 'truck'), (2, 'car')):
    df = add_row2df(
        df, label=label, frame=frame, true_frame=frame, track_id=0,
        type='rectangle', points=[100, 100, 200, 200],
    )
fixed = autofix_df(df)
print(fixed['label'].tolist())  # ['car', 'car', 'car']
```

`autofix_df` убирает смену класса внутри одного трека: оставляет самый
популярный класс. Функция не проверяет геометрию и не исправляет выход за
границы кадра.

### Скрыть пропущенные объекты

```python
from cvat import add_row2df, hide_skipped_objects_in_df, new_df

df = new_df()
for frame in (0, 2):
    df = add_row2df(
        df, label='car', frame=frame, true_frame=frame * 10, track_id=0,
        type='rectangle', points=[100, 100, 200, 200],
    )
closed = hide_skipped_objects_in_df(df, {0: 0, 1: 10, 2: 20})
print(closed[['frame', 'outside']].to_dict('records'))
```

Функция добавляет строку с `outside=True` на кадр `frame + 1` для каждого
видимого объекта трека, если в следующем кадре трек отсутствует. Для
последнего кадра последовательности замыкание не добавляется. Входной
датафрейм не должен содержать строк треков с `outside=True`: для них функция
проверяет это утверждением. Строки с `track_id=None` (формы и теги) не
проверяются и не обрабатываются. Кадр `frame + 1` должен быть ключом
`true_frames`.

Для авторазметки есть обёртки `autofix_subtask(subtask)` и
`hide_skipped_objects_in_subtask(subtask)`: они применяют `autofix_df` и
`hide_skipped_objects_in_df` к подзадаче и возвращают новый кортеж
`(df, file, true_frames)`. Их можно передавать в `postprocess_filters`.

### Применить фильтры к маскам

```python
from cvat import add_row2df, apply_mask_processing2df, new_df
from seg import DropByArea, Morphology

df = add_row2df(
    new_df(), label='car', frame=0, true_frame=0,
    type='polygon', points=[100, 100, 200, 100, 200, 200],
)
processed = apply_mask_processing2df(
    df,
    imsize=(1080, 1920),
    processing=[Morphology('close', 5), DropByArea(max_area=100000)],
    mpmap_kwargs={'desc': 'Фильтрация масок'},
)
```

Фильтры должны сохранять число масок. Порядок не проверяется: если фильтр
переставит маски, контуры попадут в чужие строки. Для запуска нужен модуль
`seg` и его зависимости, включая `numba`.

## ✂️ Обрезка и тайлы

### Обрезать разметку

`crop_df_labels` приводит к обрамляющим прямоугольникам `rectangle`,
`polygon`, `polyline` и `ellipse`, обрезает их по `bbox` и оставляет строки,
у которых сохранилась достаточная доля площади. Результат всегда имеет тип
`rectangle`.

### Разрезать на тайлы

`split_image_and_labels2tiles` режет изображение и разметку на
перекрывающиеся части. Если изображение меньше `max_im_size`, возвращается
один тайл, а метки обрезаются по границам изображения. Объекты на стыках
тайлов не дедуплицируются.

## 🎯 Трекинг

`subtask_shapes2tracks` и `bidirectional_subtask_shapes2tracks` задуманы для
связывания покадровых детекций в треки по IoU. В текущей версии они не
работают. `subtask_shapes2tracks` падает с `TypeError` в начале работы:
`get_column_ind('track_id')` вызывается без датафрейма.
`bidirectional_subtask_shapes2tracks` сначала проверяет число ключевых кадров:
при 0 или нескольких кадрах она падает с `AssertionError` на
`assert len(key_frames) == 1`, а при одном кадре вызывает
`subtask_shapes2tracks` и получает тот же `TypeError`.

Для трекинга используйте внешний трекер, например
[`boxmot_utils`](../boxmot_utils.md), и собирайте результат в датафрейм через
[`add_row2df`](dataframes.md).

## ⚠️ Ограничения

- `interpolate_df` требует, чтобы все номера кадров из `df` были ключами
  `true_frames`. Иначе она бросает `KeyError`.
- `hide_skipped_objects_in_df` требует, чтобы кадр `frame + 1` был ключом
  `true_frames` для каждого замыкаемого объекта.
- Разбиение по сценам рассчитано на метки `scene-start`/`scene-finish`; другие
  имена игнорируются.
- `subtask_shapes2tracks` содержит ошибку вызова `get_column_ind` и падает с
  `TypeError`. `bidirectional_subtask_shapes2tracks` при 0 или нескольких
  ключевых кадрах падает с `AssertionError`, а при одном доходит до этой
  ошибки.
- `apply_mask_processing2df` проверяет только число масок, но не их порядок.
- `split_image_and_labels2tiles` не дедуплицирует объекты на пересечениях
  тайлов.
- `crop_df_labels` теряет исходный тип фигуры: все результаты становятся
  прямоугольниками. `points` и `tag` не поддерживаются: для них функция
  бросает `ValueError`.
