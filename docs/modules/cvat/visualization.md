# 🎨 cvat: визуализация

[← Индекс cvat](README.md)

Отрисовка разметки на кадре и сборка превью-видео для подзадачи или списка
задач.

## 🚀 Примеры

```python
# Нарисовать разметку кадра с полупрозрачной заливкой
import numpy as np
from cvat import add_row2df, ergonomic_draw_df_frame, new_df
from utils import get_n_colors

df = add_row2df(
    new_df(), label='car', frame=0, true_frame=0,
    type='rectangle', points=[100, 100, 300, 300],
)
labels = sorted(df['label'].unique())
label2color = dict(zip(labels, get_n_colors(len(labels))))
image = np.zeros((480, 640, 3), dtype=np.uint8)
preview = ergonomic_draw_df_frame(
    df[df['frame'] == 0],
    image,
    label2color=label2color,
    alpha=0.5,
)
print(preview.shape)  # (480, 640, 3)
```

```python
# Нарисовать все сегменты на пустом холсте
from cvat import add_row2df, df2img, new_df

df = add_row2df(
    new_df(), label='car', frame=0, true_frame=0,
    type='rectangle', points=[100, 100, 300, 300],
)
canvas = df2img(df, {'car': (255, 0, 0)}, imsize=(480, 640))
print(canvas.shape)  # (480, 640, 3)
```

Для превью нужен исходный видеофайл. Пример ниже ожидает `video.mp4`:

```python
# Собрать превью-видео подзадачи
from cvat import add_row2df, new_df, subtask2preview

df = add_row2df(
    new_df(), label='car', frame=0, true_frame=0,
    type='rectangle', points=[100, 100, 300, 300],
)
subtask = (df, 'video.mp4', {0: 0})
subtask2preview(
    subtask,
    out_file='results/preview.mp4',
    label2color={'car': (255, 0, 0)},
    fps=3,
)
```

## 🎨 Рисование

### Нарисовать кадр

```python
import numpy as np
from cvat import add_row2df, draw_df_frame, new_df

df = add_row2df(
    new_df(), label='car', frame=0, true_frame=0,
    type='rectangle', points=[100, 100, 300, 300],
)
image = np.zeros((480, 640, 3), dtype=np.uint8)
drawn = draw_df_frame(
    df[df['frame'] == 0],
    image,
    label2color={'car': (255, 0, 0)},
    thickness=2,
)
print(drawn.shape)  # (480, 640, 3)
```

`draw_df_frame` обводит контуры с заданной толщиной и пропускает строки с
`outside=True`. `ergonomic_draw_df_frame` дополнительно заливает сегменты
полупрозрачным цветом, обводит их и подписывает метки.

### Нарисовать все сегменты на пустом холсте

`df2img` создаёт чёрный холст заданного размера и рисует на нём все строки
датафрейма. Если передать `img`, разметка ляжет поверх него. Для каждой метки
в `label2color` должен быть цвет, иначе будет `KeyError`.

## 👁️ Превью

### Превью подзадачи

`subtask2preview` интерполирует разметку, читает исходное видео и пишет ролик,
накладывая цветные сегменты и номер кадра. Для `.mp4` автоматически
выполняется пересжатие. Для длинных записей чтение видео занимает время.

### Превью списка задач

```python
from cvat import add_row2df, new_df, tasks2preview

df = add_row2df(
    new_df(), label='car', frame=0, true_frame=0,
    type='rectangle', points=[100, 100, 300, 300],
)
tasks = [[(df, 'video.mp4', {0: 0})]]
tasks2preview(
    tasks,
    out_file='results/all_preview.mp4',
    label2color={'car': (255, 0, 0)},
    fps=3,
    desc='Общее превью',
)
```

`tasks2preview` группирует подзадачи по `file`, пишет одно превью на группу и
берёт первую подзадачу группы. Для нескольких сцен одного видео вызывайте
`subtask2preview` отдельно. Для примера нужны `video.mp4` и установленный
`ffmpeg`.

## ⚙️ Постобработка

```python
from cvat import add_row2df, new_df, subtask2preview
from video_utils import Resize

df = add_row2df(
    new_df(), label='car', frame=0, true_frame=0,
    type='rectangle', points=[100, 100, 300, 300],
)
subtask = (df, 'video.mp4', {0: 0})
subtask2preview(
    subtask,
    out_file='results/preview.mp4',
    postprocessor=Resize(720),
)
```

`postprocessor` — функция или конвейер, применяемый к каждому кадру перед
записью. Если у объекта есть `reset`, он вызывается после обработки.

## ⚠️ Ограничения

- `df2img` требует цвет для каждой метки; отсутствующий ключ даст `KeyError`.
- `subtask2preview` читает всё видео и хранит его генератор; для длинных
  записей это занимает время.
- `tasks2preview` не проверяет код возврата `ffmpeg`: при ошибке склейки
  временные файлы всё равно удаляются.
- `tasks2preview` строит имена выходных файлов по числу задач верхнего уровня,
  а обрабатывает группы подзадач. Если после `flat_tasks` групп больше, чем
  задач, функция падает с `IndexError`; если меньше — в списке `ffmpeg`
  останутся отсутствующие файлы.
- `ergonomic_draw_df_frame` работает с RGB; не передавайте BGR без
  преобразования.
