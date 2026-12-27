# 🎯 ul_utils.py — Ultralytics YOLO

Обёртка над моделями Ultralytics: инференс, трекинг, постобработка и
конвертация результатов в CVAT-датафрейм.

**Зависимости:** `ultralytics`, [`cv_utils.py`](cv_utils.md),
[`cvat.py`](cvat/README.md), [`video_utils.py`](video_utils.md),
[`utils.py`](utils/README.md), `numpy`, `pandas`, `tqdm`.

Примеры читают локальные файлы `data/video.mp4` и `frame_01.jpg`: это
заглушки, подставьте свои пути. `preview.jpg` создаёт пример визуализации.
Файлы моделей `yolo11n.pt` и `yolo11n-seg.pt` должны быть доступны локально
или скачиваются Ultralytics.

## 🚀 Примеры

```python
# Собрать подзадачу по видео
from ul_utils import UltralyticsModel

model = UltralyticsModel('yolo11n.pt')
df, file, true_frames = model.video2subtask('data/video.mp4')
```

## 🏷️ Разметка моделью

### Разметить изображение

```python
import cv2

from ul_utils import UltralyticsModel

model = UltralyticsModel('yolo11n.pt', mode='preannotation')
image = cv2.imread('frame_01.jpg')
df = model.img2df(image)

print(df[['label', 'type', 'points']].head())
```

`img2df` возвращает датафрейм в схеме `cvat.new_df()`: `label`, `frame`,
`type`, `points`, `attributes` и остальные столбцы. Для детекции `type`
равен `rectangle`, для сегментации — `polygon`. Если объектов не найдено,
возвращается `None`. Номер кадра `frame_ind` увеличивается при каждом
вызове, даже если объектов нет.

### Показать превью

```python
import cv2

from ul_utils import UltralyticsModel

model = UltralyticsModel('yolo11n-seg.pt', mode='preview')
image = cv2.imread('frame_01.jpg')
preview = model.draw(image)
cv2.imwrite('preview.jpg', preview)
```

В режиме `preview` вызов модели возвращает изображение с нарисованными
объектами, а не датафрейм. `draw` использует `Ultralytics.plot()` и не
применяет фильтры постобработки.

## 🎯 Трекинг

### Трекинг по кадрам

```python
import cv2

from ul_utils import UltralyticsModel

model = UltralyticsModel('yolo11n.pt', tracker='bytetrack.yaml')
frame = cv2.imread('frame_01.jpg')
df = model.img2df(frame)
print(df[['label', 'track_id']])
```

Трекер задаётся строкой с именем конфига Ultralytics. При вызове `img2df`
обёртка использует `model.track(..., persist=True)`, поэтому `track_id`
сохраняется между кадрами. `reset()` сбрасывает номер кадра, фильтры и
состояние трекеров.

### Подзадача по видео

`video2subtask` проходит видео потоком и собирает одну CVAT-подзадачу:
датафрейм, путь к файлу и словарь соответствия кадров. Метод вызывает модель
напрямую, без `model.track`, и не использует переданный `tracker`; для
трекинга обрабатывайте кадры через `img2df`.

## ⚙️ Постобработка

```python
from boxmot_utils import Tracker
from ul_utils import UltralyticsModel

model = UltralyticsModel(
    'yolo11n.pt',
    mode='preannotation',
    postprocess_filters=[Tracker(tracker_type='ocsort')],
)
```

Фильтры применяются по очереди к списку объектов. Фильтр может принимать
`(objs)` или `(objs, img)`; число аргументов определяется автоматически.
[`Tracker`](boxmot_utils.md) добавляет `track_id`.

## ⚠️ Ограничения

- Модель ищется в `~/models`, если передано только имя файла и его нет рядом.
  Путь с папкой используется как есть.
- `video2subtask` держит все датафреймы кадров в памяти до конца обработки и
  не включает трекинг, даже если в конструкторе задан `tracker`.
- Трекинг доступен только для моделей Ultralytics с поддержкой трекера;
  путь к конфигу трекера задаётся строкой.
- `img2df` масштабирует маски обратно к исходному размеру кадра, но снимает
  паддинг только для стандартного режима Ultralytics.
- `draw` и режим `preview` не применяют `postprocess_filters`.
- `img2df` возвращает `None`, если объектов не найдено. Если объектов нет в
  видео, `video2subtask` возвращает `None` первым элементом.
