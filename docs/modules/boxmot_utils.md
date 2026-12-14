# 🎯 boxmot_utils.py — трекинг объектов

Обёртка над трекерами boxmot: принимает объекты [`BBox`](cv_utils.md) и
[`Mask`](cv_utils.md), возвращает их же с заполненным
`attribs['track_id']`.

Примеры читают локальные `frame_01.jpg` и `data/video.mp4`; подставьте свои
пути.

**Зависимости:** `boxmot`, [`cv_utils.py`](cv_utils.md), `numpy`,
`opencv-python`, `loguru`.

## 🚀 Примеры

```python
from boxmot_utils import Tracker
from cv_utils import BBox
from utils import ImReadBuffer

with ImReadBuffer() as frames:
    frame = frames('frame_01.jpg')

objects = [BBox.from_yolo([0.5, 0.4, 0.2, 0.3], imsize=frame.shape[:2],
                          attribs={'label': 'car', 'confidence': 0.87})]
tracker = Tracker(tracker_type='ocsort')
print(tracker.update(objects, frame)[0].attribs['track_id'])
```

```python
from boxmot_utils import Tracker
from cv_utils import BBox
from video_utils import VideoGenerator

tracker = Tracker(tracker_type='ocsort')
for frame in VideoGenerator('data/video.mp4'):
    objects = [
        BBox.from_yolo([0.5, 0.4, 0.2, 0.3], imsize=frame.shape[:2],
                       attribs={'label': 'car', 'confidence': 0.87}),
    ]
    for obj in tracker.update(objects, frame):
        print(obj.attribs['track_id'], obj.attribs['label'])
```

## 🎯 Трекинг

### Один кадр

[`ImReadBuffer`](utils/media.md) читает изображение и возвращает RGB — его
можно сразу передавать в `update`. Пример — в начале страницы.

### Видео

[`VideoGenerator`](video_utils.md) идёт по кадрам видео и тоже возвращает RGB.
Вызывайте `update` для каждого кадра подряд, начиная с первого. Пример — в
начале страницы.

### Объекты без трека

По умолчанию возвращаются только объекты, которым назначен трек. Чтобы
получить весь список:

```python
from boxmot_utils import Tracker
from cv_utils import BBox
from utils import ImReadBuffer

with ImReadBuffer() as frames:
    frame = frames('frame_01.jpg')

objects = [BBox.from_yolo([0.5, 0.4, 0.2, 0.3], imsize=frame.shape[:2],
                          attribs={'label': 'car', 'confidence': 0.87})]
tracker = Tracker(tracker_type='ocsort', store_untracked=True)
tracked = tracker.update(objects, frame)
for obj in tracked:
    print(obj.attribs['track_id'])  # int или None
```

### Трекеры с ReID

Трекерам вроде `botsort` нужны веса ReID-модели. По умолчанию ожидается
`~/models/osnet_x0_25_msmt17.pt`; путь и устройство можно переопределить:

```python
from pathlib import Path

from boxmot_utils import Tracker

tracker = Tracker(
    tracker_type='botsort',
    reid_weights=Path('~/models/osnet_x0_25_msmt17.pt').expanduser(),
    device='cuda',
    half=True,
)
```

`~` раскрывается только в пути по умолчанию; в переопределённом значении
передавайте полный путь или `Path(...).expanduser()`.

### Сбросить трекер

```python
from boxmot_utils import Tracker

tracker = Tracker(tracker_type='ocsort')
tracker.reset()
```

Создаётся новый экземпляр трекера: нумерация начинается заново, накопленные
треки и соответствие меток классам теряются.

## 📦 Требования

У каждого объекта должны быть атрибуты:

- `attribs['label']` — строка, имя класса;
- `attribs['confidence']` — уверенность детектора;
- геометрия — `xyxy` для `BBox` или маска для `Mask`.

`Tracker` сам переводит метки в числовые классы и запоминает соответствие.
Повторно трекать объект с уже заполненным `track_id` нельзя — будет
`AttributeError`. `update` меняет переданные объекты на месте.

## 🔇 Логи

### Подавить логи boxmot

```python
from boxmot_utils import Tracker, suppress_module_logs

tracker = Tracker(tracker_type='ocsort')
with suppress_module_logs():
    tracker.reset()
```

`suppress_module_logs(module_name='boxmot')` отключает `loguru`-логи указанного
модуля только на время контекста и включает их обратно даже при исключении.

## ⚠️ Ограничения

- Нумерация `track_id` начинается с нуля, хотя boxmot возвращает номера с
  единицы.
- Изображение конвертируется из RGB в BGR внутри `update`; не передавайте BGR.
- `store_untracked=True` возвращает и объекты без трека, поэтому фильтровать
  их придётся самостоятельно.
- `suppress_module_logs()` управляет только `loguru`, а не стандартным
  `logging`.
- Для ReID-трекеров нужны веса; путь по умолчанию вычисляется при импорте
  модуля.
