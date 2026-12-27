# 🎞️ video_utils.py — видео, фильтры и оптический поток

Чтение и запись видео, конвейеры покадровой обработки, готовые фильтры,
перепаковка битых файлов и геометрические искажения по оптическому потоку.

Примеры используют локальные файлы и папки `data/`: `video.mp4`,
`broken.mp4`, `part_1.mp4`, `part_2.mp4`, `frame.jpg`, `raw/`, `videos/`.
Подставьте свои пути. Результаты примеры пишут в `results/`. Для
`clean_remux` и `recomp2mp4` создайте эту папку заранее.

**Зависимости:** `opencv-python`, `numpy`, `scipy`, `scikit-image`, `av`,
`tqdm`, [`utils.py`](utils/README.md).

## 🚀 Примеры

```python
from video_utils import ViRead, ViSave

# Прочитать видео и записать его без изменений
with ViRead('data/video.mp4') as reader, ViSave('out.avi') as writer:
    for frame in reader:
        writer(frame)
```

```python
from video_utils import Pipeline, PutTime, Resize

# Уменьшить кадр и подписать его временем
pipeline = Pipeline([Resize((720, 1280)), PutTime(fps=30)])
pipeline.convert('data/video.mp4', 'results/timed.mp4')
```

## 📖 Чтение

### Прочитать видео

```python
from video_utils import ViRead

with ViRead('data/video.mp4', colorspace='rgb') as frames:
    for frame in frames:
        print(frame.shape)  # (height, width, 3), RGB
```

`ViRead` умеет начинать с заданного кадра (`start_frame=100`) или со
случайного кадра из диапазона (`start_frame=(100, 200)`). Отрицательные
значения считаются от конца. `on_end` задаёт поведение на конце потока:
`'close'` (по умолчанию), `'reset'` или `'repeat_last_frame'`.

### Прочитать видео или набор изображений

```python
from video_utils import VideoGenerator

frames = VideoGenerator(['data/part_1.mp4', 'data/part_2.mp4'])
for frame in frames:
    print(frame.shape)  # RGB
```

`VideoGenerator` собирает одну последовательность из видео, изображений и
списков изображений. `len(frames)` возвращает общее число кадров, `frames[i]` —
кадр по номеру. `frame_ranges` ограничивает диапазон для видео и списков
изображений; для одиночного изображения параметр не применяется.

## 💾 Запись

### Записать видео

```python
import numpy as np
from video_utils import ViSave

with ViSave('results/blank.mp4', fps=25) as writer:
    for _ in range(10):
        writer(np.zeros((480, 640, 3), dtype=np.uint8))
```

`ViSave` принимает RGB по умолчанию и сам переводит кадры в BGR. Папка
назначения создаётся автоматически. Если `fps` не указан, используется 30.

### Перепаковать битое видео

```python
from video_utils import clean_remux

kept, dropped = clean_remux('data/broken.mp4', 'results/fixed.mp4')
print(kept, dropped)
```

Функция копирует пакеты без пересжатия и выбрасывает те, которые декодер не
может превратить в кадр. Она возвращает числа сохранённых и выброшенных
пакетов и не переносит аудио. При несовпадении счётчиков функция бросает
`RuntimeError` до перепаковки; если ошибка возникает после начала записи или
при `full_check`, неполный результат удаляется. `full_check=True` (по
умолчанию) заново проверяет готовый файл; `rm_source=True` удаляет исходник
только после успешной записи.

### Пересжать в mp4

```python
from video_utils import recomp2mp4

recomp2mp4('data/video.mp4', 'results/final.mp4', rm_source=False)
```

`recomp2mp4` пересжимает видео в H.264. По умолчанию `rm_source=True`, то есть
исходный файл удаляется после успешного пересжатия. При ошибке целевой файл
удаляется, а функция бросает `OSError`; если `ffmpeg` завершился успешно, но
файл не создан, — `NotImplementedError`.

### Пересжать папку видео

```python
from video_utils import convert_videos

convert_videos('data/raw', 'data/mp4')
```

`convert_videos` рекурсивно находит видео, сохраняет относительные пути и
меняет расширение на `.mp4`. Уже готовые файлы пропускаются. Исходные видео
удаляются, потому что функция вызывает `recomp2mp4` с настройками по
умолчанию.

## 🧱 Фильтры

### Собрать конвейер фильтров

```python
from video_utils import AddCaption, Pipeline, Resize

pipeline = Pipeline([
    Resize(512),
    AddCaption('Project 1 / Task 1'),
])

pipeline.convert('data/video.mp4', 'results/preview.mp4', step=2)
```

`step=2` обрабатывает каждый второй кадр. Строки в списке — синонимы готовых
фильтров, целые числа — пороги бинаризации; дробные числа не принимаются.
Вложенные списки разворачиваются. `Pipeline.convert` пишет временный
`*_tmp.avi` и по умолчанию пересжимает его в mp4.

### Применить фильтр к папке

```python
from video_utils import Resize, apply2video

apply2video(Resize(512), 'data/videos', 'results/videos', step=1)
```

Если `inp_file` — папка, она обходится рекурсивно: обрабатываются и файлы, и
вложенные папки. `skip_existed=True`
пропускает уже готовые файлы, `rescale=True` масштабирует кадры до целевого
размера. Фильтр получает кадры в RGB.

### Применить фильтр к изображению

```python
from video_utils import Resize, apply2image

apply2image(Resize(512), 'data/frame.jpg', 'results/frame.png')
```

`apply2image` читает изображение, приводит его к RGB, применяет фильтр и
сохраняет результат в BGR. Для папки изображений действуют те же правила
обхода, что и у `apply2video`.

### Готовые фильтры

```python
import numpy as np
from video_utils import AddCaption, Mix, Pipeline

pipeline = Pipeline([
    AddCaption('Project 1 / Task 1'),
    Mix(AddCaption('DEBUG'), 0.4),  # накладывает полупрозрачную версию
])

frame = np.zeros((480, 640, 3), dtype=np.uint8)
print(pipeline(frame).shape)  # (480, 640, 3)
```

`AsType` меняет тип массива, `Resize` и `ResizeAndRestore` масштабируют кадр,
`PutTime` пишет время или номер кадра, `Res` и `Concat` собирают коллажи,
`Mix` накладывает результат вложенного фильтра, `StoreLastFrames` возвращает
список последних кадров, `KerasModel` оборачивает модель, а
`DrawSemanticSegments` раскрашивает сегментацию. `CompareTwoFilters` и
`CompareFiltersWithTarget` собирают отладочные коллажи для сравнения
фильтров.

Преобразовать тип и масштаб:

```python
import numpy as np
from video_utils import AsType, ResizeAndRestore

frame = np.zeros((240, 320, 3), dtype=np.uint8)
as_float = AsType('float32')(frame)
restored = ResizeAndRestore(128, lambda x: x)(frame)
```

Собрать коллаж:

```python
import numpy as np
from video_utils import Concat, Res, Resize

frame = np.zeros((240, 320, 3), dtype=np.uint8)
side_by_side = Res(Resize((240, 160)))(frame)
collage = Concat([Resize((240, 160)), Resize((240, 80))])(frame)
```

Сохранить последние кадры и применить модель:

```python
import numpy as np
from video_utils import KerasModel, StoreLastFrames

frame = np.zeros((240, 320, 3), dtype=np.uint8)

class IdentityModel:
    stateful = False
    def predict(self, x, verbose=0):
        return x

last_frames = StoreLastFrames(3)(frame)
prediction = KerasModel(IdentityModel())(frame)
```

Сравнить фильтры и раскрасить сегментацию:

```python
import numpy as np
from video_utils import (
    CompareFiltersWithTarget, CompareTwoFilters, DrawSemanticSegments,
)

frame = np.zeros((240, 320, 3), dtype=np.uint8)
segments = DrawSemanticSegments(num_classes=3)(
    np.zeros((240, 320), dtype=np.uint8)
)
comparison = CompareTwoFilters(lambda x: 255 - x, lambda x: x)(frame)
with_target = CompareFiltersWithTarget([lambda x: 255 - x])(
    np.vstack([frame, frame])
)
```

Для повторяемых аугментаций используйте `StreamRandomCrop` и
`StreamRandomFlip`: они меняют параметры только при сбросе или смене размера
кадра.

```python
import numpy as np
from video_utils import StreamRandomCrop, StreamRandomFlip

frame = np.zeros((480, 640, 3), dtype=np.uint8)
crop = StreamRandomCrop((240, 320))
flip = StreamRandomFlip(ud=False, lr=True)
patch = crop(frame)
mirrored = flip(patch)
```

## 🌊 Оптический поток

```python
import numpy as np
from video_utils import OptFlow

first = np.zeros((240, 320, 3), dtype=np.uint8)
second = np.zeros_like(first)

flow = OptFlow()(first, second)
restored = OptFlow.apply_flow2img(flow, first)
```

`OptFlow` оборачивает `cv2.calcOpticalFlowFarneback`. Последовательность можно
обработать целиком:

```python
import numpy as np
from video_utils import OptFlow

frames = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(3)]
flows = OptFlow().seq_flows(frames, cum_sum=False, num_procs=1)
restored = OptFlow().apply_flows2img(flows, frames[0])
```

`seq_flows` по умолчанию накапливает потоки относительно первого кадра и
возвращает `len(frames)` потоков, включая нулевой для первого кадра. Такой
список не подходит для `apply_flows2img`: она применяет каждый поток к
предыдущему кадру. Передайте `cum_sum=False` — тогда останется
`len(frames)-1` потоков между соседними кадрами, и восстановление
приблизительно совпадёт с исходной последовательностью: Farneback даёт
приближённый поток, ошибки появляются у границ и в областях ненадёжного потока.
Накопленный поток можно применить к первому кадру отдельно через
`apply_flow2img`.

## 🎲 Повторяемое искажение

```python
import numpy as np
from video_utils import ImDistort

first = np.zeros((120, 160, 3), dtype=np.uint8)
second = np.zeros_like(first)
second[:, 10:] = 255

distort = ImDistort.from_example(first, second)
warped = distort(first)
mask = np.zeros((120, 160), dtype=np.uint8)
warped_mask = distort(mask, mask_mode=True)
```

`ImDistort` хранит координатную сетку, поэтому одно и то же искажение можно
применять к изображениям и маскам. `from_opt_flow` строит искажение по уже
вычисленному потоку, а `+` объединяет два искажения.

## ⚠️ Ограничения

- `ViRead` читает кадры BGR из OpenCV и конвертирует в выбранную схему;
  `colorspace='bgr'` оставляет как есть. `total_frames` берётся из заголовка,
  `count_frames()` делает отдельный проход и может быть медленным.
- `Pipeline.convert` создаёт временный `*_tmp.avi`; если такой файл уже есть,
  будет `FileExistsError`. Видео пишется с частотой 30 fps, аудио не
  переносится.
- `apply2video` по умолчанию берёт абсолютные пути автора, если не передан
  `inp_file`; всегда указывайте источник явно.
- `clean_remux` не переносит аудио и не создаёт папку назначения. При
  несовпадении счётчиков функция бросает `RuntimeError` до перепаковки.
  Неполный результат она удаляет при ошибке записи или проверки. Если
  валидных пакетов нет, целевой файл удаляется (если существовал), а функция
  возвращает `(0, число битых)`.
- `recomp2mp4` не создаёт папку для целевого файла: она должна существовать
  заранее.
- `recomp2mp4` и `convert_videos` по умолчанию удаляют исходные файлы.
- `ImDistort` использует интерполяцию высокого порядка. `mask_mode=True`
  округляет координаты; для `bool` и целочисленных масок этого достаточно,
  для `float`-масок передавайте ещё `order=0`, иначе появятся промежуточные
  значения.
- `OptFlow.seq_flows` использует [`mpmap`](utils/parallel.md); в ноутбуке
  передавайте `num_procs=1`, иначе нужен `if __name__ == '__main__':`.
