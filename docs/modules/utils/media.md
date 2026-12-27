# 🎬 utils: изображения и видео

[← Индекс utils](README.md)

Бытовые операции с кадрами: прочитать нужный кадр, вписать в размер, собрать
превью, наложить подпись или водяной знак.

Примеры читают локальные `video.mp4` и папку `frames`; подставьте свои пути.

## 🚀 Примеры

```python
from utils import ImReadBuffer, resize_with_pad

# Прочитать кадр и вписать его в квадрат с полями
with ImReadBuffer() as frames:
    frame = frames('video.mp4', frame=0)

preview = resize_with_pad(frame, (512, 512), padding_color=(0, 0, 0))
```

```python
from utils import get_video_info, img_dir2video

# Собрать превью из папки кадров и узнать число кадров
img_dir2video(
    'frames',
    video_file='preview.avi',
    fps=5,
    intra_frame_compression_only=True,
)
print(get_video_info('preview.avi')['length'])
```

## 📖 Чтение

### Прочитать кадр из видео или папки

`ImReadBuffer` держит файл открытым и умеет читать как видео, так и набор
изображений:

```python
from utils import ImReadBuffer

with ImReadBuffer() as frames:
    first = frames('video.mp4', frame=0)
    tenth = frames('video.mp4', frame=10)
    frame = frames('frames', frame=4)  # папка с изображениями
    frames('video.mp4', frame=10, save2file='frame_10.png')
```

Кадры с тремя каналами возвращаются в RGB: `cv2.imread` по умолчанию читает
и одноканальные файлы трёхканальными, а кадры с другим числом каналов
(например, RGBA) не меняются. Для папки `frame` — индекс в отсортированном по
именам списке изображений. Для списка или кортежа путей порядок берётся как
передан. `save2file` сохраняет прочитанный кадр. Для изображений при
совпадении расширений файл копируется без пересжатия.

## ↔️ Изображение

### Вписать изображение в размер

`resize_with_pad` сохраняет пропорции и добавляет поля. Размер задаётся как
`(высота, ширина)`:

```python
import numpy as np
from utils import resize_with_pad

image = np.zeros((480, 640, 3), dtype=np.uint8)
square = resize_with_pad(image, (512, 512), padding_color=(0, 0, 0))
```

### Обрезка полей и плёнка

```python
import numpy as np
from utils import Img2Film, autocrop

image = np.zeros((480, 640, 3), dtype=np.uint8)
image[100:400, 100:500] = 255

cropped = autocrop(image)     # убирает однотонные края
film = Img2Film()(cropped)    # обрамляет кадром фотоплёнки
```

`autocrop` сравнивает верхний и левый края с цветом левого верхнего пикселя,
а нижний и правый — с цветом правого нижнего. Если изображение однотонное,
функция возвращает `None`. `Img2Film` удобен для превью и демонстраций, но
добавляет поля и меняет размер изображения.

### Наложить маску на изображение

```python
import numpy as np
from utils import draw_mask_on_image

image = np.zeros((100, 160, 3), dtype=np.uint8)
mask = np.zeros((100, 160), dtype=bool)
mask[20:60, 30:90] = True

overlay = draw_mask_on_image(mask, image, color=(0, 255, 0), alpha=0.4)
```

`draw_mask_on_image` принимает бинарную или числовую маску и необязательное
изображение. Если не задать ни изображение, ни цвет, функция вернёт копию
маски при `alpha=1`, иначе `mask * alpha` в исходном типе маски. С
изображением без цвета заливка белая: `255` для `uint8` и `1.0` для float. В
обычном режиме маска приводится к float: `bool` — к 0/1, целочисленная
делится на максимум типа. Затем она умножается на `alpha`, а цвет
накладывается через `overlap_with_alpha`. Результат сохраняет тип
изображения. Монохромное изображение при цветной заливке становится
трёхканальным. Без изображения создаётся чёрное `uint8`-полотно.

### Цвета и палитры

```python
from utils import color_float_hsv_to_uint8_rgb, get_n_colors

red = color_float_hsv_to_uint8_rgb(0.0)       # (255, 0, 0)
cyan = color_float_hsv_to_uint8_rgb(0.5)      # (0, 255, 255)
translucent = color_float_hsv_to_uint8_rgb(0.0, a=0.5)  # (255, 0, 0, 127)
palette = get_n_colors(3)                     # три различных цвета
```

`color_float_hsv_to_uint8_rgb` принимает оттенок и насыщенность с яркостью в
диапазоне `0..1`; параметр `a` добавляет альфа-канал. `get_n_colors`
равномерно распределяет оттенки и возвращает список RGB-кортежей; используйте
его для раскраски классов или треков.

## 🧱 Видео

### Собрать видео из папки

```python
from utils import img_dir2video

img_dir2video(
    'frames',
    video_file='preview.mp4',
    fps=5,
    desc='Сборка превью',
)
```

Функция сортирует изображения, масштабирует кадры разных размеров с полями и
по умолчанию пересжимает результат в H.264. Для пустой папки возвращает
`None`. Если размер определить удалось (`imsize` задан или первый кадр
читается), возвращает абсолютный путь к `video_file` — даже если остальные
кадры не прочитались или `ffmpeg` не создал файл. При `imsize=None` и
нечитаемом первом кадре возникает `AttributeError`. Проверяйте существование
результата.
`rm_after_add=True` удаляет каждый исходный кадр сразу после записи во
временный файл, до пересжатия: при последующей ошибке кадры уже потеряны.

### Параметры видео

```python
from utils import get_video_info

info = get_video_info('video.mp4')
print(info['width'], info['height'], info['length'], info['fps'])
```

`get_video_info` возвращает ширину, высоту, число кадров по заголовку
контейнера и `fps`.

## 🏷️ Текст и наложения

### Подписи и водяные знаки

```python
import numpy as np
from utils import draw_contrast_text, overlap_with_alpha

image = np.zeros((100, 200, 3), dtype=np.uint8)
watermark = np.zeros((100, 200, 4), dtype=np.uint8)
watermark[..., 3] = 64

image = draw_contrast_text(image, 'Кадр 42\nПроверка')
image = overlap_with_alpha(image, watermark)
```

`draw_contrast_text` рисует белый текст с тёмной обводкой в левом верхнем углу
и возвращает копию изображения. `overlap_with_alpha` ждёт водяной знак с
альфа-каналом (`RGBA` или `LA`), совпадающий с изображением по высоте и
ширине. Целочисленные изображения нормализуются, результат сохраняет исходный
тип.

### Текст по центру

```python
import numpy as np
from utils import put_text_carefully

image = np.zeros((120, 320, 3), dtype=np.uint8)
image = put_text_carefully('Project 1', image, coordinates=(60, 160))
```

`text2img` растеризует строку в отдельное полутоновое изображение и по
умолчанию сам подбирает размер. `put_text_carefully` вызывает его, вписывает
текст в готовый кадр и сдвигает от краёв, если текст не помещается.

## 🧾 Таблицы

```python
import pandas as pd
from utils import df2img

df = pd.DataFrame({'label': ['car', 'person'], 'score': [0.9, 0.8]})
image = df2img(df, 'detections.png', title='Detections')
```

`df2img` рисует датафрейм через Matplotlib, сохраняет PNG и возвращает
RGBA-массив в диапазоне `0..1`. Без `file` используется временный файл,
который удаляется после чтения.

## ⚠️ Ограничения

- `get_video_info` доверяет заголовку контейнера: для битых файлов число
  кадров может быть неточным.
- `ImReadBuffer` не потокобезопасен; для параллельного чтения создавайте
  отдельный экземпляр на процесс или поток.
- `img_dir2video` вызывает `ffmpeg` для межкадрового сжатия; без `ffmpeg`
  используйте `intra_frame_compression_only=True` и расширение `.avi`.
- `autocrop` возвращает `None`, если все пиксели однотонные или после обрезки
  остаётся не более одной строки или одного столбца. Изображение без
  однотонных полей возвращается целиком.
- При переданном изображении или цвете `draw_mask_on_image` с `alpha != 1`
  умножает float-маску на месте.
- `overlap_with_alpha` требует совпадения размеров; водяной знак должен быть
  `H×W×2` или `H×W×4`. При несовпадении — `AssertionError`, для двумерного
  знака — `IndexError`.
- `put_text_carefully` корректно принимает готовое изображение; кортеж размера
  вместо изображения приводит к `ValueError` (в коде используется `img[:2]`,
  а не `img.shape[:2]`).
- `df2img` требует `pandas` и Matplotlib.
