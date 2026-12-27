# 🔍 gdinoal.py — Grounding DINO

Открытая детекция по текстовым запросам: модель находит объекты по описанию и
сразу переводит их в CVAT-датафрейм.

**Зависимости:** `groundingdino`, `torch`, `opencv-python`, `matplotlib`,
[`pt_utils.py`](pt_utils.md), [`cvat.py`](cvat/README.md),
[`cv_utils.py`](cv_utils.md), [`ml_utils.py`](ml_utils.md),
[`utils.py`](utils/README.md).

Примеры читают локальные файлы `frame_01.jpg` и `frame_02.jpg`: это
заглушки, подставьте свои пути. `preview.jpg` создаёт пример визуализации.

## 🚀 Примеры

```python
# Найти объекты по описанию
import cv2

from gdinoal import GDino

image = cv2.imread('frame_01.jpg')[..., ::-1]
model = GDino(prompt2label='person')
df = model(image)
print(df[['label', 'points']])
```

```python
# Обработать несколько кадров по отдельности
import cv2

from gdinoal import GDino

model = GDino(prompt2label='person')
frames = [
    cv2.imread(name)[..., ::-1]
    for name in ['frame_01.jpg', 'frame_02.jpg']
]
dfs = [model.img2df(frame, df_as_list_of_dfs=True) for frame in frames]
```

## 🔍 Детекция

### Найти объекты по описанию

```python
import cv2

from gdinoal import GDino

model = GDino(
    box_threshold=0.3,
    text_threshold=0.3,
    prompt2label={
        'person': 'person',
        'car': 'car',
        'traffic light': 'traffic_light',
    },
)
image = cv2.imread('frame_01.jpg')[..., ::-1]
df = model.img2df(image)

print(df[['label', 'points', 'attributes']])
```

Ключи `prompt2label` — текстовые запросы для модели, значения — метки в вашей
разметке. Ключи приводятся к нижнему регистру. Одной метке может
соответствовать несколько запросов; каждый запрос отображается в одну метку.
Точка внутри запроса запрещена: она разделяет запросы.

Если `prompt2label` — строка, она используется и как запрос, и как метка;
ключ запроса при этом приводится к нижнему регистру. Аргументы
`box_threshold` и `text_threshold` можно передать и в конструктор, и в
`img2df` или `draw`.

### Пакетная обработка кадров

`df_as_list_of_dfs=True` возвращает список однострочных датафреймов, по одному
на объект. Включайте флаг, когда объекты нужно обрабатывать по одному. Без флага
возвращается общий датафрейм, а при отсутствии объектов — `None`.

## 🎨 Визуализация

### Нарисовать результат

Записать превью в файл:

```python
import cv2

from gdinoal import GDino

model = GDino(prompt2label='person')
image = cv2.imread('frame_01.jpg')[..., ::-1]
preview = model.draw(image, prompt2label='person')
cv2.imwrite('preview.jpg', preview[..., ::-1])
```

Показать в ноутбуке:

```python
import cv2

from gdinoal import GDino

model = GDino(prompt2label='person')
image = cv2.imread('frame_01.jpg')[..., ::-1]
model.show(image, prompt2label='person')
```

`draw` рисует рамки и подписи с уверенностью, `show` выводит результат через
`matplotlib`. Цвета по умолчанию назначаются ключам запросов, поэтому при
разных ключах и метках задайте `color` словарём «метка → цвет RGB».

## ⚙️ Постобработка

```python
from boxmot_utils import Tracker
from cv_utils import NMS
from gdinoal import GDino

model = GDino(
    prompt2label={'person': 'person'},
    postprocess_filters=[NMS(), Tracker(tracker_type='ocsort')],
)
```

`postprocess_filters` принимает те же фильтры, что и
[`UltralyticsModel`](ul_utils.md). В примере
[`NMS`](cv_utils.md) убирает дубли, [`Tracker`](boxmot_utils.md) добавляет
`track_id`.

## ⚠️ Ограничения

- Если имя файла модели не совпадает с `groundingdino_swint_ogc.pth` или
  `groundingdino_swinb_cogcoor.pth`, путь считается папкой. В неё скачивается
  `groundingdino_swinb_cogcoor.pth`; существующий файл с другим именем не
  используется.
- Модель скачивается в `~/models`, только если передано имя файла без папки
  и файла ещё нет. Путь с папкой используется как есть.
- `img2df` возвращает `None`, если ничего не найдено; при
  `df_as_list_of_dfs=True` — пустой список.
- При `color='auto'` цвета назначаются ключам запросов, а ищутся по значениям
  `prompt2label`. Если метка не совпадает с запросом, рамка будет чёрной. Если
  `draw` вызван без `prompt2label`, автоматическая палитра пуста и все рамки
  тоже чёрные.
- Порог `box_threshold` отсекает рамки, `text_threshold` — совпадение текста.
  Слишком низкие значения дают много ложных срабатываний.
- Модель не обучается на ваших классах: качество зависит от формулировки
  запросов. Запрос `none` запрещён в любом регистре, а значение метки не может
  быть строкой `'None'`. Значения `'none'` и `'NONE'` допустимы.
