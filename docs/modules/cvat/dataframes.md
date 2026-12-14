# 📊 cvat: датафрейм

[← Индекс cvat](README.md)

Создание строк, изменение, сохранение и конвертация между датафреймом и
объектами [`Mask`](../cv_utils.md)/[`BBox`](../cv_utils.md).

## 🚀 Примеры

```python
# Создать строку, сохранить датафрейм и прочитать обратно
from cvat import CVATPoints, add_row2df, df_load, df_save, new_df

points = CVATPoints.from_yolobbox(0.5, 0.4, 0.2, 0.3, imsize=(1080, 1920))
df = add_row2df(
    new_df(), label='car', frame=0, true_frame=0,
    points=points.flatten().tolist(), type='rectangle',
)
df_save(df, 'annotations.tsv')
restored = df_load('annotations.tsv')
print(restored.loc[0, 'label'])  # car
```

```python
# Превратить датафрейм в объекты и обратно
from cvat import add_row2df, df2objs, new_df, objs2df

df = add_row2df(
    new_df(), label='car', frame=0, true_frame=0,
    type='rectangle', points=[100, 100, 200, 200],
)
objects = df2objs(df, imsize=(1080, 1920))
restored = objs2df(objects, label='car', frame=0)
print(type(objects[0]).__name__)  # BBox
```

```python
# Собрать словарь разметки в формате annotations.json
from cvat import add_row2df, df2annotations, new_df

df = add_row2df(
    new_df(), label='car', frame=0, true_frame=0,
    type='rectangle', points=[100, 100, 200, 200],
)
annotations = df2annotations(df)
print(annotations['shapes'][0]['type'])  # rectangle
```

## ➕ Создание и изменение

### Создать строку

```python
from cvat import add_row2df

row = add_row2df(
    label='person', frame=1, true_frame=10,
    type='points', points=[100, 200],
)
print(len(row), row.loc[0, 'track_id'])  # 1 None
```

`new_df` создаёт пустой датафрейм с нужными типами столбцов. `add_row2df`
заполняет незаданные поля значениями по умолчанию; если `df` не передан,
возвращается новый датафрейм с одной строкой.

### Изменить строку

```python
from cvat import add_row2df, update_row

row = add_row2df(label='car').iloc[0]
row = update_row(row, label='truck', outside=True, note='manual')
print(row['label'], row['attribs'])  # truck {'note': 'manual'}
```

`update_row` не меняет исходную строку, если `inplace=False` (по умолчанию).
Незнакомые столбцам ключи попадают в `attribs`. При этом старые значения
`attribs` не сохраняются: словарь заменяется переданными незнакомыми ключами.

## 💾 Сохранение и объединение

### Сохранить и загрузить

Формат — TSV. Списки и словари сериализуются в строки и восстанавливаются при
чтении; `track_id=None` переживает сохранение. Пример сохранения и чтения —
в начале страницы. Координаты перед сохранением должны быть обычным списком:
`points.flatten()` возвращает `numpy.ndarray`, а `df_load` не умеет разбирать
его строковое представление. Используйте `points.flatten().tolist()`.

### Объединить датафреймы

```python
from cvat import add_row2df, concat_dfs

df_1 = add_row2df(label='car', track_id=0)
df_2 = add_row2df(label='person', track_id=0)
full_df = concat_dfs([df_1, df_2], smart=True)
print(full_df['track_id'].tolist())  # [0, 1]
```

`concat_dfs` принимает датафреймы, строки и вложенные списки. `smart=True`
перенумеровывает пересекающиеся `track_id` перед объединением.

## 🔄 Конвертация

### Конвертировать в объекты

```python
from cvat import add_row2df, df2masks, new_df

df = add_row2df(
    new_df(), label='car', frame=0, true_frame=0,
    type='polygon', points=[100, 100, 200, 100, 200, 200],
)
masks = df2masks(df, imsize=(1080, 1920), saving_memory=True)
print(type(masks[0]).__name__)
```

`df2objs` выбирает `Mask` для полигонов и `BBox` для прямоугольников.
Остальные типы он не поддерживает и выбрасывает `TypeError`. `df2masks`
принимает `rectangle`, `polygon`, `polyline` и `ellipse`; `points` даёт
`ValueError`, а `tag` с пустыми `points` — пустую маску. `saving_memory=True`
создаёт маски лениво.

### Конвертировать обратно

Дополнительные аргументы `objs2df` становятся значениями столбцов; атрибуты
объектов добавляются из `obj.attribs`. Обратное преобразование для `BBox` и
`Mask` показано в начале страницы.

### Получить `annotations.json`

`df2annotations` возвращает словарь с тегами, формами и треками в формате
CVAT. Записать его можно через `utils.obj2json`:

```python
from cvat import add_row2df, df2annotations, new_df
from utils import obj2json

df = add_row2df(
    new_df(), label='car', frame=0, true_frame=0,
    type='rectangle', points=[100, 100, 200, 200],
)
obj2json(df2annotations(df), 'annotations.json')
```

`df2annotations` не создаёт `manifest.jsonl` и не копирует файлы — это делает
код сборки бекапа.

## ✅ Проверка

```python
from cvat import add_row2df, check_df

df = add_row2df(label='car', frame=0, true_frame=0, track_id=1)
df = add_row2df(df, label='car', frame=0, true_frame=0, track_id=1)
problems = check_df(df, labels=['person'])
print(sorted(problems))
```

`check_df` возвращает словарь множеств с проблемами, а не печатает их и не
выбрасывает исключение. При переданном `true_frames` он проверяет соответствие
`true_frame` номеру `frame`, без словаря — только согласованность строк: один
`frame` не должен иметь разные `true_frame`. Ещё он проверяет неизвестные
метки и повтор трека в одном кадре. Проверки выхода за границы изображения в
текущей версии нет.

## ⚠️ Ограничения

- `df2bboxes` содержит ошибку: в цикле используется неопределённая `mask`,
  поэтому функция падает с `NameError`. Используйте `df2objs` или `df2masks`.
- `check_df` не проверяет границы кадра и геометрию контуров, несмотря на
  упоминание такой проверки в исходнике.
- `df2objs` поддерживает только `rectangle` и `polygon`.
- `concat_dfs(smart=True)` меняет только `track_id`, но не `frame`; кадры
  разных подзадач могут пересекаться.
- `df_save` сохраняет только один датафрейм; для задачи используйте по файлу
  на подзадачу.
- `df_save`/`df_load` не переживают `numpy.ndarray` в `points`: сохраняйте
  координаты списком.
- `update_row` заменяет `attribs`, а не дополняет его. `add_row2df` с
  аргументом `attribs=` тоже теряет словарь: передавайте атрибуты отдельными
  ключами, которые не совпадают со столбцами.
