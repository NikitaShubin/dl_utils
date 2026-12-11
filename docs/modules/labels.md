# 🏷️ labels.py — метки и суперметки

Конвертор между именами классов, их расшифровками, суперклассами и номерами
суперклассов. Читает Excel, CSV и TSV, умеет работать со словарями.

**Зависимости:** `pandas`, `treelib`, `openpyxl` (для `.xlsx`),
[`utils.py`](utils/README.md).

## 🚀 Примеры

```python
from labels import LabelsConvertor

# Собрать классификатор и проверить неизвестные метки
converter = LabelsConvertor({'car': 'transport', 'bus': 'transport'})
print(converter['car'])  # transport
print(converter.get_unknown_labels(['car', 'tram']))  # {'tram'}
```

```python
import pandas as pd
from labels import LabelsConvertor

# Убрать ненужные классы из датафрейма
converter = LabelsConvertor(
    {'car': 'transport', 'person': 'people'},
    values2del={'people'},
)
df = pd.DataFrame({'label': ['car', 'person'], 'frame': [0, 1]})
print(converter.apply2df(df)['label'].tolist())  # ['transport']
```

## ✏️ Преобразование

### Заменить метки по словарю

```python
from labels import LabelsConvertor

converter = LabelsConvertor({
    'person': 'people',
    'crowd': 'people',
    'car': 'transport',
    'plane': 'transport',
})

print(converter('person'))  # people
```

Экземпляр — обычный словарь: `converter['car']` тоже работает. Если метки нет
в словаре, будет `KeyError`. `asdict()` возвращает копию словаря.
`CoreLabelsConvertor` — базовый класс с `apply2df`, `apply2objs` и
`get_unknown_labels`; `LabelsConvertor` добавляет загрузку таблиц и выбор
`main_dict`.

### Применить к датафрейму

```python
import pandas as pd
from labels import LabelsConvertor

converter = LabelsConvertor({'car': 'transport', 'bus': 'transport'})
df = pd.DataFrame({'label': ['car', 'bus'], 'frame': [0, 0]})

converted = converter.apply2df(df)
print(converted['label'].tolist())  # ['transport', 'transport']
```

Исходный датафрейм не меняется: возвращается копия с заменённым столбцом
`label`. Неизвестные метки не вызывают ошибку — они становятся `NaN`; для
проверки используйте `get_unknown_labels`.

### Применить к объектам

```python
from cv_utils import BBox
from labels import LabelsConvertor

converter = LabelsConvertor({'car': 'transport'})
objects = [BBox.from_yolo([0.5, 0.5, 0.2, 0.2], attribs={'label': 'car'})]

objects = converter.apply2objs(objects)
print(objects[0].attribs['label'])  # transport
```

Работает с любыми объектами, у которых есть `attribs['label']` и метод
`copy()`. Готовые объекты [`BBox` и `Mask`](cv_utils.md) подходят без
обёртки. Объекты без `attribs` или без ключа `label` вызывают `TypeError` или
`KeyError`.

## 📥 Загрузка

### Загрузить таблицу

Примеры ниже требуют подготовленные `labels.xlsx` и `superlabels.xlsx`; за
основу возьмите шаблоны из корня репозитория.

```python
from labels import LabelsConvertor

converter = LabelsConvertor('labels.xlsx', 'superlabels.xlsx')
```

Только таблица суперметок:

```python
from labels import LabelsConvertor

converter = LabelsConvertor('superlabels.xlsx')
```

Поддерживаются `.xlsx`, `.csv`, `.tsv`, `.txt`; тип таблицы определяется по
столбцам. В CSV и TXT разделитель — запятая, в TSV — табуляция. Шаблоны лежат
в корне репозитория: `labels_template.xlsx` и `superlabels_template.xlsx`.

В таблице меток первый столбец — иерархический индекс вида `1.1.1. Класс`:
номер задаёт вложенность, а текст после него становится расшифровкой метки.
Вместо арабских номеров можно использовать римские. Столбцы `Метка в CVAT` и
`Метка в другом источнике данных` задают имя класса и его синоним; если оба
пусты, строка только задаёт ветку дерева. Синонимы приводятся к нижнему
регистру.

В таблице суперметок обязательны `№ п/п`, `Наименование суперкласса`,
`Классы (содержимое суперкласса)` и `Приоритет`. Столбец
`Классы (содержимое суперкласса)` содержит расшифровки меток; пустое
`Наименование суперкласса` означает продолжение предыдущего суперкласса.
Обычные суперклассы нумеруются с 1, неиспользуемые — `0`, запрещённые — `-1`.
После чтения из номеров вычитается единица, поэтому в коде они становятся
`-1` и `-2`.

Для `.xlsx` нужен `openpyxl`. Старый `.xls` пересохраните в `.xlsx`: код
пытается открыть его через `openpyxl`, а тот этот формат не читает.

## 🎯 Представление

### Выбрать итоговое представление

```python
from labels import LabelsConvertor

converter = LabelsConvertor(
    {'person': 'человек', 'crowd': 'толпа'},
    {'человек': 'people', 'толпа': 'people'},
)
print(converter.main_dict)  # label2superlabel

converter.main_dict = 'label2meaning'
print(converter('person'))  # человек
```

`main_dict` определяет, что вернёт вызов экземпляра:

- `label2superind` — имя метки в номер суперметки (для YOLO и масок `seg`);
- `label2superlabel` — имя метки в имя суперметки;
- `meaning2superind` — расшифровка в номер суперметки;
- `label2meaning` — имя метки в расшифровку;
- `meaning2superlabel` — расшифровка в имя суперметки;
- `superlabel2superind` — имя суперметки в номер.

`auto` (по умолчанию) выбирает самый длинный переход, который позволяют
данные. Недоступный переход при смене `main_dict` вызывает
`NotImplementedError`.

## 🚫 Удаление и запрет

### Удалить метки

```python
from cv_utils import BBox
from labels import LabelsConvertor

converter = LabelsConvertor(
    {'car': 'transport', 'person': 'people'},
    values2del={'people'},
)
objects = [
    BBox.from_yolo([0.5, 0.5, 0.2, 0.2], attribs={'label': 'car'}),
    BBox.from_yolo([0.6, 0.6, 0.2, 0.2], attribs={'label': 'person'}),
]

kept = converter.apply2objs(objects)
print([obj.attribs['label'] for obj in kept])  # ['transport']
```

### Запретить метки

```python
import pandas as pd
from labels import ForbiddenLabelError, LabelsConvertor

converter = LabelsConvertor(
    {'car': 'transport', 'person': 'people'},
    values2raise={'people'},
)
df = pd.DataFrame({'label': ['car', 'person'], 'frame': [0, 1]})

try:
    converter.apply2df(df)
except ForbiddenLabelError as error:
    print(error)
# ForbiddenLabelError: В кадрах {1} найдены запрещённые объекты!
```

`apply2df` и `apply2objs` выбрасывают объекты с `values2del` и бросают
`ForbiddenLabelError` при `values2raise`. Для `apply2df` при проверке
запрещённых меток нужен столбец `frame`. Прямой вызов `converter('person')`
запрет игнорирует.

## ✅ Проверка

### Проверить неизвестные метки

```python
import pandas as pd
from labels import LabelsConvertor

converter = LabelsConvertor({'car': 'transport'})
df = pd.DataFrame({'label': ['car', 'bus']})

unknown = converter.get_unknown_labels(df)
print(unknown)  # {'bus'}
```

`get_unknown_labels` принимает датафрейм со столбцом `label`, список, кортеж
или множество меток.

## ⚠️ Ограничения

- `apply2df` меняет только столбец `label`; атрибуты внутри `attributes` не
  конвертируются.
- `apply2df` не проверяет неизвестные метки: они становятся `NaN`.
- Цепочка `label → meaning → superlabel` должна быть согласованной: разные
  расшифровки одной метки дают ошибку.
- Для `.xlsx` нужен `openpyxl`; старый `.xls` не поддерживается, пересохраните
  его в `.xlsx`.
- `values2del` и `values2raise` не действуют при вызове экземпляра как функции.
- При загрузке таблицы суперметок значения `values2del` и `values2raise` по
  умолчанию берутся из служебных номеров; чтобы очистить их, передайте пустые
  списки.
