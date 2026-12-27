# 🏷️ cvat: метки

[← Индекс cvat](README.md)

`CVATLabel` и `CVATLabels` описывают схему классов CVAT: имена, цвета, типы,
атрибуты и вложенные подметки.

## 🚀 Примеры

```python
# Создать набор меток из списка имён
from cvat import CVATLabels

labels = CVATLabels(['car', 'person', 'traffic_light'])
print(labels.names())  # ['car', 'person', 'traffic_light']
```

```python
# Создать одну метку с атрибутом
from cvat import CVATLabel

label = CVATLabel({
    'name': 'car',
    'color': '#ff0000',
    'type': 'any',
    'attributes': [{'name': 'occluded', 'input_type': 'checkbox'}],
})
print(label.rgb)  # (255, 0, 0)
```

```python
# Прочитать схему классов из labels.json
from cvat import CVATLabels

labels = CVATLabels('project/labels.json')
for label in labels:
    print(label.name, label.color, label.type)
```

Для последнего примера нужен существующий `labels.json`.

## 🏷️ Метки

### Создать набор меток

```python
from cvat import CVATLabels

labels = CVATLabels([
    {'name': 'car', 'color': '#ff0000', 'type': 'any'},
    {'name': 'person', 'color': '#00ff00', 'type': 'any'},
])
```

Из строк `CVATLabels` создаёт метки типа `any` с автоматически подобранными
цветами. Класс также принимает список словарей и путь к JSON-файлу.

### Одна метка

```python
from cvat import CVATLabel

label = CVATLabel({
    'name': 'car',
    'color': '#ff0000',
    'type': 'any',
    'attributes': [{'name': 'occluded', 'input_type': 'checkbox'}],
})
label.rgb = (0, 255, 0)
print(label.color)      # #00ff00
print(label.to_dict()['name'])  # car
```

`to_dict()` возвращает словарь в формате CVAT. Цвет можно задать кортежем,
списком или числом. `CVATLabel` строго проверяет ключи словаря.

### Отсортировать и скопировать

```python
from cvat import CVATLabels

labels = CVATLabels(['person', 'car'])
sorted_labels = labels.sort()
copy_labels = labels.copy()
print(sorted_labels.names())  # ['car', 'person']
print(copy_labels.names())    # ['person', 'car']
```

`sort` возвращает новый набор, отсортированный по именам; вложенные подметки
сортируются тоже. `copy` делает глубокую копию.

## 📖 Файлы

Файл `labels.json` — JSON-список словарей меток. Для чтения нужны поля
`name`, `color` и `type`. Поле `attributes` необязательно и по умолчанию
пустое. `to_dict()` записывает только непустые поля, поэтому у метки без
атрибутов ключа `attributes` в файле не будет. Храните файл рядом с проектом.

```python
from cvat import CVATLabels
from utils import obj2json

labels = CVATLabels(['car', 'person'])
obj2json(labels.to_dicts(), 'labels.json')
```

`CVATLabels` не сохраняет файл сам: используйте `to_dicts()` и `obj2json`.

## 🎛️ Jupyter

```python
from cvat import CVATLabels
from ipy_utils import IPYRadioButtons

labels = CVATLabels(['car', 'person'])
IPYRadioButtons(
    **labels.get_ipy_radio_buttons_kwargs('Класс объекта:'),
    setter=print,
).show()
```

Виджет выводит радиокнопки с именами меток и вызывает `setter` при выборе.
Пример требует `ipywidgets`, `mpl_point_clicker` и `mpl_interactions`; вне
Jupyter создавать виджет не нужно — хватит
`labels.get_ipy_radio_buttons_kwargs()`.

## ⚠️ Ограничения

- `CVATLabel` строго проверяет ключи: незнакомое поле приводит к `ValueError`.
- Тип метки (`any`, `rectangle`, `polygon`, `mask` и другие) не проверяется
  при разметке; несоответствие обнаружится позже, в CVAT.
- Подметки (`sublabels`) поддерживаются, но их атрибуты не валидируются.
