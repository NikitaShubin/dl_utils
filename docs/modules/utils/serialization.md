# 💾 utils: сериализация

[← Индекс utils](README.md)

JSON и YAML в одну строку, плюс `ManyToOne` — словарь с обратным индексом для
классификаторов и справочников.

## 🚀 Примеры

```python
from utils import json2obj, obj2json, obj2yaml, yaml2obj

# Сохранить словарь в JSON и YAML и прочитать обратно
config = {'project': 'Project 1', 'labels': ['car', 'person']}
obj2json(config, 'config.json')
obj2yaml(config, 'config.yaml')
same_json = json2obj('config.json')
same_yaml = yaml2obj('config.yaml')
print(same_json == config, same_yaml == config)  # True True
```

```python
from utils import ManyToOne

# Построить классификатор и обратный индекс
classes = ManyToOne({'car': 'vehicle', 'bus': 'vehicle', 'cat': 'animal'})
print(classes['car'])               # vehicle
print(classes.one2many['vehicle'])  # ['car', 'bus']
```

## 📖 JSON/YAML

`obj2json` и `json2obj` работают с `.json`, `.jsonl` и `.jsonc`; `obj2yaml` и
`yaml2obj` — с YAML. `obj2json(..., compact=True)` пишет JSON без отступов —
удобно для больших файлов, которые читает только код.

```python
from utils import obj2json

obj2json({'labels': ['car', 'person']}, 'labels.json', compact=True)
```

## 📇 Классификатор

### Классификатор «многие к одному»

`ManyToOne` хранит соответствие `ключ → значение` и умеет отдавать обратный
индекс `значение → [ключи]`. Инициализация из обратного словаря работает без
явного типа: при `type='auto'` словарь, все значения которого — списки,
кортежи или множества, распознаётся как `one2many`:

```python
from utils import ManyToOne

classes = ManyToOne({'vehicle': ['car', 'bus'], 'animal': ['cat']})
print(classes['bus'])  # vehicle
```

### Сохранить классификатор

`save` по умолчанию пишет компактный обратный словарь; `type='many2one'`
разворачивает его обратно:

```python
from utils import ManyToOne

classes = ManyToOne({'car': 'vehicle', 'bus': 'vehicle', 'cat': 'animal'})

classes.save('classes.yaml')                   # обратный словарь
classes.save('classes.json', type='many2one')  # прямой словарь
```

Обратное чтение — обычный конструктор: тип определяется автоматически по
структуре файла.

## 🕸 Связи

```python
from utils import ManyToOne

classes = ManyToOne({'car': 'vehicle', 'bus': 'vehicle', 'cat': 'animal'})
diagram = classes.to_mermaid('classes.mmd')
print(diagram.splitlines()[0])  # graph LR
```

Получится `graph LR` с рёбрами от ключей к значениям. `to_mermaid` также
возвращает строку с диаграммой, её можно вставить в Markdown-документацию или
README.

## ⚠️ Ограничения

- `obj2yaml` использует `yaml.safe_dump`: произвольные Python-объекты не
  сериализуются, только базовые типы.
- `obj2json` поддерживает `.json`, `.jsonl` и `.jsonc`; для `.jsonl` на вход
  нужен список, кортеж или множество объектов.
- `ManyToOne` требует, чтобы в режиме `one2many` каждый ключ принадлежал
  ровно одной группе; пересечения вызывают `KeyError`.
- `json2obj` и `yaml2obj` возвращают то, что записано в файле: корневым
  элементом не обязан быть словарь.
