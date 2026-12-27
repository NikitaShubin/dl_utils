# 🩺 utils: диагностика и граф зависимостей

[← Индекс utils](README.md)

Разбор импортов через AST, построение Mermaid-графа модулей, сравнение
вложенных структур и подавление логов.

## 🚀 Примеры

```python
from utils import obj_diff

# Сравнить два конфига
print(obj_diff({'frames': 100}, {'frames': 90}))
# Несовпадение значений [frames]: 100 != 90!
```

```python
from utils import ImportVisitor

# Посчитать импорты верхнего уровня
visitor = ImportVisitor()
visitor.analyze_file('utils.py')
print(len(visitor.unconditional_imports))
```

```python
import logging
from utils import SuppressModuleLogs

# Спрятать INFO-логи проекта на время операции
with SuppressModuleLogs('my_project'):
    logging.getLogger('my_project').info('не попадёт в вывод')
```

## 🆚 Сравнение

### Сравнить две структуры

```python
from utils import obj_diff

expected = {'labels': ['car', 'person'], 'frames': 100}
actual = {'labels': ['car'], 'frames': 100}

print(obj_diff(expected, actual))
# Несовпадение размеров [labels]: 2 != 1!
```

`obj_diff` рекурсивно обходит словари, списки, кортежи и множества и
возвращает найденные расхождения. Сначала объекты сравниваются через `==`:
если сравнение истинно, различий нет даже при разных типах (`1` и `1.0`).
Затем проверяются типы и длины. Для словарей ищутся ключи первого словаря,
которых нет во втором, а списки, кортежи и множества перед поэлементным
сравнением пытаются сортироваться, поэтому исходный порядок может не
учитываться. Пустая строка означает полное совпадение.

## 🔍 Импорты

### Найти импорты файла

```python
from utils import ImportVisitor

visitor = ImportVisitor()
visitor.analyze_file('utils.py')

print(visitor.unconditional_imports)  # импорты верхнего уровня
print(visitor.conditional_imports)    # импорты внутри условий и функций
```

`analyze_file` сбрасывает предыдущее состояние и возвращает пару множеств.
`analyze_string` делает то же для исходного кода в строке.

## 🕸 Граф

### Построить граф зависимостей репозитория

```python
from utils import draw_repo_dependency_graph

path = draw_repo_dependency_graph('.')
print(path)  # ./dependency_graph.mmd
```

Функция обходит все `.py`-файлы верхнего уровня, кроме начинающихся с `_`,
и записывает Mermaid-граф. Содержимое `dependency_graph.mmd` переносится в
[корневой README](../../../README.md). Парная функция
`draw_repo_dependency_graph_dot` пишет `dependency_graph.dot` для Graphviz:

```python
from utils import draw_repo_dependency_graph_dot

path = draw_repo_dependency_graph_dot('.')
print(path)  # ./dependency_graph.dot
```

Рёбра — транзитивная редукция: `A → B` означает, что для `A` нужен `B`, а
окольные пути не дублируются. Пунктирное ребро соответствует условному
импорту.

### Разобрать граф вручную

```python
from utils import ImportVisitor

visitor = ImportVisitor()
graph = visitor.build_dependency_graph(['utils.py', 'cv_utils.py'])
reduced = visitor.filter_longest_paths(graph)

print(visitor.to_mermaid(reduced))
```

`build_dependency_graph` возвращает словарь с множествами `unconditional` и
`conditional` для каждого модуля. `filter_longest_paths` убирает короткие
пути, `to_mermaid` раскладывает узлы по уровням, а `to_dot` оставляет
Graphviz-вариант.

## 🔇 Логи

### Приглушить логи модуля

`SuppressModuleLogs` устанавливает уровень указанного модуля и его
обработчиков равным `level` (по умолчанию `logging.WARNING`). Уровень
ставится принудительно через `setLevel`: если он был выше `level`, то
понизится. Учитываются сам модуль и его подмодули по префиксу. При
`module_name=''` подавляются все именованные логгеры. Корневой логгер
`logging.getLogger()` не меняется.

```python
import logging
from utils import SuppressModuleLogs

logging.basicConfig(level=logging.INFO)

with SuppressModuleLogs('my_project', level=logging.WARNING):
    logging.getLogger('my_project').info('не попадёт в вывод')
    logging.getLogger('my_project').warning('попадёт в вывод')
```

Контекст подменяет `logging.getLogger` и `logging.Logger.addHandler`, поэтому
ловит и логгеры, созданные внутри блока. В [`ul_utils.py`](../ul_utils.md) он
используется для молчаливой загрузки `ultralytics`.

## ⚠️ Ограничения

- `ImportVisitor` смотрит только на синтаксис импортов: динамические
  `importlib.import_module('...')` в граф не попадают.
- `ImportVisitor` обходит только файлы верхнего уровня; пакеты и вложенные
  папки в граф не попадают.
- `obj_diff` сначала сравнивает значения через `==`: для многоэлементных
  NumPy-массивов это сразу бросает `ValueError` (неоднозначное булево
  значение).
- `SuppressModuleLogs` управляет только стандартным `logging`, а не `loguru`
  или выводом в `stdout`.
- `SuppressModuleLogs` меняет глобальные функции `logging` и уровни уже
  созданных логгеров и их обработчиков. После выхода уровни не
  восстанавливаются. Не используйте его в многопоточном коде без внешней
  синхронизации.
