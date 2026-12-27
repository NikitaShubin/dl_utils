# 🧩 utils: разное

[← Индекс utils](README.md)

Небольшие функции, которые не выросли в отдельные разделы: римские числа,
индексы и перестановки, случайные зёрна, круговой индекс.

## 🚀 Примеры

```python
from utils import a2hw

# Получить размер кадра из одного числа
height, width = a2hw(512)
print(height, width)  # 512 512
```

```python
from utils import CircleInd, reorder_lists

# Переставить списки и пройти по ним по кругу
order = [2, 0, 1]
names, scores = reorder_lists(order, ['car', 'person', 'bike'], [0.9, 0.6, 0.8])
index = CircleInd(circle=len(names))
print(names[index.inc()], scores[int(index)])  # car 0.9
```

## 🔢 Числа и коллекции

### Римские числа

```python
from utils import rim2arabic

print(rim2arabic('XIV'))      # 14
print(rim2arabic('MCMXCIV'))  # 1994
```

Обратного преобразования нет: функция нужна для чтения римских обозначений в
именах файлов и папок.

### Индексы и перестановки

```python
from utils import invert_index_vector, reorder_lists

order = [2, 0, 1]  # третий, первый, второй
print(invert_index_vector(order))  # [1, 2, 0]

names = ['car', 'person', 'bike']
scores = [0.9, 0.6, 0.8]
names, scores = reorder_lists(order, names, scores)
# names  == ['bike', 'car', 'person']
# scores == [0.8, 0.9, 0.6]
```

`invert_index_vector` строит обратную перестановку. Если индексы не
образуют полный диапазон `0..max`, в результате появятся `None` — это
ожидаемо.

### Списки произвольной вложенности

```python
from utils import flatten_list, unflatten_list

nested = [[1, 2], [3, [4, 5]]]
flat = flatten_list(nested)              # [1, 2, 3, 4, 5]
flat_copy = unflatten_list(flat, shape=[5])  # новая копия [1, 2, 3, 4, 5]
grid = unflatten_list(flat[:4], shape=[2, 2])
```

`flatten_list` принимает глубину: `depth=1` убирает только один уровень
вложенности. `unflatten_list` работает как `reshape` для списков; `-1`
вычисляется автоматически.

### Круговой индекс

```python
from utils import CircleInd

index = CircleInd(circle=4, ind=0)
print(index.inc())  # 1
print(index.dec())  # 0
print(index.dec())  # 3
```

`CircleInd` замыкается на границах и преобразуется в `int` через
`int(index)`: используйте для выбора цвета или кадра по кругу.

### Воспроизводимость случайных чисел

```python
import random
from utils import InternalRandomSeed

seed = InternalRandomSeed(start_seed=42)


@seed
def random_color():
    return random.choice(['red', 'green', 'blue'])


print(random_color())  # при одном start_seed результат воспроизводим
print(random.randint(0, 100))  # внешний генератор не сбит
```

`InternalRandomSeed` работает и как декоратор, и как контекстный менеджер.
Внутри блока контекст использует собственное состояние `random`, внешнее
остаётся нетронутым. Повторный вызов продолжает внутреннюю
последовательность, а не возвращает то же значение; `reset()` возвращает её к
`start_seed`.

### Привести значение к паре

```python
from utils import a2hw

print(a2hw(5))                        # (5, 5)
print(a2hw([1, 2]))                   # [1, 2]
print(a2hw([1, 2, 3], drop_tail=True))  # [1, 2]
```

`a2hw` дублирует одиночное значение, готовую пару возвращает как есть, а с
`drop_tail=True` обрезает длинную последовательность до двух элементов.
Полезен в функциях, где ширина и высота могут быть заданы одним числом.

### Проверка числовых типов

```python
import numpy as np
from utils import isfloat, isint

print(isint(3), isint(np.zeros(3, dtype=np.int16)))  # True True
print(isint(3.0), isfloat(np.float32(0.5)))          # False True
```

`isint` и `isfloat` распознают Python-числа, NumPy-скаляры, массивы и
`np.dtype`, но не приводят значение к другому типу. `bool` считается целым,
потому что наследуется от `int`.

## ⚠️ Ограничения

- `rim2arabic` понимает только заглавные и строчные латинские обозначения
  `M, D, C, L, X, V, I`.
- `InternalRandomSeed` управляет только `random` из стандартной библиотеки, а
  не генераторами NumPy или PyTorch.
- `CircleInd` не поддерживает шаг больше единицы и не реализует `__index__`:
  для индексации списка нужно явное `int(index)`.
- `flatten_list` разворачивает только списки, а не кортежи и другие
  итерируемые объекты.
