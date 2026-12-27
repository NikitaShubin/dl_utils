# 🧵 utils: параллельная обработка

[← Индекс utils](README.md)

`mpmap` — параллельный аналог `map` — и помощники для матричных вычислений и
подготовки аргументов.

## 🚀 Примеры

```python
from pathlib import Path
from utils import get_file_list, mpmap


def file_size(path):
    return Path(path).stat().st_size


if __name__ == '__main__':
    # Посчитать размеры файлов параллельно
    files = get_file_list('.', '.py')
    sizes = mpmap(file_size, files, num_procs=4, desc='Размеры файлов')
    print(sum(sizes))
```

```python
from utils import apply_on_cartesian_product


def common_labels(first, second):
    return len(set(first) & set(second))


# Матрица попарных пересечений наборов меток
label_sets = [{'car', 'bus'}, {'bus', 'tram'}, {'car'}]
matrix = apply_on_cartesian_product(
    common_labels,
    label_sets,
    symmetric=True,
    num_procs=1,
)
print(matrix.shape)  # (3, 3)
```

## ⚙️ Параллельная обработка

### Обработать список в несколько процессов

`mpmap` принимает несколько списков аргументов; они распараллеливаются
попарно, как в `Pool.starmap`:

```python
from utils import mpmap


def add(a, b):
    return a + b


print(mpmap(add, [1, 2], [10, 20], num_procs=1))  # [11, 22]
```

`num_procs=0` (по умолчанию) берёт все ядра, `num_procs=1` выполняет код в
текущем процессе без `multiprocessing`. Дробное значение трактуется как доля
ядер: `num_procs=0.5`.

### Сгруппировать мелкие задачи

Для коротких функций накладные расходы на процесс превышают время работы.
При `num_procs > 1` `batch_size` собирает несколько элементов в одну задачу;
при `num_procs=1` параметр игнорируется:

```python
from utils import mpmap


def square(value):
    return value * value


if __name__ == '__main__':
    print(mpmap(square, range(5), batch_size=2, num_procs=2))
    # [0, 1, 4, 9, 16]
```

## ↔️ Перестановки

### Переставить аргументы для `mpmap`

`invzip` превращает список кортежей аргументов в список списков — ровно то,
что ждёт `mpmap`:

```python
from utils import invzip

pairs = [(1, 'left'), (2, 'right')]
numbers, sides = invzip(pairs)
print(numbers, sides)  # [1, 2] ['left', 'right']
```

## 📐 Матрицы

### Матрица попарных значений

`apply_on_cartesian_product` применяет функцию к каждой паре элементов и
возвращает матрицу с `dtype=object`. Если `values2` не передан, функция
работает с декартовым квадратом `values1`. Параметр `symmetric=True` действует
только в этом случае: для симметричной функции считается лишь верхний
треугольник, а результат отражается на нижний.

`diag_val` заполняет диагональ без вызова функции, но только когда `values2`
не передан. Диагональ можно посчитать и самой функцией — как в примере выше.

## ⚠️ Ограничения

- При `num_procs > 1` аргументы и результаты `mpmap` должны быть
  сериализуемы `pickle`: лямбды и локальные функции не подойдут, нужна
  функция верхнего уровня. При `num_procs=1` функция выполняется в текущем
  процессе через `map`.
- В скрипте с `num_procs > 1` нужен `if __name__ == '__main__':`; в ноутбуке
  и интерактивной сессии используйте `num_procs=1`.
- При `num_procs > 1` побочные эффекты в дочерних процессах не возвращаются
  в родительский; результат передавайте только через возвращаемое значение.
- `mpmap` не управляет памятью GPU: внутри процесса каждый воркер загрузит
  свою копию модели, если она создаётся в функции.
- `apply_on_cartesian_product` возвращает матрицу объектов, а не чисел:
  приводите `dtype` самостоятельно, если нужны вычисления над ней.
- `symmetric=True` учитывается только при `values2=None`. С явным `values2`
  параметр игнорируется и вычисляется вся матрица.
