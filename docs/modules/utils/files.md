# 📁 utils: файлы и архивы

[← Индекс utils](README.md)

Создание и удаление путей, поиск файлов, упаковка и распаковка архивов.

## 🚀 Примеры

```python
from utils import mkdirs, rmpath

# Создать и удалить папку результатов
mkdirs('results/run_01')
rmpath('results/run_01')
```

```python
from utils import get_file_list

# Найти файлы рекурсивно
py_files = get_file_list('.', '.py')
print(len(py_files))
```

```python
from utils import Zipper

# Упаковать папку и распаковать архив (нужна папка dataset)
Zipper.compress('dataset', 'dataset.zip')
Zipper.extract('dataset.zip', 'dataset_copy')
```

```python
from utils import filename2str, str2filename

# Сделать безопасное имя файла и вернуть исходное
safe = str2filename('Project 1: task/2')
print(filename2str(safe))  # Project 1: task/2
```

## 📁 Пути

`mkdirs(path)` создаёт все недостающие папки и возвращает `False`, если папка
уже существует. Если путь указывает на файл, возникает `FileExistsError`.
`rmpath(paths)` удаляет файл или папку со всем содержимым и возвращает `False`,
если пути уже нет. Список путей удаляется последовательно, результат — список
значений.

### Временные и пустые папки

```python
from utils import first_existed_path, get_empty_dir

tmp = get_empty_dir()                       # новая временная папка
cache = get_empty_dir('cache', clear=True)  # очистить, если не пуста
model = first_existed_path(['/mnt/models', './models', 'models'])
```

`get_empty_dir` по умолчанию падает, если папка не пуста; `clear=True`
разрешает очистку. `first_existed_path` возвращает `None`, если ни один путь
не существует.

## 🔍 Поиск

Примеры предполагают папку `data`; подставьте свой путь.

`get_file_list(path, extentions, recurcive=True)` ищет файлы по расширениям.
По умолчанию поиск рекурсивный; расширения можно передать строкой, списком
или множеством, регистр не важен. `'.*'`, `'all'` или пустой список означают
«все файлы».

```python
from utils import get_file_list

videos = get_file_list('data', ['.mp4', '.avi'], recurcive=False)
dirs = get_file_list('data', 'dir')
```

В режиме `'dir'` в результат входит и сам переданный путь.

## 🗜️ Архивы

`Zipper.compress` и `Zipper.extract` возвращают путь к результату или `False`
при ошибке; ошибка печатается, но не бросается. `remove_source=True` удаляет
исходник после успешной операции, `rewrite_target=True` разрешает
перезаписать архив при сжатии.

`Zipper` также работает как объект с заранее заданными путями:

```python
from utils import Zipper

zipper = Zipper(unzipped='dataset', zipped='dataset.zip')
zipper.compress()
zipper.extract()
```

### Распаковать папку с архивами

Для примера нужна папка `backups` с архивами `*.zip`; подставьте свой путь.

```python
from utils import unzip_dir

if __name__ == '__main__':
    unzipped_dirs = unzip_dir('backups', 'unzipped', desc='Распаковка бекапов')
```

Каждый `*.zip` распаковывается в подпапку с именем архива. Функция не
рекурсивна: смотрит только файлы верхнего уровня.

## 🏷️ Имена

`str2filename` оставляет без изменений только латинские буквы, цифры, `-` и
`_`, а всё остальное кодирует в процентах с префиксом `f_`. `filename2str`
восстанавливает исходную строку. `split_dir_name_ext` делит путь на папку,
имя и расширение:

```python
from utils import split_dir_name_ext

path, name, ext = split_dir_name_ext('data/video.mp4')
print(path, name, ext)  # data video .mp4
```

## ⚠️ Ограничения

- `rmpath` удаляет без подтверждения; для ценных путей проверяйте путь до
  вызова.
- `Zipper` не сохраняет пустые папки и символические ссылки так, как это
  делает `tar`, а при ошибке возвращает `False` вместо исключения.
- `rewrite_target` действует только при сжатии: `Zipper.extract` распаковывает
  в существующую папку и перезаписывает совпавшие файлы.
- `get_file_list` возвращает пути в порядке `os.listdir`; сортируйте
  результат, если порядок важен.
- `unzip_dir` по умолчанию распаковывает архивы в несколько процессов; в
  скрипте нужен `if __name__ == '__main__':`, в ноутбуке —
  `use_multiprocessing=False`.
