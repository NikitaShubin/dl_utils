# 💾 cvat: бекапы, XML и неразмеченные данные

Парсинг распакованных CVAT-бекапов, сохранение разметки в XML и подготовка
задач без разметки.

## 🚀 Примеры

```python
# Сохранить подзадачу в XML для импорта в CVAT
from cvat import add_row2df, new_df, subtask2xml

df = add_row2df(
    new_df(), label='car', frame=0, true_frame=0,
    type='rectangle', points=[100, 100, 200, 200],
)
subtask = (df, 'frame_01.jpg', {0: 0})
subtask2xml(subtask, 'annotation.xml')
```

```python
# Подготовить задачу без разметки из одного изображения
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from cvat import file2unlabeled_subtask

with TemporaryDirectory() as tmp:
    image = Path(tmp) / 'frame_01.jpg'
    cv2.imwrite(str(image), np.zeros((10, 10, 3), dtype=np.uint8))
    df, file, true_frames = file2unlabeled_subtask(str(image))
    print(df, len(true_frames))  # None 1
```

```python
# Собрать manifest для изображения и связанных файлов
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from cvat import get_related_files

with TemporaryDirectory() as tmp:
    image = Path(tmp) / 'frame_01.jpg'
    cv2.imwrite(str(image), np.zeros((10, 10, 3), dtype=np.uint8))
    manifest = get_related_files(str(image), as_manifest=True)
    print(manifest[0]['width'], manifest[0]['height'])  # 10 10
```

## 📖 Чтение бекапов

### Прочитать распакованный бекап

```text
backups/
    Project_1/
        Task_1/
            task.json
            annotations.json
            data/
                video.mp4
```

```python
from cvat import cvat_backups2raw_tasks

raw_tasks = cvat_backups2raw_tasks('backups', desc='Парсинг')
for task in raw_tasks:
    for df, file, true_frames in task:
        print(len(df), file, len(true_frames))
```

`cvat_backups2raw_tasks` только читает задачи. Высокоуровневая
`cvat_backups2tasks` дополнительно удаляет дубли, интерполирует контуры, делит
последовательности по меткам `scene-start` / `scene-finish` и склеивает
многоконтурные полигоны. В текущей версии она падает на удалении дублей:
`drop_label_duplicates_in_task` не может хешировать словарь в столбце
`attribs`. Поэтому для чтения бекапа используйте `cvat_backups2raw_tasks` или
[`cvat_backup_task_dir2task`](#прочитать-одну-задачу), а постобработку
запускайте по шагам. Результат можно передать в
[`seg.save_tasks2segmentation_dataset`](../seg.md).

### Прочитать одну задачу

```python
from cvat import cvat_backup_task_dir2task

task = cvat_backup_task_dir2task('backups/Project_1/Task_1')
print(len(task))  # число подзадач
```

Вернётся список кортежей `(df, file, true_frames)`. Для этих примеров нужна
папка с распакованным бекапом CVAT.

## 💾 Сохранение и создание

### Сохранить подзадачу в XML

`subtask2xml` обходит все кадры из `true_frames` и пишет имена файлов из
`file`. Если `xml_file` не указан, функция возвращает XML-элемент и ничего не
пишет на диск. XML содержит только разметку, без изображений и видео.

### Создать задачу без разметки

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from cvat import dir2unlabeled_tasks

with TemporaryDirectory() as tmp:
    for name in ('01.jpg', '02.jpg'):
        image = Path(tmp) / name
        cv2.imwrite(str(image), np.zeros((10, 10, 3), dtype=np.uint8))
    tasks = dir2unlabeled_tasks(tmp, check_frames=True)
    print(len(tasks), len(tasks[0][0][2]))  # 1 2
```

`file2unlabeled_subtask` принимает файл, папку или список файлов. Для видео
число кадров оценивается по метаданным, а при `check_frames=True` кадры
декодируются. В возвращаемой подзадаче датафрейм равен `None`.

`dir2unlabeled_tasks` делает каждый видеофайл отдельной задачей, а изображения
группирует по папкам. При передаче списка путей используется `set`, поэтому
порядок задач не сохраняется.

## 🏷️ Служебные поля

### Разметка Яндекс Крауда

```python
from cvat import yandex2subtask

subtask = yandex2subtask('crowd/annotation.json', 'data/video.mp4')
```

Функция переводит JSON Яндекс Крауда в формат CVAT-подзадачи. Нужны
существующий JSON и видеофайл.

### Имя проекта и задачи

```python
from cvat import cvat_backup_task_dir2info

info = cvat_backup_task_dir2info('backups/Project_1/Task_1')
print(info['proj_name'], info['task_name'])
```

Функция понимает пути к папке задачи, папке `data` и к файлу внутри неё.

### Связанные файлы

CVAT позволяет прикладывать к изображению дополнительные файлы (карты
глубины, маски). `get_related_files` собирает словарь или manifest-список
таких связей. Передавайте файл изображения, а не папку: для manifest нужно
прочитать его размер через `PIL.Image.open`.

## ⚠️ Ограничения

- `cvat_backups2tasks` ожидает уже распакованные бекапы; распаковку выполняет
  `cvat_srv`.
- `cvat_backups2tasks` включает интерполяцию, разбиение по сценам и склейку
  многоконтурных полигонов, но в текущей версии падает на удалении дублей
  (`TypeError: unhashable type: 'dict'`). Для чтения используйте
  `cvat_backups2raw_tasks` или `cvat_backup_task_dir2task`, а шаги
  постобработки вызывайте отдельно.
- `subtask2xml` не копирует изображения и видео: XML содержит только разметку.
- `dir2unlabeled_tasks` сортирует изображения по именам; числовой порядок
  (`1, 2, 10`) не гарантируется. При передаче списка путей порядок теряется.
- `get_related_files(..., as_manifest=True)` ожидает файл изображения; папка
  приведёт к ошибке `Image.open`.
- `yandex2subtask` поддерживает только формат Crowd — другие форматы
  импортируйте через CVAT.
