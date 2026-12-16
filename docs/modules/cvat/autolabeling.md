# 🤖 cvat: авторазметка

[← Индекс cvat](README.md)

Применение модели к готовой CVAT-задаче или к распакованному бекапу. Модель —
любой вызываемый объект, который принимает RGB-кадр и возвращает датафрейм в
формате CVAT или `None`.

## 🚀 Примеры

```python
# Применить функцию-модель к задаче из одного изображения
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from cvat import add_row2df, new_df, tasks_auto_annottation

def img2df(image):
    return add_row2df(
        new_df(), label='person', type='rectangle',
        points=[10, 10, 100, 100], frame=0, true_frame=0,
    )

with TemporaryDirectory() as tmp:
    image = Path(tmp) / 'frame_01.jpg'
    cv2.imwrite(str(image), np.zeros((480, 640, 3), dtype=np.uint8))
    tasks = [[(None, str(image), {0: 0})]]
    annotated = tasks_auto_annottation(tasks, img2df, label='person')
    print(len(annotated[0][0][0]))  # 1
```

```python
# Разметить одну задачу из распакованного бекапа
from pathlib import Path

from cvat import add_row2df, cvat_backup_task_dir2auto_annotation_xml, new_df

def img2df(image):
    return add_row2df(
        new_df(), label='person', type='rectangle',
        points=[10, 10, 100, 100], frame=0, true_frame=0,
    )

Path('exports').mkdir(exist_ok=True)
cvat_backup_task_dir2auto_annotation_xml(
    'backups/Project_1/Task_1',
    img2df,
    label='person',
    xml_file='exports/Task_1_auto.xml',
)
```

```python
# Разметить все задачи бекапа и сохранить XML в общую папку
from pathlib import Path

from cvat import add_row2df, cvat_backup_dir2auto_annotation_xmls, new_df

def img2df(image):
    return add_row2df(
        new_df(), label='person', type='rectangle',
        points=[10, 10, 100, 100], frame=0, true_frame=0,
    )

Path('exports/auto').mkdir(parents=True, exist_ok=True)
cvat_backup_dir2auto_annotation_xmls(
    'backups/Project_1',
    img2df,
    label='person',
    xml_dir='exports/auto',
    num_procs=2,
)
```

Для примеров с бекапами нужна папка с распакованными задачами CVAT. Вместо
`img2df` можно передать метод реальной модели, например
[`GDino.img2df`](../gdinoal.md).

## 🎯 Разметка задач

### Разметить задачу

`tasks_auto_annottation` перебирает подзадачи и кадры, вызывает модель и
собирает результат в датафрейм. `store_prev_annotation=True` сохраняет
исходную разметку и добавляет новую; `False` заменяет её результатом модели.
Параметр `label` заполняет только пропущенные метки в ответе модели.

### Постобработка подзадач

`postprocess_filters` — список функций, которые получают и возвращают
подзадачу `(df, file, true_frames)`. Так можно применить
[`hide_skipped_objects_in_subtask`](processing.md) или
[`autofix_subtask`](processing.md) сразу после модели.

### Сброс модели

`task_auto_annottation` вызывает `img2df.reset()` перед каждой задачей, если
метод существует. `tasks_auto_annottation` дополнительно сбрасывает модель
после обработки всего списка. Для модели с состоянием это важно: трекер не
должен переносить состояние из одной задачи в другую.

## 💾 Разметка бекапов

### Разметить одну задачу из бекапа

`cvat_backup_task_dir2auto_annotation_xml` читает распакованную задачу,
применяет модель и сохраняет XML, совместимый с CVAT. Если `xml_file` не
указан, функция создаёт файл в папке задачи. Функция требует ровно одну
подзадачу и падает на утверждении `len(task) == 1`, если подзадач больше.

### Разметить весь бекап

`cvat_backup_dir2auto_annotation_xmls` обходит папки задач и создаёт для
каждой отдельный XML. Папку из `xml_dir` нужно создать заранее: в текущей
версии функция не создаёт её, а проверяет `os.path.isdir(xml_dir)`.
Если `xml_dir` не указан, функция пишет XML рядом с папками задач.

## ⚠️ Ограничения

- Модель должна возвращать датафрейм с колонками CVAT или `None`; строки без
  метки получат `label` из аргумента.
- `cvat_backup_task_dir2auto_annotation_xml` работает только с задачами из
  одной подзадачи.
- `cvat_backup_dir2auto_annotation_xmls` не создаёт `xml_dir`; создайте папку
  до вызова, иначе запись не удастся.
- При `num_procs > 1` модель копируется в каждый процесс; GPU-память может
  закончиться.
- Авторазметка не проверяет геометрию: контуры могут выходить за границы
  кадра. `autofix_df` решает другую задачу — убирает смену класса внутри
  трека.
- XML не содержит исходных файлов; для импорта в CVAT задача должна уже
  существовать.
