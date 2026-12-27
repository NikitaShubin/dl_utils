# ☁️ cvat_srv: серверные объекты

[← Индекс cvat_srv](README.md)

Навигация по CVAT, создание проектов и задач, бекапы, экспорт и импорт
разметки. Все операции идут через сервер, локальных копий здесь нет.

## 🚀 Примеры

Для примеров нужен запущенный CVAT-сервер и подготовленные проекты.

```python
# Подключиться и найти задачу по именам
from cvat_srv import CVATSRV

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
project = srv['Project 1']
task = project['Task 1']
job = task[0]
print(task.url, job.url)
```

```python
# Создать проект и задачу с видео
from cvat_srv import CVATSRV

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
project = srv.new('Project 2', ['car', 'person'])
task = project.new(
    'Task 2',
    'data/video.mp4',
    annotation_file='annotations.xml',
)
```

```python
# Скачать бекапы задачи и проекта
from cvat_srv import CVATSRV

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
project = srv['Project 1']
task = project['Task 1']
task_path = task.backup('./backups', desc='Бекап задачи')
project_path = project.backup('./backups', desc='Бекап проекта')
print(task_path, project_path)
```

```python
# Выгрузить разметку задачи в XML
from cvat_srv import CVATSRV

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
task = srv['Project 1']['Task 1']
task.get_annotations(
    'exports/Task 1.xml',
    format_name='CVAT for video 1.1',
)
```

## 🔌 Подключение

`CVATSRV` можно создать без аргументов — тогда адрес, логин и пароль
запрашиваются в консоли. По URL объекта работает отдельный вход:

```python
from cvat_srv import CVATSRV

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
task = srv.from_url('http://localhost:8080/tasks/42')
print(task.name)
```

### Пройти по иерархии

```python
from cvat_srv import CVATSRV

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
project = srv['Project 1']
task = project['Task 1']
print(srv.keys())          # имена проектов
print(project.keys())      # имена задач проекта
print(task.keys())         # номера подзадач задачи

print(task.parent().name)  # Project 1
print(len(project))        # число задач в проекте
```

Имена — это реальные имена объектов в CVAT. Если в проекте две задачи с
одинаковым именем, `project['Task 1']` вызовет `IndexError`.

## ➕ Создание

`project.new` создаёт задачу с метками проекта. Если разметки нет,
`annotation_file` можно не передавать. Видео должно быть единственным файлом,
изображения можно передавать списком. Создание проекта и задачи показано в
начале страницы.

## 💾 Бекапы

`backup` возвращает путь до архива. Если `path` оканчивается на `.zip`, это
считается именем файла; иначе имя собирается как `<path>/<имя объекта>.zip`.
Для набора объектов используйте список имён:

```python
from cvat_srv import CVATSRV

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
project = srv['Project 1']
paths = project.backup('./backups', name=['Task 1', 'Task 2'])
print(paths)
```

### Восстановить из бекапа

```python
from cvat_srv import CVATSRV

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
new_project = srv.restore('./backups/Project 1.zip')
new_task = srv['Project 1'].restore('./backups/Task 1.zip')
```

`srv.restore` создаёт проект, `project.restore` — задачу внутри проекта.
Восстановление на уровне задачи (`task.restore`) не поддерживается: метод
требует уровень сервера или проекта.

Массовые операции:

```python
from cvat_srv import CVATSRV

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
project = srv['Project 1']
project.backup_all('./backups')
restored = project.restore_all('./backups', return_id_only=False)
print(len(restored))
```

`project.restore_all` принимает папку с архивами задач или список путей и
возвращает объекты, если `return_id_only=False`. `srv.restore_all` работает с
архивами проектов.

## 🔄 Экспорт и импорт

`get_annotations` не перезаписывает существующий файл и сам создаёт папку.
Если указать `.zip`, архив сохранится целиком; иначе из него извлекается
`annotations.*`. Для примера ниже нужны существующий файл разметки
`exports/Task 1.xml` и папка `exports`: `export` не создаёт папку назначения.

```python
from cvat_srv import CVATSRV

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
task = srv['Project 1']['Task 1']
task.set_annotations('exports/Task 1.xml', format_name='CVAT 1.1')
task.export('exports/Task 1.zip', format='YOLO 1.1', include_images=True)
```

`set_annotations` заменяет разметку целиком. `export` выгружает датасет
вместе с изображениями.

## 📝 Описание

```python
from cvat_srv import CVATSRV

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
task = srv['Project 1']['Task 1']
task.guide = 'Размечайте только автомобили и пешеходов.'
print(task.guide)
```

Гайд хранится в Markdown. Вместо строки можно передать путь к файлу — он
прочитается при установке.

## 📖 Чтение задач

`ReadTasks` скачивает бекапы, распаковывает их и возвращает сырые задачи. По
завершении контекста временные папки удаляются:

```python
from cvat_srv import CVATSRV, ReadTasks

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
project = srv['Project 1']
with ReadTasks('./tmp/cvat_backup', './tmp/cvat_extract', project) as raw_tasks:
    for task in raw_tasks:
        for df, file, true_frames in task:
            print(len(df), file)
```

Если вызвать объект без `with`, удаления не будет: результат остаётся
доступен после завершения чтения.

## 🗑️ Удаление

```python
from cvat_srv import CVATSRV

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
task = srv['Project 1']['Task 1']
task.delete()
```

Сервер удаляет задачу сразу и необратимо. Перед удалением сделайте бекап.

## ⚠️ Ограничения

- `CVATSRV` делает сетевые запросы уже в конструкторе; проверьте адрес и
  учётные данные до создания объекта.
- `backup` и `restore` работают с архивами CVAT; формат экспорта разметки
  задаётся отдельно через `format_name`.
- `ReadTasks` удаляет `backup_path` и `extract_path` целиком, не только свои
  файлы. Не указывайте там ценные папки.
- Восстановление задачи возможно только на уровне сервера или проекта;
  `task.restore(...)` не поддерживается.
- `get_annotations` падает с `FileExistsError`, если целевой файл или его
  `.zip`-архив уже существует.
