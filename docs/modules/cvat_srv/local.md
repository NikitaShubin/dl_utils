# 💻 cvat_srv: локальные копии

[← Индекс cvat_srv](README.md)

`clone()` скачивает бекап и отдаёт объект, у которого разметка лежит в
`pandas.DataFrame`. Меняйте `df`. Поле `file` меняйте только на файлы, уже
лежащие в `data` распакованного бекапа: `push()` не копирует новые файлы и
архивирует исходную папку.

## 🚀 Примеры

Для примеров нужен запущенный CVAT-сервер с проектом `Project 1`.

```python
# Скачать задачу, поправить разметку и отправить обратно
from cvat_srv import CVATSRV

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
local_task = srv['Project 1']['Task 1'].clone()
for job in local_task.data:
    job.df = job.df[job.df['label'] != 'person']
updated_task = local_task.push()
print(updated_task.url)
```

```python
# Изменить разметку всех задач проекта
from cvat_srv import CVATSRV

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
local_project = srv['Project 1'].clone()
for local_task in local_project.data:
    for job in local_task.data:
        job.df = job.df[job.df['label'] != 'person']
updated_project = local_project.push()
print(updated_project.url)
```

```python
# Переставить кадры задачи из отдельных изображений
from cvat_srv import CVATSRV

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
local_task = srv['Project 1']['Task 1'].clone()
local_task.reorder_frames([2, 0, 1])
local_task.push()
```

```python
# Сохранить правки только в локальной папке
from cvat_srv import CVATSRV

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
local_task = srv['Project 1']['Task 1'].clone()
local_task.push(local_only=True)
```

## ✏️ Изменение задачи

`push()` заменяет задачу на сервере: он удаляет старую и создаёт новую из
локальной копии. Метод возвращает уже новый серверный объект; старый `task`
после этого устарел.

### Изменить проект

По умолчанию проект отправляется по частям (`parted=True`): `push()`
восстанавливает задачи в существующем проекте и удаляет старые версии. Для
небольших проектов можно отключить разбиение:

```python
from cvat_srv import CVATSRV

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
project = srv['Project 1']
local_project = project.clone(parted=False)
```

### Переставить кадры

Если задача собрана из отдельных изображений, порядок можно задать по номерам
в именах файлов, вызвав `reorder_frames()` без аргументов. Явный порядок
передаётся списком индексов, как в примере выше. Метод работает только для
задачи с одной подзадачей и несколькими файлами изображений. Для видео он не
нужен.

## 📦 Устройство задачи

```python
from cvat_srv import CVATSRV

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
local_task = srv['Project 1']['Task 1'].clone()
print(local_task.info['name'])      # имя задачи
print(local_task.info['labels'])    # CVATLabels
print(len(local_task.data))         # число подзадач

job = local_task.data[0]
print(job.file)                     # путь к видео/изображению или список
print(len(job))                     # число кадров
print(job.df.columns)               # схема разметки
```

`job.df` — таблица аннотаций: `label`, `frame`, `type`, `points`, `outside`,
`attributes` и другие столбцы. `job.true_frames` — словарь `номер кадра в
CVAT → номер кадра в исходном файле`. У неразмеченной задачи `df` может быть
`None`.

## 💾 Локальные изменения

В режиме `local_only=True` `push()` обновляет только распакованную копию:
пишет `annotations.json`, `task.json` и `manifest.jsonl`, а `index.json`
удаляет. У проекта он дополнительно обновляет `project.json` и
`annotation_guide.md`. Архив не пересобирается, на сервер ничего не
отправляется. Так можно забрать данные и обработать их другими инструментами.

## 🗑️ Очистка

```python
from cvat_srv import CVATSRV

srv = CVATSRV('http://localhost:8080', 'admin', 'admin')
local_task = srv['Project 1']['Task 1'].clone()
local_task.rm_all_paths2remove()
```

Локальная копия занимает место на диске: архив и распакованная папка лежат во
временной директории. Они удаляются автоматически при уничтожении объекта, но
в долгом ноутбуке освобождайте их явно.

## ⚠️ Ограничения

- `clone()` можно вызывать только для проекта или задачи; подзадача
  редактируется в составе задачи.
- `push()` проверяет `df` через `check_df`: неизвестная метка, несоответствие
  `true_frame` или повтор трека в кадре вызовут `ValueError`. Исправьте `df`
  до `push()`.
- `push()` задачи пересоздаёт её. Проект при `parted=True` сохраняет `id`, но
  его задачи пересоздаются; при `parted=False` проект тоже пересоздаётся.
- `reorder_frames()` без аргументов молча возвращает управление, если задача
  не подходит. С явным списком при одной подзадаче она выбрасывает
  `ValueError`. При 0 подзадачах она падает с `IndexError` на `self.data[0]`.
  При нескольких подзадачах она подставляет repr первой вместо их числа.
- Временные папки удаляются деструктором; если процесс упал, их придётся
  удалить вручную.
