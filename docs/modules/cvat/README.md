# 🏷️ cvat.py — формат CVAT-задач

`cvat.py` — ядро работы с разметкой CVAT: геометрия фигур, датафрейм
подзадачи, чтение бекапов и постобработка. Серверная обвязка вынесена в
[cvat_srv](../cvat_srv/README.md).

**Зависимости:** [`cv_utils.py`](../cv_utils.md),
[`video_utils.py`](../video_utils.md), [`utils.py`](../utils/README.md);
`pandas`, `numpy`, `opencv-python`, `scipy`, `matplotlib`, `Pillow`, `tqdm`.

## 🚀 Примеры

```python
# Создать прямоугольник и строку датафрейма
from cvat import CVATPoints

points = CVATPoints.from_yolobbox(0.5, 0.4, 0.2, 0.3, imsize=(1080, 1920))
df_row = points.to_dfrow(label='car', frame=0)
```

```python
# Собрать подзадачу из кадра и одного объекта
import numpy as np
from cvat import CVATPoints, add_row2df, new_df

image = np.zeros((1080, 1920, 3), dtype=np.uint8)
points = CVATPoints.from_yolobbox(0.5, 0.4, 0.2, 0.3, image.shape[:2])
df = add_row2df(
    new_df(), label='car', frame=0, true_frame=0,
    points=points.flatten(), type='rectangle',
)
subtask = (df, 'frame_01.jpg', {0: 0})
```

Для чтения бекапа нужна папка с распакованными задачами CVAT. Начните с
`cvat_backups2raw_tasks`, а высокоуровневую обёртку и порядок шагов опишет
[страница бекапов](backups.md):

```python
# Прочитать распакованный бекап без постобработки
from cvat import cvat_backups2raw_tasks

tasks = cvat_backups2raw_tasks('backups')
```

## 🗂️ Разделы

- [Датафрейм](dataframes.md) — создание строк, сохранение, конвертация в
  объекты и обратно
- [Геометрия](geometry.md) — `CVATPoints`, `Triangle`, преобразования
  контуров
- [Метки](labels.md) — `CVATLabel`, `CVATLabels`, цвета и атрибуты
- [Бекапы и файлы](backups.md) — парсинг CVAT-бекапов, XML, неразмеченные
  задачи
- [Постобработка](processing.md) — интерполяция, сцены, склейка контуров
- [Визуализация](visualization.md) — отрисовка кадров и превью-видео
- [Авторазметка](autolabeling.md) — применение модели к задаче или папке
  бекапов

## 🧩 Главные сущности

- [`CVATPoints`](geometry.md) — фигура одной разметки: прямоугольник, полигон,
  эллипс или точка; хранит координаты, тип и поворот.
- [Датафрейм](dataframes.md) — таблица фигур одной подзадачи; через неё модули
  обмениваются разметкой.
- Задача и подзадача — группировка датафреймов по видео или сцене; формат
  описан ниже.
- [`CVATLabel`](labels.md) — одна метка; [`CVATLabels`](labels.md) — набор
  меток, их цветов и атрибутов.

## 🗃️ Модель данных

Задача CVAT — список подзадач. Каждая подзадача — набор из трёх элементов
`(df, file, true_frames)`; функции принимают кортеж или список:

```text
subtask = (df, file, true_frames)
```

- `df` — `pandas.DataFrame` с разметкой;
- `file` — путь к видео или одному изображению либо список изображений;
- `true_frames` — словарь `номер кадра в CVAT → номер кадра в исходном файле`.

Задача нужна, чтобы группировать подзадачи одного видео или сцены: при
разбиении на train/val/test единицей служит задача, а не отдельный кадр.

## 📊 Датафрейм

Одна подзадача — один `pandas.DataFrame`. Столбцы: `track_id`, `label`, `frame`,
`true_frame`, `type`, `points`, `occluded`, `outside`, `z_order`, `rotation`,
`attributes`, `mutable_attributes`, `attribs`, `group`, `source`, `elements`.

Создание строк, сохранение и конвертация описаны на странице
[датафрейм](dataframes.md).

## 🔧 Как устроено

`CVATPoints` хранит координаты, тип фигуры и поворот. Методы `asrectangle`,
`aspolygon`, `crop`, `scale`, `rot90`, `flip` возвращают новые контуры, а
`to_dfrow` и `from_dfrow` связывают геометрию с датафреймом.

Парсер `cvat_backup_task_dir2task` читает распакованный бекап: `task.json` и
`annotations.json` каждой задачи и собирает строки в датафрейм.
`cvat_backups2raw_tasks` обходит папку с задачами, а `cvat_backups2tasks`
задумана как постобработка: удаление дублей, интерполяция, разбиение по сценам,
склейка многоконтурных полигонов и сортировка. В текущей версии она падает на
первом шаге, при удалении дублей: `drop_label_duplicates_in_task` передаёт
словарь `attribs` в `DataFrame.drop_duplicates`, и pandas бросает
`TypeError: unhashable type: 'dict'`. Читайте сырые задачи и выполняйте шаги
вручную, как описано в [бекапах](backups.md).

## ⚠️ Ограничения

- Один датафрейм описывает одну подзадачу; смешивать несколько видео в одном
  `df` нельзя.
- `true_frames` должен содержать все номера кадров из `df`: иначе
  `interpolate_df` падает с `KeyError`. Кадр, которого нет в `true_frames`,
  не попадёт в превью.
- `CVATPoints.crop` работает только с прямоугольниками; для обрезки датафрейма
  по области используйте `crop_df_labels` из [постобработки](processing.md) —
  он приводит фигуры к прямоугольникам.
- `df2bboxes` содержит ошибку и не работает; берите `df2objs` или `df2masks`
  со страницы [датафрейм](dataframes.md).
- Координаты хранятся в пикселях исходного изображения, а не в относительных
  единицах.
