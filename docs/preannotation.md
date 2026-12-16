# ✨ PreAnnotation: готовые сценарии предразметки

Ноутбуки для автоматической разметки изображений и видео с выгрузкой в CVAT.
Внутри — те же модули `dl_utils`, но собранные в интерактивный процесс.

## 🚀 Запустить

В основном Docker-контейнере `dl_utils` откройте ноутбук из
`PreAnnotation/` и выполните первую ячейку с кодом: она добавляет `./..` и
`./src` в `sys.path`.

Отдельный контейнер для предразметки:

```bash
PreAnnotation/restart.sh
```

JupyterLab будет доступен на порту `573`, пароль — `PreAnnotator`. Папка
`PreAnnotation/project/` монтируется в `/workspace/project`, поэтому входные
файлы и результаты можно хранить в ней.

Оба Docker-образа уже содержат SAM 2, SAM 3, `decord` и веса SAM 2, SAM 3 и
Grounding DINO; в образе `PreAnnotation` также заранее скачаны YOLO и ReID.
Вне Docker поставьте зависимости. SAM 2 при стандартном имени без папки
скачивает веса в `~/models`; SAM 3 при вызове без аргумента кладёт их в
`~/models`, а переданное имя без папки считает путём в текущей папке
([sam2al](modules/sam2al.md), [sam3al](modules/sam3al.md)).

Страницы модулей: [cvat](modules/cvat/README.md),
[cvat_srv](modules/cvat_srv/README.md), [ul_utils](modules/ul_utils.md),
[sam2al](modules/sam2al.md), [sam3al](modules/sam3al.md),
[ipy_utils](modules/ipy_utils.md).

## 🎯 Detection.ipynb

Детекция и трекинг. Ноутбук поддерживает два варианта:

- YOLO + Ultralytics — детекция с COCO-классами
  ([ul_utils](modules/ul_utils.md));
- Grounding DINO + BoxMOT — открытая детекция по текстовым запросам, медленнее
  ([gdinoal](modules/gdinoal.md), [boxmot_utils](modules/boxmot_utils.md)).

Типовой поток. Для примера нужны видео `project/people.mp4`, веса YOLO и GPU
или CPU. В ячейке настройки `Detection.ipynb` по умолчанию выбран GPU 1;
укажите свой номер или раскомментируйте `CUDA_VISIBLE_DEVICES='-1'` для CPU:

```python
from cvat import (
    autofix_subtask,
    dir2unlabeled_tasks,
    hide_skipped_objects_in_subtask,
    tasks_auto_annottation,
)
from ul_utils import UltralyticsModel

tasks = dir2unlabeled_tasks('./project/people.mp4', desc='Индексация')

img2df = UltralyticsModel(
    model='yolo26x.pt',
    tracker='botsort.yaml',
    mode='preannotation',
)

tasks = tasks_auto_annottation(
    tasks,
    img2df,
    label='undefined',
    postprocess_filters=[autofix_subtask, hide_skipped_objects_in_subtask],
)
```

`tasks_auto_annottation` применяет `postprocess_filters` в ходе авторазметки.
Затем ноутбук строит превью через
[`tasks2preview`](modules/cvat/visualization.md#превью-списка-задач)
и выгружает XML в проект CVAT через
[`CVATSRV`](modules/cvat_srv/README.md). Функции работы с задачами описаны в
[cvat](modules/cvat/README.md).

## 🖌️ Segmentation.ipynb

Интерактивная сегментация видео через SAM 2. Модель и методы описаны в
[sam2al](modules/sam2al.md), виджет подсказок — в
[ipy_utils](modules/ipy_utils.md).

Для примера нужны файл `project/people.mp4` и веса SAM 2: при стандартном
имени `sam2.1_hiera_large.pt` они скачаются в `~/models`. GPU ускоряет работу.

```python
import numpy as np

from sam2al import SAM2

sam2 = SAM2(half=False)
sam2.load_video('project/people.mp4', offload_video_to_cpu=True)
sam2.go_to(frame=120, obj_id='new', label='person')
sam2.points2masks(
    msk_points=np.zeros((0, 2)),
    box_points=np.array([[100, 200, 300, 400]]),
    pos_points=np.array([[150, 250]]),
    neg_points=np.zeros((0, 2)),
)
```

Подсказки ставятся виджетом `IPYInteractiveSegmentation` или вручную,
как выше.

### SAM 2 → CVAT

1. Создайте проект CVAT и все нужные метки заранее, например
   `project = srv.new('Project 1', ['person', 'car'])`, где `srv` — подключение
   [`CVATSRV`](modules/cvat_srv/README.md).
2. Поставьте подсказки на опорных кадрах.
3. Соберите подзадачу:
   `df, file, true_frames = sam2.build_subtask(fit_segments=True)`.
4. Выгрузите результат в проект CVAT: `sam2.export2cvat(project)`.

`export2cvat` требует готовый проект со всеми метками; подробности — в разделе
[«Выгрузить в CVAT»](modules/sam2al.md#выгрузить-в-cvat). `Segmentation.ipynb`
при источнике «задача CVAT» разметку дополняет: объединяет старую и новую через
[`concat_dfs`](modules/cvat/dataframes.md#объединить-датафреймы) и отправляет
XML через
[`task.set_annotations`](modules/cvat_srv/remote.md).

Подсказки хранятся в TSV (по умолчанию рядом с видео), поэтому работу можно
прервать и продолжить.

## 🧠 SAM3.ipynb

Сегментация через SAM 3 с текстовыми запросами. Ноутбук использует
`SAM3VideoSemanticPredictor` из Ultralytics и обёртку
[`UltralyticsModel`](modules/ul_utils.md); особенности SAM 3 описаны в
[sam3al](modules/sam3al.md). Для примера нужны веса SAM 3 и видео
`project/people.mp4`; GPU желателен, но на CPU пример тоже работает —
медленнее.

```python
from ultralytics.models.sam import SAM3VideoSemanticPredictor

from ul_utils import UltralyticsModel

predictor = SAM3VideoSemanticPredictor(overrides={
    'conf': 0.25,
    'task': 'segment',
    'mode': 'predict',
    'model': '/home/user/models/sam3.1_multiplex.pt',
})

sam3 = UltralyticsModel(predictor, text=['person', 'car'])
df, file, true_frames = sam3.video2subtask('project/people.mp4')
```

Дальше ноутбук переводит запросы в короткие метки через
[`LabelsConvertor`](modules/labels.md), превращает сегменты в прямоугольники,
отбрасывает короткие треки и выгружает результат в CVAT.

## 🧭 Общие правила сценариев

- [`dir2unlabeled_tasks`](modules/cvat/backups.md#создать-задачу-без-разметки)
  принимает файл, папку или список путей. Видео становится отдельной задачей,
  изображения группируются по папкам.
- [`CVATSRV`](modules/cvat_srv/README.md) спрашивает адрес сервера, логин и
  пароль при создании.
- `Detection.ipynb` создаёт проект, если его нет, и проверяет, что все нужные
  метки в нём присутствуют.
- `Segmentation.ipynb` для локального файла пишет в уже существующий проект;
  для задачи CVAT он обновляет разметку этой задачи.
- Долгие операции обёрнуты в `TimeIt`, а по завершении ключевых шагов
  раздаётся звуковой сигнал через `Beep` — оба в
  [утилитах ноутбука](modules/utils/notebook.md).

## ⚠️ Ограничения

- Ноутбуки рассчитаны на интерактивный запуск и не являются библиотечными
  модулями; переиспользуйте их код через соответствующие страницы модулей.
- SAM 3 работает и на CPU, но медленнее; SAM 2 и Grounding DINO тоже
  работают на CPU. Путь к SAM 2 задаётся через `SAM2(model_path=...)`, к
  SAM 3 — через `overrides['model']`; значения в ноутбуках — примеры, их нужно
  заменить.
- `Segmentation.ipynb` хранит кадры видео во временной папке; для длинных
  записей нужно много диска.
- `Segmentation.ipynb` при записи локального файла требует существующий проект
  CVAT со всеми нужными метками.
- `Detection.ipynb` не перезаписывает одноимённую задачу и выбрасывает
  `ValueError`.
- Функциональное поведение ноутбуков не покрыто автотестами;
  `tests/test_notebooks_format.py` проверяет только формат JSON. Проверяйте
  результат на коротком фрагменте перед запуском на всей записи.
