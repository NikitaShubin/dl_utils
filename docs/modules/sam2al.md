# 🎬 sam2al.py — SAM 2 для видео

Интерактивная и автоматическая сегментация видео: подсказки на опорных кадрах,
распространение масок по треку и выгрузка результата в CVAT.

**Зависимости:** `sam2`, `torch`, `numpy`, `opencv-python`, `pandas`, `tqdm`,
`modelscope` (для скачивания); файлы [`cvat.py`](cvat/README.md),
[`seg.py`](seg.md), [`pt_utils.py`](pt_utils.md),
[`video_utils.py`](video_utils.md), [`ml_utils.py`](ml_utils.md),
[`utils.py`](utils/README.md).

## 🚀 Примеры

Замените `data/video.mp4` своим видео. Создайте папку `prompts/` или не
передавайте `prompts_file`: тогда TSV появится рядом с видео. Модель
`sam2.1_hiera_large.pt` при стандартном имени скачается в `~/models`.

```python
# Загрузить видео и создать объект
from sam2al import SAM2

sam2 = SAM2(model_path='sam2.1_hiera_large.pt', half=False)
sam2.load_video('data/video.mp4', prompts_file='prompts/Project 1.tsv')
sam2.go_to(frame=120, obj_id='new', label='car')
```

```python
# Собрать CVAT-подзадачу по видео
from sam2al import SAM2

sam2 = SAM2(model_path='sam2.1_hiera_large.pt', half=False)
sam2.load_video('data/video.mp4')
df, file, true_frames = sam2.build_subtask(fit_segments=True)
```

## ⚙️ Модель и видео

### Установить модель

В Docker-образах `dl_utils` и `PreAnnotation` пакет `sam2`, декодер `decord` и
веса уже установлены. Вне Docker:

```bash
pip install sam2 decord modelscope
```

После установки скопируйте конфиги SAM 2.1 в корень пакета и подготовьте веса:

```bash
python sam2al.py
```

Без этого `config='auto'` не найдёт `sam2.1_hiera_l.yaml`: в `sam2 1.1.0`
он лежит в `sam2/configs/sam2.1/`. `modelscope` нужен только для
автоматической загрузки весов. Без него подготовьте файл модели заранее.

Стандартное имя без папки ищется в `~/models`, если такого файла нет в
текущей папке; готовый файл по указанному пути используется напрямую:

```python
from sam2al import SAM2

sam2 = SAM2(model_path='sam2.1_hiera_large.pt', half=False)
```

Готовый файл в другом месте используется напрямую:

```python
from sam2al import SAM2

sam2 = SAM2(model_path='/data/models/sam2.1_hiera_large.pt')
```

Поддерживаются `sam2.1_hiera_tiny.pt`, `sam2.1_hiera_small.pt`,
`sam2.1_hiera_base_plus.pt` и `sam2.1_hiera_large.pt`.
`config='auto'` подбирает YAML по имени модели, `device='auto'` — доступное
устройство. Для `sam2.1_hq_hiera_large.pt` автоматическое скачивание не
настроено. `config='auto'` работает, только если в установленном `sam2` есть
`sam2.1_hq_hiera_l.yaml` (например, из SAM-HQ); в официальном пакете его нет —
укажите путь к конфигу явно или установите SAM-HQ. Для файла с другим именем
укажите `config` явно: при `config='auto'` неизвестное имя даёт `KeyError`.
`half=True` включает `bfloat16` и ускоряет работу на подходящей GPU.

### Загрузить видео

```python
from sam2al import SAM2

sam2 = SAM2(half=False)
sam2.load_video(
    'data/video.mp4',
    prompts_file='prompts/Project 1.tsv',
    offload_video_to_cpu=True,
)
```

Если `prompts_file` не указан, функция создаёт файл подсказок рядом с видео с
тем же именем и расширением `.tsv`. Если передать существующую папку, функция
соберёт имя файла из имени видео. Родительскую папку для TSV создайте заранее:
[`df_save`](cvat/dataframes.md#сохранить-и-загрузить) не создаёт её сам.
Подсказки сохраняются автоматически, поэтому разметку можно прервать и
продолжить.

## 💡 Подсказки

### Поставить подсказки

```python
import numpy as np

from sam2al import SAM2

sam2 = SAM2(model_path='sam2.1_hiera_large.pt', half=False)
sam2.load_video('data/video.mp4')
sam2.go_to(frame=120, obj_id='new', label='car')
sam2.points2masks(
    msk_points=np.zeros((0, 2)),
    box_points=np.array([[100, 200, 300, 400]]),
    pos_points=np.array([[150, 250]]),
    neg_points=np.array([[170, 270]]),
)
```

[`IPYInteractiveSegmentation`](ipy_utils.md) вызывает `points2masks` при
кликах. Вручную её используют для сценариев без виджета. Аргументы
должны быть numpy-массивами, а не списками: внутри вызывается `.flatten()`.

- `msk_points` — контур `(N, 2)`, который заливается в маску;
- `box_points` — один прямоугольник `(1, 4)` или две точки `(2, 2)`;
- `pos_points`, `neg_points` — точки `(N, 2)` включения и исключения.

Пустой массив означает, что подсказка этого типа не используется. Если задан
`msk_points`, SAM2 использует маску и игнорирует остальные подсказки в этом
вызове. Координаты — в пикселях исходного кадра. `go_to(obj_id='last')`
выбирает трек с наибольшим `obj_id`. `set_label` меняет текущее значение
метки: оно применится к треку при следующем `points2masks`, но само по себе
сохранённые строки не переименовывает.

## 🧱 Разметка видео

### Собрать разметку

```python
from sam2al import SAM2

sam2 = SAM2(model_path='sam2.1_hiera_large.pt', half=False)
sam2.load_video('data/video.mp4')
df, file, true_frames = sam2.build_subtask(fit_segments=False)
```

`fit_segments=True` подгоняет контуры соседних объектов встык и убирает
наложения; используется [`fit_segments_in_df`](seg.md). Готовый общий
датафрейм кешируется только в этом режиме: ключ — хеш подсказок. Если
подсказки, метки или группы не менялись, повторный вызов не запускает
трекинг. При `fit_segments=False` общий кеш не используется, но кеш отдельных
треков в `build_obj_df` продолжает работать; контуры собираются без подгонки
через `task_fuse_multipoly`.

`export2cvat` вызывает `build_subtask` сам, поэтому отдельный вызов нужен,
только если вы хотите проверить или сохранить датафрейм до экспорта.

Возвращается подзадача в формате CVAT `(df, file, true_frames)`: датафрейм
разметки, путь к видео и словарь соответствия кадров. Формат описан в
[cvat: датафрейм](cvat/dataframes.md).

### Превью

```python
from sam2al import SAM2

sam2 = SAM2(model_path='sam2.1_hiera_large.pt', half=False)
sam2.load_video('data/video.mp4')
sam2.render_preview('results/Project 1 preview.mp4', fps=3)
```

`render_preview` собирает видео из кадров с разметкой. Параметр `fps` задаёт
частоту кадров в готовом файле.

### Выгрузить в CVAT

```python
from cvat_srv import CVATSRV
from sam2al import SAM2

sam2 = SAM2(model_path='sam2.1_hiera_large.pt', half=False)
sam2.load_video('data/video.mp4')

srv = CVATSRV(host='http://localhost:8080', username='admin', password='admin')
if 'Project 1' not in srv:
    srv.new('Project 1', labels=['person', 'car'])
project = srv['Project 1']

url = sam2.export2cvat(project, fit_segments=True)
print(url)
```

`export2cvat` не создаёт проект и не добавляет в него метки. Проект должен уже
содержать все метки, которые встречаются в подсказках; иначе CVAT отклонит
создание задачи.

При создании проекта через `srv.new(..., labels=[...])`
строковые метки получают тип `any`, который принимает полигоны; если проект
использует ограниченный тип, разрешите `polygon` ([метки](cvat/labels.md)).

Имя задачи строится как `<имя проекта>_<имя видео без расширения>`. Для
проекта `Project 1` и видео `people.mp4` получится `Project 1_people`. Если
задача с таким именем уже есть, её разметка заменяется целиком; если нет —
метод создаёт новую задачу с подмножеством `Train`. Метод возвращает URL
первого job. Саму задачу можно получить из проекта по имени:
`task = project['Project 1_people']`; у задачи может быть несколько job, они
доступны через `task.values()`.

Если нужно добавить разметку к существующей задаче, а не заменить её,
сложите старый и новый датафреймы через
[`concat_dfs`](cvat/dataframes.md#объединить-датафреймы) и отправьте XML через
[`task.set_annotations`](cvat_srv/remote.md) — так поступает
`Segmentation.ipynb`. Серверные объекты описаны в
[cvat_srv](cvat_srv/README.md), готовый сценарий — в
[предразметке](../preannotation.md).

### Сохранить XML

Создайте папку `results/` заранее или сохраните XML в текущую папку:
`subtask2xml` не создаёт родительский каталог.

```python
from sam2al import SAM2

sam2 = SAM2(model_path='sam2.1_hiera_large.pt', half=False)
sam2.load_video('data/video.mp4')
sam2.save2cvat_xml('results/annotation.xml', fit_segments=True)
```

XML можно импортировать в CVAT как разметку задачи через
`task.set_annotations`; формат описан в [бекапах](cvat/backups.md). В отличие
от `export2cvat`, этот способ не создаёт задачу и не загружает видео.

## ⚠️ Ограничения

- Модель скачивается через ModelScope в папку, где должен лежать файл; для
  стандартного имени без папки это `~/models`. Без `modelscope` скачать её
  нельзя. Если файла нет и имя не входит в список скачиваемых моделей,
  загрузка падает с `ValueError`.
- Для готового файла с именем вне списка скачиваемых моделей: HQ-модель
  `sam2.1_hq_hiera_large.pt` работает с `config='auto'` только при наличии
  `sam2.1_hq_hiera_l.yaml` (см. выше); для произвольного имени `auto` даёт
  `KeyError` — укажите `config` явно.
- `half=True` включает `bfloat16`; без поддержки на старых картах возможны
  ошибки.
- Подсказки хранятся в TSV и содержат номера кадров; длина видео не
  проверяется. При замене видео файл подсказок нужно удалить или указать
  новый; родительская папка TSV должна существовать.
- `points2masks` принимает только numpy-массивы; списки падают на
  `.flatten()`. `set_label` сам по себе не переименовывает сохранённый трек:
  новая метка применится при следующем `points2masks`.
- Один объект должен иметь один `obj_id`; разные объекты с одинаковым номером
  смешаются в один трек.
- `export2cvat` заменяет разметку одноимённой задачи целиком, а не добавляет
  новые объекты к старым.
- `load_video` сохраняет кадры JPEG-файлами во временной папке, а `init_state`
  загружает их на устройство предиктора. `offload_video_to_cpu=True` держит
  кадры в оперативной памяти, `offload_state_to_cpu=True` — состояние
  предиктора. Длинные видео требуют много диска и памяти.
- Сервер CVAT не входит в репозиторий: адрес и учётные данные нужно получить
  у администратора, а проект и метки создать заранее.
