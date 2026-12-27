# 📓 ipy_utils.py — интерактив в Jupyter

Ссылки на файлы, виджеты и интерактивная сегментация прямо в ноутбуке.

**Зависимости:** `ipywidgets`, `numpy`, `matplotlib`, `mpl-point-clicker`,
`mpl-interactions`, `IPython`, [`cv_utils.py`](cv_utils.md),
[`cvat.py`](cvat/README.md), [`utils.py`](utils/README.md).

## 🚀 Примеры

Для первого примера замените `results/preview.mp4` на доступный видеофайл.

```python
# Показать видео из папки проекта
from ipy_utils import show_video

show_video('results/preview.mp4', size=(480, 854))
```

```python
# Прочитать значение чекбокса
from ipy_utils import IPYCheckbox

fit_segments = IPYCheckbox(description='Подгонять контуры')
fit_segments.show()
print(fit_segments.value.val)
```

```python
# Открыть интерактивную сегментацию по изображению
import numpy as np
from ipy_utils import IPYInteractiveSegmentation

image = np.zeros((240, 320, 3), dtype=np.uint8)
image[40:200, 60:260] = (80, 160, 255)
viewer = IPYInteractiveSegmentation(img=image)
```

```python
# Дать ссылку на скачивание файла
from pathlib import Path
from ipy_utils import path2link

preview = Path('preview.txt')
preview.write_text('готово', encoding='utf-8')
path2link(preview, 'Скачать превью')
```

## 👁️ Медиа

`show_video(file, clear=True, size=None)` возвращает объект `Video` с
`embed=False`. `size` задаёт `(высота, ширина)`, одно число — высоту; `None`
оставляет исходный размер, неподдерживаемый формат `size` вызывает
`ValueError`. При `clear=True` (по умолчанию) предыдущий вывод ячейки
очищается. Формат не проверяется, но локальный файл должен существовать:
иначе `Video` бросает `ValueError`. Адрес `http(s)` передаётся в плеер как
есть.

```python
from ipy_utils import show_video

show_video('results/preview.mp4', clear=False, size=480)
```

## 🖌️ Интерактивная сегментация

`IPYInteractiveSegmentation(img=None, points2masks=None,
init_msk_points=[], init_box_points=[], init_pos_points=[],
init_neg_points=[])` рисует виджет поверх изображения. Если передать `img`,
конструктор сразу вызывает `show(img)`; иначе вызовите `show(img)` сами.

`points2masks(msk_points, box_points, pos_points, neg_points)` получает
подсказки как массивы NumPy и возвращает список масок. Метод вызывается при
каждом изменении, и маски сразу рисуются поверх изображения; тяжёлая модель
замедляет реакцию виджета. Начальные подсказки можно передать через
`init_*`; после первого показа они очищаются. `clear()` сбрасывает все
подсказки.

Для примера нужны видеофайл и веса SAM 2. Отсутствующий файл весов
скачивается через `modelscope`, поэтому нужны установленный пакет и сеть.
Иначе подготовьте веса заранее. Замените `data/video.mp4` на свой файл.

```python
from ipy_utils import IPYInteractiveSegmentation
from sam2al import SAM2

sam2 = SAM2('sam2.1_hiera_tiny.pt')
sam2.load_video('data/video.mp4')
sam2.go_to(frame=120, obj_id='new', label='person')
viewer = IPYInteractiveSegmentation(**sam2.init_ipis_kwargs())
```

`sam2` — модель из [sam2al](sam2al.md). `init_ipis_kwargs()` передаёт
текущий кадр, уже поставленные подсказки и метод `points2masks`; конструктор
сразу рисует виджет, потому что `img` входит в словарь. Без видео и весов
запускайте виджет с обычным изображением, как в разделе примеров.

## 🕹️ Виджеты

### Чекбокс

`IPYCheckbox(value=False, description=' ', setter=None)` показывает чекбокс.
Без своего `setter` значение хранится в `IPYCheckbox.value` — объекте
`Bool` с полем `val`; его можно читать в другой ячейке. Если передан
`setter`, колбек получает новое значение, а `IPYCheckbox.value` не
создаётся. `Bool` поддерживает `setter`/`getter` и приведение к `bool`. Не
сравнивайте сам виджет с `True`.

```python
from ipy_utils import IPYCheckbox

def on_fit(checked):
    print(f'Подгонка контуров: {checked}')

fit_segments = IPYCheckbox(description='Подгонять контуры', setter=on_fit)
fit_segments.show()
```

### Кнопка

`IPYButton(description=' ', action=None, use_cls=True)` вызывает `action` по
нажатию. При `use_cls=True` вывод кнопки (`Output`) очищается перед вызовом;
передайте `False`, чтобы сохранить предыдущий вывод.

```python
from ipy_utils import IPYButton

def run_preview():
    print('Превью строится...')

button = IPYButton('Построить превью', action=run_preview)
button.show()
```

### Радиокнопки

`IPYRadioButtons(options, description=' ', setter=None)` выводит список
вариантов. С `setter` выбранное значение сразу передаётся в колбек.

```python
from ipy_utils import IPYRadioButtons

def select_mode(mode):
    print(f'Выбран режим: {mode}')

mode = IPYRadioButtons(
    ['preannotation', 'preview'],
    description='Режим',
    setter=select_mode,
)
mode.show()
```

## 🔗 Ссылки и вывод

`path2link(path, link_file_name=None)` проверяет существование файла и
возвращает HTML-ссылку вида `/files/<абсолютный путь>`. Без второго
аргумента текстом ссылки становится имя файла. Ссылка рассчитана на
JupyterLab; отсутствующий файл даёт `FileNotFoundError`.

`concat(*cell_outs, sep='border-top: 1px solid #ccc; margin: 8px 0;')`
объединяет элементы вывода в один HTML-блок и вставляет между ними
разделитель. `sep=None` отключает линию.

```python
from IPython.display import HTML
from ipy_utils import concat

concat(HTML('<b>Кадр 1</b>'), HTML('<b>Кадр 2</b>'))
```

`cls()` очищает вывод текущей ячейки через `clear_output(wait=True)`.

```python
from ipy_utils import cls

print('Промежуточный вывод')
cls()
```

## ⚠️ Ограничения

- `IPYInteractiveSegmentation` требует `ipympl` и интерактивный бэкенд
  `matplotlib`; в обычном скрипте `get_ipython()` возвращает `None`, и
  конструктор с `img` завершится `AttributeError`.
- `show_video` не копирует файл: путь должен быть доступен процессу
  Jupyter.
- `concat` возвращает HTML-объект; чтобы показать его после присваивания,
  вызовите `display(...)`.
