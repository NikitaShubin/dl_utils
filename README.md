# 🧠 dl_utils: Утилиты для глубокого обучения

Набор инструментов для задач технического зрения, работы с разметкой и
автоматизации процессов глубокого обучения. Репозиторий предназначен для
подключения в основной проект как подмодуль.

## 🚀 Быстрый старт

Подключите репозиторий как подмодуль основного проекта. В примерах ниже
папка подмодулей называется `3rdparty`; замените её на свою, если нужно:

```bash
git submodule add git@github.com:NikitaShubin/dl_utils.git 3rdparty/dl_utils
```

Добавьте корень `dl_utils` в `sys.path` или `PYTHONPATH`. В корне основного
проекта это выглядит так:

```python
import sys

sys.path.append('3rdparty/dl_utils')
```

Для ноутбука путь зависит от рабочей директории Jupyter: из папки
`notebooks/` это `../3rdparty/dl_utils`, из корня проекта —
`3rdparty/dl_utils`.

Для скрипта считайте путь от файла, а не от текущей директории — тогда он
работает из любой папки:

```python
# scripts/experiment.py
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.append(str(root / '3rdparty' / 'dl_utils'))
```

[`Template.ipynb`](Template.ipynb "Перейти к файлу") автоматизирует поиск:
ищет `3rdparty/dl_utils` вверх по дереву от текущей папки, поэтому работает
из корня проекта и из вложенных папок. Если папка подмодулей называется
иначе, поправьте путь в ячейке. Шаблон также выставляет переменные
окружения для CUDA, ONNX и Keras. Скопируйте его в рабочий ноутбук или
перенесите одну ячейку.

Проверьте, что модуль импортируется и читает видео. Для примера нужен любой
видеофайл; замените путь:

```python
from video_utils import ViRead

with ViRead('data/video.mp4', colorspace='rgb') as frames:
    print(next(frames).shape)
```

### 🐳 [Готовое окружение](docs/docker.md)

Все зависимости уже собраны в Docker-образе с GPU, JupyterLab и OpenCode.
Из корня `dl_utils` запустите:

```bash
docker/restart.sh
```

`restart.sh` пересобирает образ и открывает консоль от пользователя хоста.
Подробнее о запуске, входе и монтировании — в
[Docker-окружении](docs/docker.md).

## 🧩 Основные модули

### 🛠️ Утилиты общего назначения

- **[`utils.py`](docs/modules/utils/README.md "Перейти к документации")**:
  файлы, изображения и видео, параллельная обработка, сериализация, тайминг
  и диагностика
- **[`ipy_utils.py`](docs/modules/ipy_utils.md "Перейти к документации")**:
  виджеты и интерактив для
  [Jupyter](https://jupyter.org "Перейти на официальный сайт")
- **[`ollm_utils.py`](docs/modules/ollm_utils.md "Перейти к документации")**:
  клиенты
  [Ollama](https://ollama.com "Перейти на официальный сайт")-серверов

### 📷 Техническое зрение (CV)

- **[`cv_utils.py`](docs/modules/cv_utils.md "Перейти к документации")**:
  боксы, маски, NMS, геометрия и визуализация аннотаций
- **[`video_utils.py`](docs/modules/video_utils.md "Перейти к документации")**:
  чтение, обработка и сохранение видео, оптический поток
- **[`alb_utils.py`](docs/modules/alb_utils.md "Перейти к документации")**:
  аугментации на базе
  [Albumentations](https://albumentations.ai "Перейти на официальный сайт")
- **[`ul_utils.py`](docs/modules/ul_utils.md "Перейти к документации")**:
  инференс и трекинг
  [Ultralytics](https://www.ultralytics.com "Перейти на официальный сайт")
  YOLO
- **[`yolo.py`](docs/modules/yolo.md "Перейти к документации")**:
  экспорт задач и бекапов в YOLO-датасет
- **[`seg.py`](docs/modules/seg.md "Перейти к документации")**:
  фильтры масок и сегментационные датасеты
- **[`boxmot_utils.py`](docs/modules/boxmot_utils.md "Перейти к документации")**:
  трекеры
  [BoxMOT](https://github.com/mikel-brostrom/boxmot "Перейти к репозиторию")

### 🤖 Авторазметка

- **[`samal.py`](docs/modules/samal.md "Перейти к документации")**:
  автоматическая сегментация изображений с
  [SAM](https://github.com/facebookresearch/segment-anything "Перейти к репозиторию")
- **[`sam2al.py`](docs/modules/sam2al.md "Перейти к документации")**:
  интерактивная сегментация видео с
  [SAM 2](https://github.com/facebookresearch/sam2 "Перейти к репозиторию")
- **[`sam3al.py`](docs/modules/sam3al.md "Перейти к документации")**:
  загрузка весов SAM 3.1
- **[`gdinoal.py`](docs/modules/gdinoal.md "Перейти к документации")**:
  открытая детекция по текстовым запросам с
  [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO "Репозиторий")

### 🖍️ Работа с CVAT

- **[`cvat.py`](docs/modules/cvat/README.md "Перейти к документации")**:
  набор утилит для оффлайн-работы с
  [CVAT](https://www.cvat.ai "Перейти на официальный сайт")-данными
- **[`cvat_srv.py`](docs/modules/cvat_srv/README.md "Перейти к документации")**:
  набор утилит для онлайн-работы с серверами
  [CVAT](https://docs.cvat.ai/docs/api_sdk/sdk/ "Перейти к документации SDK")
  (API-клиент)
- **[`labels.py`](docs/modules/labels.md "Перейти к документации")**:
  метки и суперметки из Excel, CSV и TSV; шаблоны
  [меток](labels_template.xlsx "Скачать шаблон") и
  [суперметок](superlabels_template.xlsx "Скачать шаблон")

### 🎓 Глубокое обучение

- **[`pt_utils.py`](docs/modules/pt_utils.md "Перейти к документации")**:
  устройство, датасет и слои
  [PyTorch](https://pytorch.org "Перейти на официальный сайт")
- **[`keras_utils.py`](docs/modules/keras_utils/README.md "Перейти к документации")**:
  модели, слои, метрики и колбеки
  [Keras](https://keras.io "Перейти на официальный сайт")
- **[`tf_utils.py`](docs/modules/tf_utils.md "Перейти к документации")**:
  инициализация
  [TensorFlow](https://www.tensorflow.org "Перейти на официальный сайт")
  и `tf.data`-конвейеры
- **[`tfmot_utils.py`](docs/modules/tfmot_utils.md "Перейти к документации")**:
  квантизация и прунинг TensorFlow с помощью
  [tfmot](https://www.tensorflow.org/model_optimization "Перейти к документации")
- **[`ml_utils.py`](docs/modules/ml_utils.md "Перейти к документации")**:
  общие ML-функции: метрики и обработка данных
- **[`onnx_utils.py`](docs/modules/onnx_utils.md "Перейти к документации")**:
  конвертация, квантизация и инференс
  [ONNX](https://onnx.ai "Перейти на официальный сайт")-моделей

<!-- markdownlint-disable MD033 -->
<details>
<summary>🕸 Зависимости модулей</summary>

Граф — транзитивная редукция: нарисованное ребро `A → B` означает, что `A`
импортирует `B`, но часть прямых импортов не рисуется, если до `B` есть
более длинный путь. Сплошная стрелка — импорт верхнего уровня, пунктирная —
импорт внутри условия или функции. Уровни зависимостей идут справа налево:
слева базовые модули, справа прикладные.

Чтобы забрать один модуль, возьмите его и все модули, достижимые по стрелкам
транзитивно. Например, для `seg.py` нужны `cvat.py`, `cv_utils.py`,
`video_utils.py` и `utils.py`.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "curve": "basis"}}}%%
%%{init: {"elk": {"lineHops": false}}}%%
graph RL
    node_0[utils];
    node_1[pt_utils];
    node_2[ml_utils];
    node_3[cv_utils];
    node_4[video_utils];
    node_5[alb_utils];
    node_6[keras_utils];
    node_7[labels];
    node_8[ollm_utils];
    node_9[sam3al];
    node_10[cvat];
    node_11[boxmot_utils];
    node_12[onnx_utils];
    node_13[tf_utils];
    node_14[tfmot_utils];
    node_15[seg];
    node_16[cvat_srv];
    node_17[gdinoal];
    node_18[ipy_utils];
    node_19[samal];
    node_20[ul_utils];
    node_21[yolo];
    node_22[sam2al];

    %% A --> B: модуль A использует модуль B
    node_10 --> node_3;
    node_10 --> node_4;
    node_2 --> node_0;
    node_3 --> node_0;
    node_4 --> node_0;
    node_5 --> node_0;
    node_6 --> node_0;
    node_15 --> node_10;
    node_11 --> node_3;
    node_16 --> node_10;
    node_17 --> node_10;
    node_17 --> node_1;
    node_17 --> node_2;
    node_18 --> node_10;
    node_7 --> node_0;
    node_8 --> node_0;
    node_12 --> node_2;
    node_22 --> node_1;
    node_22 --> node_2;
    node_9 --> node_0;
    node_19 --> node_10;
    node_19 --> node_1;
    node_19 --> node_2;
    node_13 --> node_5;
    node_14 --> node_6;
    node_20 --> node_10;
    node_21 --> node_10;
    node_21 --> node_2;
    node_22 --> node_15;
```

Граф отражает фактические импорты; как его обновить — в разделе
[«Граф зависимостей»](docs/development.md#-граф-зависимостей).

```python
from utils import draw_repo_dependency_graph

draw_repo_dependency_graph()
```

Функция записывает `dependency_graph.mmd`; его содержимое переносится в этот
блок.

</details>
<!-- markdownlint-enable MD033 -->

## `>_` Bash-скрипты

- **[`rerun.sh`](rerun.sh "Перейти к файлу")**: перезапуск команды при
  завершении с ошибкой
- **[`show.sh`](show.sh "Перейти к файлу")**: вывод последних строк лог-файлов
  в реальном времени
- **[`split-video.sh`](split-video.sh "Перейти к файлу")**: разделение медиа
  на фрагменты по размеру
- **[`repo2context.sh`](repo2context.sh "Перейти к файлу")**: сборка контекста
  для LLM из заданной папки с текстовыми файлами
- **[`check-py.sh`](docs/check-py.md "Перейти к документации")**: проверка
  качества Python-кода любого проекта (`pytest` с покрытием,
  `ruff format`/`check` и `mypy`); по умолчанию `check-py.sh` берёт правила
  из `dl_utils`, `-p` — из проекта
- **[`check-infra.sh`](docs/check-infra.md "Перейти к документации")**: линтинг
  инфраструктурных файлов любого проекта: docker-compose (`dclint`),
  `Dockerfile`/`*.Dockerfile` (`hadolint`), shell-скрипты (`shellcheck`),
  Markdown (`markdownlint`); `-p` включает правила проекта
- **[`check.sh`](docs/check.md "Перейти к документации")**: комбинированная
  проверка (`check-py.sh` + `check-infra.sh`); `check.sh` передаёт аргументы
  обоим скриптам

---

## ✨ [Предразметка (PreAnnotation)](docs/preannotation.md)

Ноутбуки `PreAnnotation/Detection.ipynb` и
`PreAnnotation/Segmentation.ipynb` автоматически размечают фото и видео и
выгружают результат в CVAT. Запуск, компоненты образа и сценарии описаны в
[руководстве](docs/preannotation.md).

## 📚 Документация

- [Правила документации](docs/documentation.md): как писать и обновлять
  страницы
- [Идеология репозитория](docs/about.md): устройство модулей и принципы
  расширения
- [Добавление модуля](docs/development.md): стиль кода, проверки и граф
  зависимостей
- [Проверки](docs/check-common.md): цели, режимы, флаги и коды возврата
  чекеров
- [DocAtlas](docs/docatlas.md): просмотр Markdown-документации в браузере,
  поиск, диагностика и API
- [Docker-окружение](docs/docker.md): запуск контейнера, вход и переменные
  окружения
- [Предразметка](docs/preannotation.md): сценарии Detection и Segmentation

## ❓ FAQ

- Почему не `pip`-пакет? — [Идеология
  репозитория](docs/about.md#-почему-не-pip-пакет).
- Почему нет `requirements.txt`? — [Идеология
  репозитория](docs/about.md#-почему-нет-requirementstxt).
- Как взять только один модуль? — Смотрите [граф зависимостей](#-основные-модули).

Страницы модулей перечислены выше; этот файл — единственная точка входа.

---

Автор: **[Никита Шубин](https://github.com/NikitaShubin/CurriculumVitae)**

Лицензия: [MIT](LICENSE)
