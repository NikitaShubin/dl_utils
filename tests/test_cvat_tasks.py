"""Тесты cvat.py: бекапы, подзадачи, интерполяция и авторазметка.

Покрывают вторую половину модуля: разбор CVAT-бекапов, подзадачи,
интерполяцию, слияние контуров, авторазметку, превью и вспомогательные
операции над списками задач.
"""

from __future__ import annotations

# Заглушки намеренно повторяют интерфейсы внешних объектов и используют
# временные пути; неиспользуемые аргументы не влияют на проверки.
# ruff: noqa: ANN401, ARG001, ARG002, ARG004, ARG005, FBT002, PTH118, PTH119, PTH122, S108
import json
import os
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import pytest

import cvat

if TYPE_CHECKING:
    from collections.abc import Iterator

# ============================================================================
# Вспомогательные функции
# ============================================================================


SQUARE = [1.0, 1.0, 5.0, 1.0, 5.0, 5.0, 1.0, 5.0]
PTS_A = [0.0, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 10.0]
PTS_B = [2.0, 2.0, 12.0, 2.0, 12.0, 12.0, 2.0, 12.0]
MULTIPOLY = [
    10.0,
    10.0,
    10.0,
    13.0,
    14.0,
    13.0,
    14.0,
    10.0,
    14.0,
    10.0,
    2.0,
    2.0,
    2.0,
    4.0,
    4.0,
    4.0,
    4.0,
    2.0,
    4.0,
    2.0,
]
ROUGH_FUSED = [
    10.0,
    10.0,
    10.0,
    13.0,
    14.0,
    13.0,
    14.0,
    10.0,
    2.0,
    2.0,
    2.0,
    4.0,
    4.0,
    4.0,
    4.0,
    2.0,
]
SMART_FUSED = [
    10.0,
    10.0,
    10.0,
    13.0,
    14.0,
    13.0,
    14.0,
    10.0,
    10.0,
    10.0,
    4.0,
    4.0,
    4.0,
    2.0,
    2.0,
    2.0,
    2.0,
    4.0,
    4.0,
    4.0,
]


def square(x: float = 1.0, y: float = 1.0, size: float = 4.0) -> list[float]:
    """Возвращает точки квадрата в формате CVAT."""
    return [x, y, x + size, y, x + size, y + size, x, y + size]


def make_df(rows: list[dict] | None = None) -> pd.DataFrame:
    """Создаёт датафрейм разметки из словарей строк."""
    df = cvat.new_df()
    for row in rows or []:
        df = cvat.add_row2df(df, **row) if len(df) else cvat.add_row2df(**row)
    return df


def polygon_row(**kwargs: Any) -> dict:
    """Строка с многоугольником и разумными значениями по умолчанию."""
    defaults = {
        'label': 'car',
        'frame': 0,
        'true_frame': 0,
        'type': 'polygon',
        'points': square(),
        'track_id': None,
        'source': 'manual',
    }
    return defaults | kwargs


def track_row(  # noqa: PLR0913
    *,
    frame: int,
    true_frame: int,
    points: list[float] | list[int],
    track_id: int | None = 1,
    type_: str = 'polygon',
    outside: bool = False,
    label: str = 'obj',
    group: int = 0,
) -> dict[str, object]:
    """Формирует строку трека или формы для add_row2df."""
    return {
        'track_id': track_id,
        'label': label,
        'frame': frame,
        'true_frame': true_frame,
        'type': type_,
        'points': points,
        'outside': outside,
        'group': group,
    }


def tag_row(
    *,
    frame: int,
    true_frame: int,
    label: str = 'tag',
    outside: bool = False,
) -> dict[str, object]:
    """Формирует строку тега для add_row2df."""
    return {
        'label': label,
        'frame': frame,
        'true_frame': true_frame,
        'type': 'tag',
        'outside': outside,
    }


def make_image(
    path: Path,
    width: int = 40,
    height: int = 30,
    color: tuple[int, int, int] = (10, 20, 30),
) -> str:
    """Записывает цветное изображение и возвращает путь строкой."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image: np.ndarray = np.zeros((height, width, 3), np.uint8)
    image[:] = color
    assert cv2.imwrite(str(path), image)
    return str(path)


def write_json(path: Path, obj: Any) -> None:
    """Пишет объект в JSON-файл в UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding='utf-8')


def _identity_masks(masks: list[cvat.Mask]) -> list[cvat.Mask]:
    """Возвращает список масок без изменений."""
    return masks


def _masks_to_uint8(masks: list[cvat.Mask]) -> list[cvat.Mask]:
    """Переводит bool-маски в uint8-изображения для векторизации."""
    return [cvat.Mask(mask.to_image(np.uint8), attribs=mask.attribs) for mask in masks]


def _clear_masks(masks: list[cvat.Mask]) -> list[cvat.Mask]:
    """Возвращает пустые uint8-маски в том же количестве."""
    return [
        cvat.Mask(
            np.zeros_like(mask.array, dtype=np.uint8),
            attribs=mask.attribs,
        )
        for mask in masks
    ]


def _drop_one_mask(masks: list[cvat.Mask]) -> list[cvat.Mask]:
    """Удаляет последнюю маску из списка."""
    return masks[:-1]


def _make_tiles_df(*rows: dict[str, object]) -> pd.DataFrame:
    """Создаёт датафрейм разметки из строк с параметрами по умолчанию."""
    df = cvat.new_df()
    for row in rows:
        df = cvat.add_row2df(df, **row)
    return df.reset_index(drop=True)


# Фейковые маски и кадры для точной проверки subtask_shapes2tracks:
_FRAME_OFFSET = 10
_COLUMN_INDICES = {
    'track_id': 0,
    'label': 1,
    'frame': 2,
    'true_frame': 3,
}
_BBOX_MARKER = 'project_video_annotations_bounding boxes_backup'


class _FakeMask:
    """Фейковая маска, подсчитывающая вызовы rectangle() и area()."""

    def __init__(self, frame: int, index: int) -> None:
        """Сохраняет номер кадра и индекс маски в кадре."""
        self.frame = frame
        self.index = index
        self.rectangle_calls = 0
        self.area_calls = 0

    def rectangle(self) -> tuple[int, int, int, int]:
        """Возвращает фиктивный обрамляющий прямоугольник."""
        self.rectangle_calls += 1
        return (0, 0, 1, 1)

    def area(self) -> int:
        """Возвращает фиктивную площадь маски."""
        self.area_calls += 1
        return 1


class _FakeMaskList(list[_FakeMask]):
    """Список масок кадра с сохранённым номером кадра."""

    def __init__(self, frame: int, masks: list[_FakeMask]) -> None:
        """Запоминает номер кадра вместе со списком масок."""
        super().__init__(masks)
        self.frame = frame


class _MaskFactory:
    """Подменяет df2masks и build_masks_IoU_matrix данными из таблицы."""

    def __init__(
        self,
        matrices: dict[tuple[int, int], list[list[float]]],
    ) -> None:
        """Сохраняет матрицы IoU и инициализирует журналы вызовов."""
        self.matrices = matrices
        self.calls: list[tuple[int, int, bool]] = []
        self.created_masks: list[_FakeMask] = []

    def df2masks(
        self,
        df: pd.DataFrame,
        imsize: tuple[int, int],
        saving_memory: bool = False,  # noqa: FBT001, FBT002
    ) -> _FakeMaskList:
        """Создаёт фейковые маски по числу строк поданного датафрейма."""
        frame = imsize[0] - _FRAME_OFFSET
        masks = [_FakeMask(frame, index) for index in range(len(df))]
        self.created_masks.extend(masks)
        self.calls.append((frame, len(df), saving_memory))
        return _FakeMaskList(frame, masks)

    def build_iou_matrix(
        self,
        masks1: _FakeMaskList,
        masks2: _FakeMaskList,
        *_args: object,
        **_kwargs: object,
    ) -> np.ndarray:
        """Возвращает заранее заданную матрицу IoU для пары кадров."""
        key = (masks1.frame, masks2.frame)
        return np.array(self.matrices[key], dtype=float)


class _FakeImage:
    """Фейковое изображение с размером, зависящим от номера кадра."""

    def __init__(self, frame: int) -> None:
        """Формирует shape для кадра с заданным номером."""
        self.shape = (_FRAME_OFFSET + frame, 20, 3)


class _FakeBuffer:
    """Подменяет ImReadBuffer без чтения файлов с диска."""

    def __init__(self) -> None:
        """Инициализирует журнал запрошенных кадров."""
        self.frames: list[int] = []

    def __enter__(self) -> Self:
        """Возвращает сам буфер как контекстный менеджер."""
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: object,
    ) -> None:
        """Ничего не делает при выходе из контекста."""

    def __call__(
        self,
        _file: object,
        frame: int = 0,
        _save2file: object = None,
    ) -> _FakeImage:
        """Запоминает запрошенный кадр и возвращает фейковое изображение."""
        self.frames.append(frame)
        return _FakeImage(frame)


def _column_index(*args: object) -> int:
    """Возвращает индекс столбца по имени из последнего аргумента."""
    column = str(args[-1])
    return _COLUMN_INDICES[column]


@contextmanager
def _subtask_env(factory: _MaskFactory) -> Iterator[_FakeBuffer]:
    """Подменяет индексы столбцов, чтение кадров, маски и матрицы IoU."""
    buffer = _FakeBuffer()
    with (
        patch.object(cvat, 'get_column_ind', _column_index),
        patch.object(cvat, 'ImReadBuffer', lambda: buffer),
        patch.object(cvat, 'df2masks', factory.df2masks),
        patch.object(
            cvat,
            'build_masks_IoU_matrix',
            factory.build_iou_matrix,
        ),
    ):
        yield buffer


def _row(
    track_id: int | None,
    label: str,
    frame: int,
    true_frame: int,
    source: str = 'manual',
) -> pd.DataFrame:
    """Создаёт одну строку CVAT-датафрейма с прямоугольной формой."""
    return cvat.add_row2df(
        track_id=track_id,
        label=label,
        frame=frame,
        true_frame=true_frame,
        points=[1, 1, 5, 5],
        type='rectangle',
        source=source,
    )


def _make_shapes_df(rows: list[pd.DataFrame]) -> pd.DataFrame:
    """Собирает CVAT-датафрейм из готовых строк."""
    return pd.concat([cvat.new_df(), *rows])


def _subtask(file: object) -> tuple[pd.DataFrame, object, dict[int, int]]:
    """Создаёт минимальную подзадачу с указанным путём к файлу."""
    return (pd.DataFrame(), file, {})


def _task_with_frames(
    frames_count: int,
) -> list[tuple[object, object, dict[int, int]]]:
    """Создаёт задачу из одной подзадачи с заданным числом кадров."""
    true_frames = {index: index for index in range(frames_count)}
    return [(None, None, true_frames)]


# Фейковые видео, постпроцессоры и окружение для тестов превью:
class _FakeVideoGenerator:
    """Фейковый читатель видео, возвращающий однотонные кадры 24x24."""

    def __init__(self, file: object) -> None:
        """Сохраняет путь к файлу и список запрошенных индексов."""
        self.file = file
        self.requested_indices: list[int] = []

    def __getitem__(self, index: int) -> np.ndarray:
        """Возвращает синтетический BGR-кадр для запрошенного индекса."""
        self.requested_indices.append(index)
        return np.full((24, 24, 3), 30, dtype=np.uint8)


class _FakeViSave:
    """Фейковый контекстный писатель видео, хранящий кадры в памяти."""

    def __init__(self, path: str | Path, fps: float = 30.0) -> None:
        """Запоминает путь, fps и инициализирует буфер кадров."""
        self.path = path
        self.fps = fps
        self.frames: list[np.ndarray] = []
        self.entered = False
        self.exited = False

    def __enter__(self) -> Self:
        """Помечает вход в контекст и возвращает себя."""
        self.entered = True
        return self

    def __call__(self, frame: np.ndarray) -> None:
        """Сохраняет копию очередного записанного кадра."""
        self.frames.append(frame.copy())

    def __exit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        """Помечает выход из контекста."""
        self.exited = True


class _ResettablePostprocessor:
    """Постпроцессор, заменяющий кадр константой и поддерживающий reset."""

    def __init__(self) -> None:
        """Инициализирует счётчики вызовов и сбросов."""
        self.calls = 0
        self.resets = 0

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """Увеличивает счётчик и возвращает кадр, заполненный числом 77."""
        self.calls += 1
        return np.full_like(img, 77)

    def reset(self) -> None:
        """Увеличивает счётчик сбросов."""
        self.resets += 1


def _plain_postprocessor(img: np.ndarray) -> np.ndarray:
    """Копирует кадр, не имея метода reset."""
    return img.copy()


class _PreviewEnv:
    """Собирает записанные вызовы моков для тестов subtask2preview."""

    def __init__(self) -> None:
        """Инициализирует пустые списки вызовов."""
        self.videos: list[_FakeVideoGenerator] = []
        self.visaves: list[_FakeViSave] = []
        self.recomp_calls: list[tuple[object, object]] = []
        self.interp_calls: list[tuple[pd.DataFrame, dict[int, int]]] = []
        self.tqdm_calls: list[tuple[object, object]] = []


@pytest.fixture
def preview_env(monkeypatch: pytest.MonkeyPatch) -> _PreviewEnv:
    """Подменяет тяжёлые зависимости subtask2preview и собирает вызовы."""
    env = _PreviewEnv()

    def make_video(file: object) -> _FakeVideoGenerator:
        """Создаёт фейковый VideoGenerator и запоминает его."""
        video = _FakeVideoGenerator(file)
        env.videos.append(video)
        return video

    def make_visave(path: str | Path, fps: float = 30.0) -> _FakeViSave:
        """Создаёт фейковый ViSave и запоминает его."""
        visave = _FakeViSave(path, fps)
        env.visaves.append(visave)
        return visave

    def fake_interp(
        df: pd.DataFrame,
        true_frames: dict[int, int],
    ) -> pd.DataFrame:
        """Запоминает аргументы интерполяции и возвращает df без изменений."""
        env.interp_calls.append((df, true_frames))
        return df

    def fake_recomp(source: str | Path, target: str | Path) -> None:
        """Запоминает вызов пересжатия видео."""
        env.recomp_calls.append((source, target))

    def fake_tqdm(
        iterable: object,
        desc: object = None,
        disable: object = None,
    ) -> object:
        """Запоминает параметры прогресс-бара и возвращает итерируемое."""
        env.tqdm_calls.append((desc, disable))
        return iterable

    monkeypatch.setattr(cvat, 'VideoGenerator', make_video)
    monkeypatch.setattr(cvat, 'ViSave', make_visave)
    monkeypatch.setattr(cvat, 'interpolate_df', fake_interp)
    monkeypatch.setattr(cvat, 'recomp2mp4', fake_recomp)
    monkeypatch.setattr(cvat, 'tqdm', fake_tqdm)
    return env


class _Tasks2PreviewEnv:
    """Собирает аргументы mpmap и команды ffmpeg в tasks2preview."""

    def __init__(self) -> None:
        """Инициализирует поля пустыми значениями."""
        self.func: object = None
        self.subtasks: list[tuple[pd.DataFrame, object, dict[int, int]]] = []
        self.out_files: list[str] = []
        self.label2colors: list[object] = []
        self.alphas: list[float] = []
        self.fpss: list[float] = []
        self.postprocessors: list[object] = []
        self.recompress_flags: list[bool] = []
        self.desc: object = None
        self.kwargs: dict[str, object] = {}
        self.commands: list[str] = []
        self.list_contents: list[str] = []


@pytest.fixture
def tasks_env(monkeypatch: pytest.MonkeyPatch) -> _Tasks2PreviewEnv:
    """Подменяет mpmap и os.system в tasks2preview, создавая фрагменты."""
    env = _Tasks2PreviewEnv()

    def fake_mpmap(  # noqa: PLR0913, PLR0917 - сигнатура повторяет вызов mpmap
        func: object,
        subtasks: list[tuple[pd.DataFrame, object, dict[int, int]]],
        out_files: list[str],
        label2colors: list[object],
        alphas: list[float],
        fpss: list[float],
        postprocessors: list[object],
        recompress_flags: list[bool],
        desc: object = None,
        **kwargs: object,
    ) -> list[object]:
        """Запоминает аргументы и создаёт файлы-фрагменты видео."""
        env.func = func
        env.subtasks = subtasks
        env.out_files = out_files
        env.label2colors = label2colors
        env.alphas = alphas
        env.fpss = fpss
        env.postprocessors = postprocessors
        env.recompress_flags = recompress_flags
        env.desc = desc
        env.kwargs = kwargs
        for out_file in out_files:
            Path(out_file).write_text('fragment', encoding='utf-8')
        return []

    def fake_system(command: str) -> int:
        """Запоминает команду и читает файл-список на момент вызова."""
        env.commands.append(command)
        marker = '-i "'
        start = command.index(marker) + len(marker)
        end = command.index('"', start)
        list_path = Path(command[start:end])
        env.list_contents.append(list_path.read_text(encoding='utf-8'))
        return 0

    monkeypatch.setattr(cvat, 'mpmap', fake_mpmap)
    monkeypatch.setattr(cvat.os, 'system', fake_system)
    return env


def make_backup_task(  # noqa: PLR0913
    task_dir: Path,
    *,
    name: str = 'task1',
    subset: str = 'Train',
    status: str = 'completed',
    start: int = 0,
    stop: int = 2,
    deleted_frames: list[int] | None = None,
    annotations: list[dict] | None = None,
    jobs: list[dict] | None = None,
    image_names: tuple[str, ...] = ('000001.png',),
    manifest: bool = False,
) -> Path:
    """Создаёт минимальную папку задачи CVAT-бекапа."""
    data_dir = task_dir / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)
    for image_name in image_names:
        make_image(data_dir / image_name)

    if manifest:
        lines = []
        for image_name in image_names:
            stem, extension = os.path.splitext(image_name)
            lines.append(json.dumps({'name': stem, 'extension': extension}))
        (data_dir / 'manifest.jsonl').write_text(
            '\n'.join(lines) + '\n',
            encoding='utf-8',
        )

    if jobs is None:
        jobs = [{'start_frame': start, 'stop_frame': stop}]
    if annotations is None:
        annotations = [
            {
                'tags': [],
                'shapes': [polygon_row(frame=start, true_frame=start)],
                'tracks': [],
            },
        ]

    write_json(
        task_dir / 'task.json',
        {
            'name': name,
            'subset': subset,
            'status': status,
            'jobs': jobs,
            'data': {
                'start_frame': start,
                'stop_frame': stop,
                'frame_filter': 'filter=1',
                'deleted_frames': deleted_frames or [],
            },
        },
    )
    write_json(task_dir / 'annotations.json', annotations)
    return task_dir


@pytest.fixture
def task_file(tmp_path: Path) -> Path:
    """Создаёт временную задачу CVAT и возвращает путь к файлу в data."""
    task_root = tmp_path / 'myproj' / 'task'
    data_dir = task_root / 'data'
    data_dir.mkdir(parents=True)
    write_json(
        task_root / 'task.json',
        {'name': 'Task X', 'subset': 'train', 'status': 'done'},
    )
    return data_dir / 'img.jpg'


@pytest.fixture(autouse=True)
def synchronous_mpmap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Выполняет mpmap последовательно и убирает статусбары tqdm."""

    def fake_mpmap(
        func: Any,
        *args: Any,
        num_procs: Any = 0,
        batch_size: Any = 1,
        desc: Any = None,
    ) -> Any:
        if not args:
            msg = 'Нужен хотя бы один список аргументов!'
            raise ValueError(msg)
        return [func(*values) for values in zip(*args, strict=False)]

    monkeypatch.setattr(cvat, 'mpmap', fake_mpmap)
    monkeypatch.setattr(cvat, 'tqdm', lambda iterable, *args, **kwargs: iterable)


# ============================================================================
# Разбор CVAT-бекапов
# ============================================================================


class TestCvatBackupParsing:
    """Чтение task.json, annotations.json и связанных файлов."""

    def test_task_dir2task_manifest_tags_shapes_tracks(self, tmp_path: Path) -> None:
        """Манифест, теги, формы и треки попадают в подзадачу."""
        task_dir = make_backup_task(
            tmp_path / 'dataset' / 'task1',
            manifest=True,
            annotations=[
                {
                    'tags': [{'frame': 1, 'label': 'scene-tag', 'attributes': []}],
                    'shapes': [polygon_row(frame=0, label='car')],
                    'tracks': [
                        {
                            'label': 'bus',
                            'frame': 0,
                            'attributes': [],
                            'shapes': [
                                polygon_row(
                                    frame=0,
                                    label='bus',
                                    type='rectangle',
                                    points=[1.0, 1.0, 5.0, 5.0],
                                ),
                                polygon_row(
                                    frame=2,
                                    label='bus',
                                    type='rectangle',
                                    points=[2.0, 2.0, 6.0, 6.0],
                                ),
                            ],
                        },
                    ],
                },
            ],
        )

        task, meta = cvat.cvat_backup_task_dir2task(
            str(task_dir),
            also_return_meta=True,
        )

        assert meta['name'] == 'task1'
        assert len(task) == 1
        df, file, true_frames = task[0]
        assert file == str(task_dir / 'data' / '000001.png')
        assert true_frames == {0: 0, 1: 1, 2: 2}
        assert {'tag', 'polygon', 'rectangle'} <= set(df['type'])
        assert set(df.loc[df['type'] == 'tag', 'label']) == {'scene-tag'}
        assert set(df.loc[df['type'] == 'rectangle', 'label']) == {'bus'}

    def test_task_dir2task_deleted_frames(self, tmp_path: Path) -> None:
        """Удалённые кадры выбрасываются из разметки и словаря кадров."""
        task_dir = make_backup_task(
            tmp_path / 'task1',
            deleted_frames=[1, 5],
            annotations=[
                {
                    'tags': [],
                    'shapes': [],
                    'tracks': [
                        {
                            'label': 'car',
                            'frame': 0,
                            'attributes': [],
                            'shapes': [
                                polygon_row(
                                    frame=frame,
                                    track_id=0,
                                    type='rectangle',
                                    points=[1.0, 1.0, 5.0, 5.0],
                                )
                                for frame in range(3)
                            ],
                        },
                    ],
                },
            ],
        )

        df, _, true_frames = cvat.cvat_backup_task_dir2task(str(task_dir))[0]
        assert 1 not in set(df['frame'])
        assert true_frames == {0: 0, 2: 2}

    def test_task_dir2task_keeps_deleted_frames_if_disabled(
        self,
        tmp_path: Path,
    ) -> None:
        """При hide_deleted_frames=False разметка удалённых кадров остаётся."""
        task_dir = make_backup_task(
            tmp_path / 'task1',
            deleted_frames=[1],
            annotations=[
                {
                    'tags': [],
                    'shapes': [polygon_row(frame=1)],
                    'tracks': [],
                },
            ],
        )

        df, _, true_frames = cvat.cvat_backup_task_dir2task(
            str(task_dir),
            hide_deleted_frames=False,
        )[0]
        assert set(df['frame']) == {1}
        assert true_frames == {0: 0, 1: 1, 2: 2}

    def test_task_dir2task_without_manifest_and_multiple_files(
        self,
        tmp_path: Path,
    ) -> None:
        """Без манифеста берутся все изображения папки data."""
        task_dir = make_backup_task(
            tmp_path / 'task1',
            image_names=('b.png', 'a.png'),
            annotations=[{'tags': [], 'shapes': [], 'tracks': []}],
        )

        df, file, true_frames = cvat.cvat_backup_task_dir2task(str(task_dir))[0]
        assert isinstance(file, list)
        assert [os.path.basename(path) for path in file] == ['a.png', 'b.png']
        assert len(df) == 0
        assert true_frames == {0: 0, 1: 1, 2: 2}

    def test_task_dir2task_relative_path(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Относительный путь задачи не дублируется в пути к файлу."""
        make_backup_task(tmp_path / 'task1', image_names=('000001.png',))
        monkeypatch.chdir(tmp_path)
        _, file, _ = cvat.cvat_backup_task_dir2task('task1')[0]
        assert file == os.path.join('task1', 'data', '000001.png')

    def test_task_dir2task_skips_non_directory(self, tmp_path: Path) -> None:
        """Для не-папки возвращается None."""
        file = tmp_path / 'file.txt'
        file.write_text('x', encoding='utf-8')
        assert cvat.cvat_backup_task_dir2task(str(file)) is None

    def test_backups2raw_tasks(self, tmp_path: Path) -> None:
        """Собирает задачи из всех подпапок и выбрасывает пустые."""
        dataset = tmp_path / 'dataset'
        make_backup_task(dataset / 'task1')
        make_backup_task(
            dataset / 'task2',
            annotations=[{'tags': [], 'shapes': [], 'tracks': []}],
        )
        (dataset / 'not_a_task.txt').write_text('x', encoding='utf-8')
        (tmp_path / 'file.txt').write_text('x', encoding='utf-8')

        tasks = cvat.cvat_backups2raw_tasks(str(tmp_path))
        assert len(tasks) == 2
        assert all(task and len(task) == 1 for task in tasks)

    def test_get_related_files_dict_and_manifest(self, tmp_path: Path) -> None:
        """Связанные изображения возвращаются словарём и манифестом."""
        data_dir = tmp_path / 'data'
        data_dir.mkdir()
        file = Path(make_image(data_dir / 'video.png', width=20, height=10))
        related_dir = data_dir / 'related_images' / 'video_png'
        related_dir.mkdir(parents=True)
        make_image(related_dir / 'one.png', width=8, height=6)
        (related_dir / 'note.txt').write_text('x', encoding='utf-8')

        resources = cvat.get_related_files(str(file))
        assert len(resources[str(file)]) == 2
        images = cvat.get_related_files(str(file), images_only=True)
        assert [os.path.basename(path) for path in images[str(file)]] == ['one.png']

        manifest = cvat.get_related_files(str(file), as_manifest=True)
        assert manifest[0]['name'] == 'video'
        assert manifest[0]['extension'] == '.png'
        assert manifest[0]['width'] == 20
        assert manifest[0]['height'] == 10
        assert set(manifest[0]['meta']['related_images']) == {
            os.path.join('related_images', 'video_png', 'one.png'),
            os.path.join('related_images', 'video_png', 'note.txt'),
        }

    def test_get_related_files_without_related_dir(self, tmp_path: Path) -> None:
        """Если папки related_images нет, список ресурсов пуст."""
        file = Path(make_image(tmp_path / 'data' / 'image.png'))
        assert cvat.get_related_files(str(file)) == {str(file): []}

    def test_task_dir2info_all_input_forms(self, tmp_path: Path) -> None:
        """Имя проекта и задачи определяется для папки, файла и data."""
        project_dir = tmp_path / 'project_myproj_backup_2020-01-01_00-00-00'
        task_dir = make_backup_task(
            project_dir / 'task1',
            name='task1',
            subset='Validation',
            status='completed',
        )
        expected = {
            'proj_name': 'myproj',
            'task_name': 'task1',
            'task_subset': 'Validation',
            'task_status': 'completed',
        }

        assert cvat.cvat_backup_task_dir2info(str(task_dir)) == expected
        assert cvat.cvat_backup_task_dir2info([str(task_dir)]) == expected
        file = task_dir / 'data' / '000001.png'
        assert cvat.cvat_backup_task_dir2info(str(file)) == expected
        assert cvat.cvat_backup_task_dir2info(str(task_dir / 'data')) == expected


# ============================================================================
# Дубликаты, интерполяция и разбиение на сцены
# ============================================================================


class TestDuplicatesInterpolationScenes:
    """Операции над подзадачами после разбора бекапов."""

    def test_drop_label_duplicates_crashes_on_dict_attribs(self) -> None:
        """Обычный df с attribs-словарём ломает drop_duplicates."""
        df = make_df([polygon_row()])
        with pytest.raises(TypeError, match='unhashable type'):
            cvat.drop_label_duplicates_in_task([(df, 'file.avi', {0: 0})])

    @staticmethod
    def _hashable_attribs(df: pd.DataFrame) -> pd.DataFrame:
        """Делает словарь attribs хешируемым, чтобы обойти баг update_row."""
        df = df.copy()
        df['attribs'] = [() for _ in range(len(df))]
        return df

    def test_drop_label_duplicates_keeps_rows(self) -> None:
        """С хешируемыми атрибутами дубликаты всё равно не удаляются."""
        row = polygon_row(track_id=1)
        df = self._hashable_attribs(make_df([row, row]))
        task = [[(df, 'file.avi', {0: 0})]]

        result = cvat.drop_label_duplicates_in_task(task[0])
        assert len(result[0][0]) == 2
        assert result[0][0].equals(df)

    def test_drop_label_duplicates_in_tasks(self) -> None:
        """Список задач обрабатывается, дубликаты сохраняются."""
        row = polygon_row()
        task = [
            [(self._hashable_attribs(make_df([row, row])), 'file.avi', {0: 0})],
            [(self._hashable_attribs(make_df([row])), 'other.avi', {0: 0})],
        ]
        result = cvat.drop_label_duplicates_in_tasks(task, desc='dups')
        assert [len(processed[0][0]) for processed in result] == [2, 1]

    def test_interpolate_df_between_keyframes(self) -> None:
        """Между двумя ключами трека появляются промежуточные контуры."""
        df = make_df(
            [
                polygon_row(frame=0, true_frame=0, track_id=1, points=square(1, 1)),
                polygon_row(frame=3, true_frame=3, track_id=1, points=square(5, 5)),
            ],
        )
        result = cvat.interpolate_df(df, {0: 0, 1: 1, 2: 2, 3: 3})
        assert set(result['frame']) == {0, 1, 2, 3}
        assert set(result['true_frame']) == {0, 1, 2, 3}
        middle = result[result['frame'] == 1].iloc[0]
        assert middle['points'][0] > 1.0
        assert middle['points'][0] < 5.0

    def test_interpolate_df_adjacent_keys(self) -> None:
        """Соседние ключевые кадры не требуют интерполяции."""
        df = make_df(
            [
                polygon_row(frame=0, true_frame=0, track_id=1),
                polygon_row(frame=1, true_frame=1, track_id=1),
                polygon_row(frame=3, true_frame=3, track_id=1, points=square(3, 3)),
            ],
        )
        result = cvat.interpolate_df(df, {0: 0, 1: 1, 2: 2, 3: 3})
        assert set(result['frame']) == {0, 1, 2, 3}
        assert len(result) == 4

    def test_interpolate_df_only_interpolated_and_tail(self) -> None:
        """interpolated_only отбрасывает ключи, хвост достраивается."""
        df = make_df(
            [
                polygon_row(frame=0, true_frame=0, track_id=1),
            ],
        )
        result = cvat.interpolate_df(df, {0: 0, 1: 1, 2: 2}, interpolated_only=True)
        assert set(result['frame']) == {1, 2}
        assert set(result['true_frame']) == {1, 2}
        assert len(result) == 2

    def test_interpolate_df_skips_hidden_and_adjacent_keys(self) -> None:
        """Скрытый предыдущий кадр и соседние ключи не интерполируются."""
        df = make_df(
            [
                polygon_row(frame=0, true_frame=0, track_id=1, outside=True),
                polygon_row(frame=1, true_frame=1, track_id=1),
            ],
        )
        result = cvat.interpolate_df(df, {0: 0, 1: 1})
        assert set(result['frame']) == {0, 1}
        assert len(result) == 2

    def test_interpolate_df_without_tracks_is_noop(self) -> None:
        """Без треков (только формы/теги) датафрейм не меняется."""
        df = make_df([polygon_row(frame=0, true_frame=0)])
        result = cvat.interpolate_df(df, {0: 0})
        assert result.equals(df)

    def test_interpolate_task_and_tasks(self) -> None:
        """Обёртки интерполируют все подзадачи и задачи."""
        df = make_df(
            [
                polygon_row(frame=0, true_frame=0, track_id=1),
                polygon_row(frame=2, true_frame=2, track_id=1, points=square(3, 3)),
            ],
        )
        task = [(df, 'file.avi', {0: 0, 1: 1, 2: 2})]
        assert len(cvat.interpolate_task(task)[0][0]) == 3
        tasks = cvat.interpolate_tasks_df([task], desc='interp')
        assert len(tasks[0][0][0]) == 3

    def test_interpolate_df_empty_and_errors(self) -> None:
        """Пустые и некорректные входы дают identity, ValueError и KeyError."""
        empty = make_df([])
        assert cvat.interpolate_df(empty, {0: 0}) is empty
        assert cvat.interpolate_df(empty, {0: 0}, interpolated_only=True) is None

        with pytest.raises(ValueError, match='max'):
            cvat.interpolate_df(make_df([]), {})

        df = make_df(
            [
                track_row(frame=0, true_frame=0, points=PTS_A),
                track_row(frame=2, true_frame=5, points=PTS_B),
            ],
        )
        with pytest.raises(KeyError) as exc_info:
            cvat.interpolate_df(df, {0: 0, 1: 1})
        assert exc_info.value.args[0] == 2

        nan_df = make_df(
            [track_row(frame=0, true_frame=0, points=PTS_A)],
        )
        nan_df.loc[0, 'track_id'] = np.nan
        with pytest.raises(UnboundLocalError, match='cur_row'):
            cvat.interpolate_df(nan_df, {0: 0})

    def test_interpolate_df_exact_gap_branches(self) -> None:
        """Пропуск одного кадра даёт CVATPoints, двух — список точек."""
        two = make_df(
            [
                track_row(frame=0, true_frame=0, points=PTS_A),
                track_row(frame=2, true_frame=10, points=PTS_B),
            ],
        )
        result = cvat.interpolate_df(two, {0: 0, 1: 5, 2: 10})
        assert result['frame'].tolist() == [0, 2, 1]
        assert result['true_frame'].tolist() == [0, 10, 5]
        assert result['type'].tolist() == ['polygon', 'polygon', 'polygon']
        np.testing.assert_allclose(
            result['points'].iloc[2],
            [1.0, 1.0, 11.0, 1.0, 11.0, 11.0, 1.0, 11.0],
        )
        assert two['frame'].tolist() == [0, 2]

        three = make_df(
            [
                track_row(frame=0, true_frame=0, points=PTS_A),
                track_row(frame=3, true_frame=13, points=PTS_B),
            ],
        )
        result = cvat.interpolate_df(three, {0: 0, 1: 11, 2: 12, 3: 13})
        assert result['frame'].tolist() == [0, 3, 1, 2]
        assert result['true_frame'].tolist() == [0, 13, 11, 12]
        start = np.array(PTS_A)
        end = np.array(PTS_B)
        np.testing.assert_allclose(
            result['points'].iloc[2],
            start + (end - start) / 3,
        )
        np.testing.assert_allclose(
            result['points'].iloc[3],
            start + 2 * (end - start) / 3,
        )

    def test_interpolate_df_skip_tail_and_only_interpolated(self) -> None:
        """Проверяет пропуски, скрытые ключи и точную достройку хвоста."""
        adjacent = make_df(
            [
                track_row(frame=0, true_frame=0, points=PTS_A),
                track_row(frame=1, true_frame=1, points=PTS_B),
            ],
        )
        assert cvat.interpolate_df(adjacent, {0: 0, 1: 1})['frame'].tolist() == [
            0,
            1,
        ]

        hidden_prev = make_df(
            [
                track_row(
                    frame=0,
                    true_frame=0,
                    points=PTS_A,
                    outside=True,
                ),
                track_row(frame=2, true_frame=10, points=PTS_B),
            ],
        )
        result = cvat.interpolate_df(hidden_prev, {0: 0, 1: 5, 2: 10})
        assert result['frame'].tolist() == [0, 2]

        tail = make_df(
            [track_row(frame=0, true_frame=10, points=PTS_A)],
        )
        result = cvat.interpolate_df(tail, {0: 10, 1: 20, 2: 30})
        assert result['frame'].tolist() == [0, 1, 2]
        assert result['true_frame'].tolist() == [10, 20, 30]
        for points in result['points']:
            np.testing.assert_allclose(points, PTS_A)

        hidden_last = make_df(
            [
                track_row(frame=0, true_frame=0, points=PTS_A),
                track_row(
                    frame=1,
                    true_frame=1,
                    points=PTS_B,
                    outside=True,
                ),
            ],
        )
        result = cvat.interpolate_df(hidden_last, {0: 0, 1: 1, 2: 2})
        assert result['frame'].tolist() == [0, 1]

        on_last = make_df(
            [track_row(frame=2, true_frame=20, points=PTS_A)],
        )
        result = cvat.interpolate_df(on_last, {0: 0, 1: 10, 2: 20})
        assert result['frame'].tolist() == [2]

        gap = make_df(
            [
                track_row(frame=0, true_frame=0, points=PTS_A),
                track_row(frame=2, true_frame=10, points=PTS_B),
            ],
        )
        result = cvat.interpolate_df(
            gap,
            {0: 0, 1: 5, 2: 10},
            interpolated_only=True,
        )
        assert result['frame'].tolist() == [1]
        assert result['true_frame'].tolist() == [5]
        np.testing.assert_allclose(
            result['points'].iloc[0],
            [1.0, 1.0, 11.0, 1.0, 11.0, 11.0, 1.0, 11.0],
        )

    def test_interpolate_df_groups_and_ellipse(self) -> None:
        """Треки группируются по label/group/type, эллипс сохраняет тип."""
        df = make_df(
            [
                track_row(
                    frame=0,
                    true_frame=0,
                    points=PTS_A,
                    track_id=1,
                    label='a',
                    group=1,
                ),
                track_row(
                    frame=2,
                    true_frame=10,
                    points=PTS_B,
                    track_id=1,
                    label='a',
                    group=1,
                ),
                track_row(
                    frame=0,
                    true_frame=0,
                    points=PTS_B,
                    track_id=2,
                    label='b',
                    group=2,
                    type_='rectangle',
                ),
                track_row(
                    frame=2,
                    true_frame=10,
                    points=PTS_A,
                    track_id=2,
                    label='b',
                    group=2,
                    type_='rectangle',
                ),
            ],
        )
        result = cvat.interpolate_df(df, {0: 0, 1: 5, 2: 10})
        assert result['frame'].tolist() == [0, 2, 0, 2, 1, 1]
        assert result['track_id'].tolist() == [1, 1, 2, 2, 1, 2]
        assert result['label'].tolist() == ['a', 'a', 'b', 'b', 'a', 'b']
        assert result['group'].tolist() == [1, 1, 2, 2, 1, 2]
        assert result['type'].tolist() == [
            'polygon',
            'polygon',
            'rectangle',
            'rectangle',
            'polygon',
            'rectangle',
        ]

        ellipse = make_df(
            [
                track_row(
                    frame=0,
                    true_frame=0,
                    points=[5.0, 5.0, 2.0, 2.0],
                    type_='ellipse',
                ),
                track_row(
                    frame=2,
                    true_frame=2,
                    points=[6.0, 6.0, 3.0, 3.0],
                    type_='ellipse',
                ),
            ],
        )
        result = cvat.interpolate_df(ellipse, {0: 0, 1: 1, 2: 2})
        assert result['type'].tolist() == ['ellipse', 'ellipse', 'ellipse']
        np.testing.assert_allclose(
            result['points'].iloc[2],
            [5.5, 5.5, 2.5, 2.5],
        )

    def test_interpolate_df_tags_shapes_and_wrapper_identity(self) -> None:
        """Теги и формы не интерполируются, обёртки сохраняют объекты."""
        df = make_df(
            [
                tag_row(frame=0, true_frame=0, label='tag'),
                track_row(
                    frame=0,
                    true_frame=0,
                    points=PTS_A,
                    track_id=None,
                    type_='rectangle',
                    label='shape',
                ),
                track_row(frame=0, true_frame=0, points=PTS_A, label='track'),
                track_row(frame=2, true_frame=10, points=PTS_B, label='track'),
            ],
        )
        result = cvat.interpolate_df(df, {0: 0, 1: 5, 2: 10})
        assert result['frame'].tolist() == [0, 0, 0, 2, 1]
        assert result['label'].tolist() == [
            'tag',
            'shape',
            'track',
            'track',
            'track',
        ]
        assert result['track_id'].iloc[-1] == 1

        plain = make_df(
            [
                tag_row(frame=0, true_frame=0),
                track_row(
                    frame=0,
                    true_frame=0,
                    points=PTS_A,
                    track_id=None,
                    type_='rectangle',
                    label='shape',
                ),
            ],
        )
        assert cvat.interpolate_df(plain, {0: 0}) is plain

        df1 = make_df(
            [
                track_row(frame=0, true_frame=0, points=PTS_A),
                track_row(frame=2, true_frame=10, points=PTS_B),
            ],
        )
        df2 = make_df([tag_row(frame=0, true_frame=0)])
        true_frames1 = {0: 0, 1: 5, 2: 10}
        true_frames2 = {0: 0}
        task = [
            (df1, 'f1', true_frames1),
            (df2, ['f2a', 'f2b'], true_frames2),
        ]
        result_task = cvat.interpolate_task(task)
        assert len(result_task) == 2
        assert result_task[0][0]['frame'].tolist() == [0, 2, 1]
        assert result_task[0][1] == 'f1'
        assert result_task[0][2] is true_frames1
        assert result_task[1][0] is df2
        assert result_task[1][1] == ['f2a', 'f2b']
        assert result_task[1][2] is true_frames2
        assert cvat.interpolate_task([]) == []

        tasks = [[(df1, 'f', {0: 0, 1: 5, 2: 10})], []]
        result_tasks = cvat.interpolate_tasks_df(tasks, desc='Интерполяция')
        assert len(result_tasks) == 2
        assert result_tasks[0][0][0]['frame'].tolist() == [0, 2, 1]
        assert result_tasks[1] == []
        assert cvat.interpolate_tasks_df([]) == []

    @pytest.fixture
    def task_info(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Подменяет чтение task.json при разбиении на сцены."""
        monkeypatch.setattr(
            cvat,
            'cvat_backup_task_dir2info',
            lambda task_dir: {
                'proj_name': 'proj',
                'task_name': 'task',
                'task_subset': 'Train',
                'task_status': 'done',
            },
        )

    def test_split_subtask_by_labels_valid(self, task_info: Any) -> None:
        """Один интервал scene-start/scene-finish становится подзадачей."""
        df = make_df(
            [
                {'label': 'scene-start', 'frame': 0, 'true_frame': 0, 'type': 'tag'},
                polygon_row(frame=1, true_frame=1, label='car'),
                {'label': 'scene-finish', 'frame': 2, 'true_frame': 2, 'type': 'tag'},
            ],
        )
        true_frames = {0: 0, 1: 1, 2: 2}
        subtasks = cvat.split_subtask_by_labels(
            (df, '/tmp/file.avi', true_frames),
            debug_mode=False,
        )
        assert len(subtasks) == 1
        sub_df, file, sub_true_frames = subtasks[0]
        assert file == '/tmp/file.avi'
        assert set(sub_df['frame']) == {1}
        assert sub_true_frames == true_frames

    def test_split_subtask_by_labels_two_intervals(self, task_info: Any) -> None:
        """Несколько пар меток дают несколько подзадач."""
        df = make_df(
            [
                {'label': 'scene-start', 'frame': 0, 'true_frame': 0, 'type': 'tag'},
                polygon_row(frame=1, true_frame=1),
                {'label': 'scene-finish', 'frame': 2, 'true_frame': 2, 'type': 'tag'},
                {'label': 'scene-start', 'frame': 3, 'true_frame': 3, 'type': 'tag'},
                polygon_row(frame=4, true_frame=4),
                {'label': 'scene-finish', 'frame': 5, 'true_frame': 5, 'type': 'tag'},
            ],
        )
        subtasks = cvat.split_subtask_by_labels(
            (df, '/tmp/file.avi', {_: _ for _ in range(6)}),
            debug_mode=False,
        )
        assert len(subtasks) == 2
        assert [set(st[0]['frame']) for st in subtasks] == [{1}, {4}]

    def test_split_subtask_by_labels_multiple_intervals_exact(
        self,
        task_file: Path,
    ) -> None:
        """Интервалы режутся включительно, сохраняя скрытые формы и файл."""
        file_path = str(task_file)
        df = make_df(
            [
                tag_row(frame=0, true_frame=0, label='scene-start'),
                track_row(frame=1, true_frame=10, points=PTS_A, label='obj'),
                track_row(
                    frame=2,
                    true_frame=20,
                    points=PTS_B,
                    track_id=None,
                    type_='rectangle',
                    label='hidden',
                    outside=True,
                ),
                tag_row(frame=2, true_frame=20, label='scene-finish'),
                tag_row(frame=3, true_frame=30, label='scene-start'),
                track_row(frame=4, true_frame=40, points=PTS_B, label='obj2'),
                tag_row(frame=5, true_frame=50, label='scene-finish'),
            ],
        )
        true_frames = {0: 0, 1: 10, 2: 20, 3: 30, 4: 40, 5: 50, 6: 60}
        subtask = (df, file_path, true_frames)
        result = cvat.split_subtask_by_labels(subtask)
        assert len(result) == 2
        first_df, first_file, first_true = result[0]
        assert first_file == file_path
        assert first_df['frame'].tolist() == [1, 2]
        assert first_df['label'].tolist() == ['obj', 'hidden']
        assert first_true == {0: 0, 1: 10, 2: 20}
        second_df, second_file, second_true = result[1]
        assert second_file == file_path
        assert second_df['frame'].tolist() == [4]
        assert second_df['label'].tolist() == ['obj2']
        assert second_true == {3: 30, 4: 40, 5: 50}

    def test_split_no_active_marks_returns_identity(
        self,
        task_file: Path,
    ) -> None:
        """Без активных меток сцены и для пустого df возвращается тот же объект."""
        file_path = str(task_file)
        hidden_scene = make_df(
            [
                tag_row(
                    frame=0,
                    true_frame=0,
                    label='scene-start',
                    outside=True,
                ),
                track_row(frame=1, true_frame=1, points=PTS_A),
            ],
        )
        hidden_subtask = (hidden_scene, file_path, {0: 0, 1: 1})
        hidden_result = cvat.split_subtask_by_labels(hidden_subtask)
        assert len(hidden_result) == 1
        assert hidden_result[0] is hidden_subtask

        empty = make_df([])
        empty_subtask = (empty, file_path, {0: 0})
        empty_result = cvat.split_subtask_by_labels(empty_subtask)
        assert len(empty_result) == 1
        assert empty_result[0] is empty_subtask

    def test_split_subtask_by_labels_none_and_no_marks(
        self,
        task_info: Any,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """None возвращается в отладочном режиме, без меток — без изменений."""
        subtask = (None, '/tmp/file.avi', {0: 0})
        assert cvat.split_subtask_by_labels(subtask, debug_mode=True) == [subtask]
        assert 'Не заполнен' in capsys.readouterr().out

        with pytest.raises(ValueError, match='Не заполнен'):
            cvat.split_subtask_by_labels(subtask, debug_mode=False)

        plain = make_df([polygon_row(frame=0, true_frame=0)])
        plain_subtask = (plain, '/tmp/file.avi', {0: 0})
        assert cvat.split_subtask_by_labels(plain_subtask, debug_mode=True) == [
            plain_subtask,
        ]

    def test_split_none_df_exact_messages_and_list_path(
        self,
        task_file: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """None-df печатает точное сообщение; список файлов склеивается через |."""
        file_path = str(task_file)
        subtask = (None, file_path, {0: 0})
        result = cvat.split_subtask_by_labels(subtask, debug_mode=True)
        assert result == [subtask]
        assert result[0] is subtask
        assert capsys.readouterr().out == f'Не заполнен "{file_path}"\n\n'
        with pytest.raises(ValueError, match='Не заполнен') as exc_info:
            cvat.split_subtask_by_labels(subtask, debug_mode=False)
        assert str(exc_info.value) == f'Не заполнен "{file_path}"\n'

        file_paths = [
            str(task_file.parent / 'a.jpg'),
            str(task_file.parent / 'b.jpg'),
        ]
        list_subtask = (None, file_paths, {0: 0})
        result = cvat.split_subtask_by_labels(list_subtask, debug_mode=True)
        assert result[0] is list_subtask
        assert capsys.readouterr().out == (f'Не заполнен "{"|".join(file_paths)}"\n\n')

    def test_split_diagnostics_exact_messages(
        self,
        task_file: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Ошибочные последовательности печатают и бросают точные сообщения."""
        file_path = str(task_file)
        double_start = make_df(
            [
                tag_row(frame=0, true_frame=0, label='scene-start'),
                tag_row(frame=1, true_frame=10, label='scene-start'),
            ],
        )
        subtask = (double_start, file_path, {0: 0, 1: 10})
        message = (
            f'{file_path}:\n(0 (1  <- Два начала последовательности '
            'в метках подряд в кадре №1(10) датасета "myproj" '
            'задачи "Task X"!\n'
        )
        result = cvat.split_subtask_by_labels(subtask, debug_mode=True)
        assert result == []
        assert capsys.readouterr().out == message + '\n'
        with pytest.raises(ValueError, match='Два начала') as exc_info:
            cvat.split_subtask_by_labels(subtask, debug_mode=False)
        assert str(exc_info.value) == message

        finish_only = make_df(
            [tag_row(frame=0, true_frame=0, label='scene-finish')],
        )
        subtask = (finish_only, file_path, {0: 0})
        message = (
            f'{file_path}:\n)0  <- Конец последовательности в метках без '
            'начала в кадре №0(0) датасета "myproj" задачи "Task X"!\n'
        )
        result = cvat.split_subtask_by_labels(subtask, debug_mode=True)
        assert result == []
        assert capsys.readouterr().out == message + '\n'
        with pytest.raises(
            ValueError,
            match='Конец последовательности',
        ) as exc_info:
            cvat.split_subtask_by_labels(subtask, debug_mode=False)
        assert str(exc_info.value) == message

        unclosed = make_df(
            [
                tag_row(frame=0, true_frame=0, label='scene-start'),
                track_row(frame=1, true_frame=10, points=PTS_A),
                tag_row(frame=2, true_frame=20, label='scene-finish'),
                tag_row(frame=3, true_frame=30, label='scene-start'),
            ],
        )
        subtask = (unclosed, file_path, {0: 0, 1: 10, 2: 20, 3: 30})
        message = (
            f'{file_path}:\n(0 )2 (3  <- Ненайден конец последовательности '
            'датасета "myproj" задачи "Task X"!\n'
        )
        result = cvat.split_subtask_by_labels(subtask, debug_mode=True)
        assert len(result) == 1
        assert result[0][0]['frame'].tolist() == [1]
        assert result[0][2] == {0: 0, 1: 10, 2: 20}
        assert capsys.readouterr().out == message + '\n'
        with pytest.raises(ValueError, match='Ненайден конец') as exc_info:
            cvat.split_subtask_by_labels(subtask, debug_mode=False)
        assert str(exc_info.value) == message

        # Список файлов также попадает в сообщение об ошибке через |.
        list_files = [
            str(task_file.parent / 'a.jpg'),
            str(task_file.parent / 'b.jpg'),
        ]
        df = make_df(
            [
                tag_row(frame=0, true_frame=0, label='scene-start'),
                tag_row(frame=1, true_frame=1, label='scene-start'),
            ],
        )
        with pytest.raises(ValueError, match='Два начала') as exc_info:
            cvat.split_subtask_by_labels(
                (df, list_files, {0: 0, 1: 1}),
                debug_mode=False,
            )
        assert str(exc_info.value).startswith(f'{"|".join(list_files)}:\n')

    def test_split_subtask_by_labels_debug_errors(
        self,
        task_info: Any,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Ошибочные последовательности меток только печатаются в debug."""
        two_starts = make_df(
            [
                {'label': 'scene-start', 'frame': 0, 'true_frame': 0, 'type': 'tag'},
                {'label': 'scene-start', 'frame': 1, 'true_frame': 1, 'type': 'tag'},
            ],
        )
        result = cvat.split_subtask_by_labels(
            (two_starts, '/tmp/file.avi', {0: 0, 1: 1}),
            debug_mode=True,
        )
        assert result == []
        assert 'Два начала' in capsys.readouterr().out

        finish_only = make_df(
            [
                {'label': 'scene-finish', 'frame': 0, 'true_frame': 0, 'type': 'tag'},
            ],
        )
        result = cvat.split_subtask_by_labels(
            (finish_only, '/tmp/file.avi', {0: 0}),
            debug_mode=True,
        )
        assert result == []
        assert 'без' in capsys.readouterr().out

        unfinished = make_df(
            [
                {'label': 'scene-start', 'frame': 0, 'true_frame': 0, 'type': 'tag'},
            ],
        )
        result = cvat.split_subtask_by_labels(
            (unfinished, '/tmp/file.avi', {0: 0}),
            debug_mode=True,
        )
        assert result == []
        assert 'Ненайден конец' in capsys.readouterr().out

    def test_split_subtask_by_labels_raises_without_debug(
        self,
        task_info: Any,
    ) -> None:
        """Без debug те же ошибки становятся ValueError."""
        finish_only = make_df(
            [
                {'label': 'scene-finish', 'frame': 0, 'true_frame': 0, 'type': 'tag'},
            ],
        )
        with pytest.raises(ValueError, match='без'):
            cvat.split_subtask_by_labels(
                (finish_only, '/tmp/file.avi', {0: 0}),
                debug_mode=False,
            )

        unfinished = make_df(
            [
                {'label': 'scene-start', 'frame': 0, 'true_frame': 0, 'type': 'tag'},
            ],
        )
        with pytest.raises(ValueError, match='Ненайден конец'):
            cvat.split_subtask_by_labels(
                (unfinished, '/tmp/file.avi', {0: 0}),
                debug_mode=False,
            )

        two_starts = make_df(
            [
                {'label': 'scene-start', 'frame': 0, 'true_frame': 0, 'type': 'tag'},
                {'label': 'scene-start', 'frame': 1, 'true_frame': 1, 'type': 'tag'},
            ],
        )
        with pytest.raises(ValueError, match='Два начала'):
            cvat.split_subtask_by_labels(
                (two_starts, '/tmp/file.avi', {0: 0, 1: 1}),
                debug_mode=False,
            )

    def test_split_task_by_labels(self, task_info: Any) -> None:
        """Все подзадачи задачи разбиваются и объединяются."""
        df = make_df(
            [
                {'label': 'scene-start', 'frame': 0, 'true_frame': 0, 'type': 'tag'},
                polygon_row(frame=1, true_frame=1),
                {'label': 'scene-finish', 'frame': 2, 'true_frame': 2, 'type': 'tag'},
            ],
        )
        task = [(df, '/tmp/file.avi', {0: 0, 1: 1, 2: 2})]
        result = cvat.split_task_by_labels(task, debug_mode=False)
        assert len(result) == 1
        assert set(result[0][0]['frame']) == {1}

        plain = make_df([polygon_row(frame=0, true_frame=0)])
        plain_subtask = (plain, '/tmp/file.avi', {0: 0})
        split_subtask = (df, '/tmp/other.avi', {0: 0, 1: 1, 2: 2})
        result = cvat.split_task_by_labels(
            [split_subtask, plain_subtask],
            debug_mode=False,
        )
        assert len(result) == 2
        assert result[0][0]['frame'].tolist() == [1]
        assert result[0][2] == {0: 0, 1: 1, 2: 2}
        assert result[1] is plain_subtask
        assert cvat.split_task_by_labels([]) == []

    def test_split_true_frames_in_tasks_real_and_debug(
        self,
        task_file: Path,
    ) -> None:
        """Реальные подзадачи фильтруются, пустые выбрасываются, debug растёт."""
        file_path = str(task_file)
        valid_df = make_df(
            [
                tag_row(frame=0, true_frame=0, label='scene-start'),
                track_row(frame=1, true_frame=1, points=PTS_A),
                tag_row(frame=2, true_frame=2, label='scene-finish'),
            ],
        )
        valid_task = [(valid_df, file_path, {0: 0, 1: 1, 2: 2})]
        empty_task: list[object] = []
        bad_df = make_df(
            [
                tag_row(frame=0, true_frame=0, label='scene-start'),
                tag_row(frame=1, true_frame=1, label='scene-start'),
            ],
        )
        invalid_task = [(bad_df, file_path, {0: 0, 1: 1})]
        result = cvat.split_true_frames_in_tasks(
            [valid_task, empty_task, invalid_task],
            desc='Расщепление',
        )
        assert len(result) == 1
        assert len(result[0]) == 1
        assert result[0][0][0]['frame'].tolist() == [1]
        assert cvat.split_true_frames_in_tasks([]) == []

        with pytest.raises(ValueError, match='Два начала'):
            cvat.split_true_frames_in_tasks(
                [invalid_task],
                debug_mode=False,
            )

    def test_split_true_frames_in_tasks_drops_empty(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Пустые результаты разбиения выбрасываются из списка задач."""

        def fake_split(task: Any, debug_mode: Any = True) -> Any:
            if task == 'empty':
                return []
            return [task]

        monkeypatch.setattr(cvat, 'split_task_by_labels', fake_split)
        result = cvat.split_true_frames_in_tasks(
            ['empty', 'first'],
            debug_mode=False,
            desc='split',
        )
        assert result == [['first']]

    def test_fuse_multipoly_helpers(self) -> None:
        """Грубое и умное слияние точно убирает дубли и перемычки."""
        closed = [*square(), 1.0, 1.0]
        fused = cvat.fuse_multipoly_in_df(closed)
        assert len(fused) == 8
        assert fused.tolist() == SQUARE

        assert cvat.fuse_multipoly_in_df(
            [0, 0, 0, 0, 10, 0, 10, 10, 0, 10, 0, 10],
        ).tolist() == [0, 0, 10, 0, 10, 10, 0, 10]
        assert cvat.fuse_multipoly_in_df(MULTIPOLY).tolist() == ROUGH_FUSED
        assert cvat.smart_fuse_multipoly_in_df(PTS_A).tolist() == PTS_A
        assert cvat.smart_fuse_multipoly_in_df(MULTIPOLY).tolist() == SMART_FUSED

        smart = cvat.smart_fuse_multipoly_in_df(closed)
        assert len(smart) == 8
        points = np.asarray(smart).reshape(-1, 2)
        assert len({tuple(point) for point in points}) == 4

    def test_drop_unlabeled_frames_and_total_frames(self) -> None:
        """Кадры без разметки отбрасываются, общее число считается."""
        df = make_df(
            [polygon_row(frame=0, true_frame=0), polygon_row(frame=2, true_frame=2)],
        )
        tasks = [
            [(df, 'file.avi', {0: 0, 1: 1, 2: 2})],
            [(df, 'other.avi', {0: 0, 1: 1})],
        ]
        filtered = cvat.drop_unlabeled_frames(tasks)
        assert filtered[0][0][2] == {0: 0, 2: 2}
        assert filtered[1][0][2] == {0: 0}
        assert cvat.get_total_frames(tasks) == 5
        assert cvat.get_total_frames([]) == 0

    def test_drop_unlabeled_frames_exact_identity_and_total(self) -> None:
        """Функция сохраняет объекты df, пустые задачи и учитывает словари."""
        df1 = make_df(
            [
                track_row(frame=0, true_frame=0, points=PTS_A),
                track_row(frame=2, true_frame=2, points=PTS_B),
            ],
        )
        df2 = make_df([])
        task = [
            (df1, 'f1', {0: 0, 1: 1, 2: 2}),
            [df2, 'f2', {0: 0}],
        ]
        result = cvat.drop_unlabeled_frames([task, []])
        assert len(result) == 2
        assert result[1] == []
        first = result[0][0]
        assert isinstance(first, tuple)
        assert first[0] is df1
        assert first[1] == 'f1'
        assert first[2] == {0: 0, 2: 2}
        second = result[0][1]
        assert isinstance(second, tuple)
        assert second[0] is df2
        assert second[1] == 'f2'
        assert second[2] == {}

        mismatch = make_df(
            [track_row(frame=0, true_frame=100, points=PTS_A)],
        )
        filtered = cvat.drop_unlabeled_frames(
            [[(mismatch, 'f', {0: 100, 1: 7})]],
        )
        assert filtered[0][0][2] == {0: 100}

        empty = cvat.new_df()
        tasks = [
            [(empty, 'f', {0: 0, 1: 1})],
            [],
            [(empty, 'f', {0: 0}), (empty, 'f', {0: 0, 1: 1, 2: 2})],
        ]
        assert cvat.get_total_frames(tasks) == 6

    def test_drop_unlabeled_frames_filters_by_true_frame(self) -> None:
        """Остаются только кадры, значение true_frame которых размечено."""
        df = make_df([polygon_row(frame=1, true_frame=5)])
        tasks = [[(df, 'file.avi', {0: 0, 1: 5, 2: 10})]]
        filtered = cvat.drop_unlabeled_frames(tasks)
        assert filtered[0][0][2] == {1: 5}

    def test_task_fuse_multipoly_and_tasks(self) -> None:
        """Постобработка чистит контуры, не меняет исходники и хранит поля."""
        closed = [*square(), 1.0, 1.0]
        df = make_df(
            [
                polygon_row(points=closed),
                polygon_row(label='box', type='rectangle', points=PTS_A),
                {'label': 'tag', 'type': 'tag', 'frame': 0, 'true_frame': 0},
            ],
        )
        original = [list(points) for points in df['points']]
        true_frames = {0: 0}
        task = [(df, 'file.avi', true_frames)]

        result = cvat.task_fuse_multipoly(task, smart=False)
        assert len(result[0]) == 3
        assert isinstance(result[0], list)
        assert result[0][0] is not df
        assert result[0][0]['points'].iloc[0].tolist() == SQUARE
        assert list(result[0][0]['points'].iloc[1]) == PTS_A
        assert len(result[0][0]['points'].iloc[2]) == 0
        assert result[0][1] == 'file.avi'
        assert result[0][2] is true_frames
        assert [list(points) for points in df['points']] == original

        smart = cvat.task_fuse_multipoly(task, smart=True)
        smart_points = smart[0][0]['points'].iloc[0]
        assert len(smart_points) == 8
        assert {
            tuple(point)
            for point in np.asarray(smart_points, dtype=float).reshape(-1, 2)
        } == {(1.0, 1.0), (1.0, 5.0), (5.0, 1.0), (5.0, 5.0)}

        multi_df = make_df(
            [track_row(frame=0, true_frame=0, points=MULTIPOLY, label='poly')],
        )
        multi_task = [(multi_df, 'f', {0: 0})]
        rough = cvat.task_fuse_multipoly(multi_task, smart=False)
        assert rough[0][0]['points'].iloc[0].tolist() == ROUGH_FUSED
        assert list(multi_df['points'].iloc[0]) == MULTIPOLY
        smart = cvat.task_fuse_multipoly(multi_task, smart=True)
        assert smart[0][0]['points'].iloc[0].tolist() == SMART_FUSED

        none_task = [(None, 'none.avi', {0: 0})]
        assert cvat.task_fuse_multipoly(none_task)[0][0] is None
        assert cvat.task_fuse_multipoly([]) == []

        tasks = cvat.tasks_fuse_multipoly(
            [multi_task, [], none_task],
            smart=False,
            desc='Грубое объединение',
        )
        assert len(tasks) == 3
        assert tasks[0][0][0]['points'].iloc[0].tolist() == ROUGH_FUSED
        assert tasks[1] == []
        assert tasks[2][0][0] is None
        smart_tasks = cvat.tasks_fuse_multipoly(
            [multi_task],
            desc='Умное объединение',
        )
        assert smart_tasks[0][0][0]['points'].iloc[0].tolist() == SMART_FUSED
        assert cvat.tasks_fuse_multipoly([]) == []

    def test_cvat_backups2tasks_crashes_on_attribs_bug(self, tmp_path: Path) -> None:
        """Полный конвейер падает на словарях attribs при удалении дублей."""
        dataset = tmp_path / 'backup' / 'dataset'
        make_backup_task(dataset / 'task1')
        with pytest.raises(TypeError, match='unhashable type'):
            cvat.cvat_backups2tasks(str(tmp_path / 'backup'))

    def test_cvat_backups2tasks_integration(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Без шага удаления дублей конвейер возвращает задачи по порядку."""
        dataset = tmp_path / 'backup' / 'dataset'
        make_backup_task(
            dataset / 'b_task',
            annotations=[
                {
                    'tags': [],
                    'shapes': [polygon_row(points=[*square(), 1.0, 1.0])],
                    'tracks': [],
                },
            ],
        )
        make_backup_task(
            dataset / 'a_task',
            annotations=[{'tags': [], 'shapes': [], 'tracks': []}],
        )
        monkeypatch.setattr(
            cvat,
            'drop_label_duplicates_in_tasks',
            lambda tasks, desc=None: tasks,
        )

        tasks = cvat.cvat_backups2tasks(str(tmp_path / 'backup'))
        assert len(tasks) == 2
        first_file = tasks[0][0][1]
        assert 'a_task' in first_file
        fused_df = tasks[1][0][0]
        assert len(fused_df.iloc[0]['points']) == 8

    def test_cvat_backups2tasks_filters_and_sorts_empty(
        self,
        tmp_path: Path,
    ) -> None:
        """Пустые задачи сохраняются, сортируются по файлу и не теряют кадры."""
        backups_dir = tmp_path / 'backups'
        dataset_dir = backups_dir / 'dataset1'
        empty_annotations: list[dict[str, object]] = [
            {'tags': [], 'shapes': [], 'tracks': []},
        ]
        make_backup_task(
            dataset_dir / 'task_b',
            stop=1,
            annotations=empty_annotations,
        )
        make_backup_task(
            dataset_dir / 'task_a',
            stop=1,
            annotations=empty_annotations,
        )
        (dataset_dir / 'not_a_task.txt').write_text('x', encoding='utf-8')
        (backups_dir / 'root_file.txt').write_text('x', encoding='utf-8')

        tasks = cvat.cvat_backups2tasks(str(backups_dir))
        assert len(tasks) == 2
        assert all(len(task) == 1 for task in tasks)
        assert tasks[0][0][0].empty
        assert tasks[0][0][1].endswith('task_a/data/000001.png')
        assert tasks[1][0][1].endswith('task_b/data/000001.png')
        assert tasks[0][0][2] == {0: 0, 1: 1}


# ============================================================================
# Яндекс, XML, файлы и авторазметка
# ============================================================================


class TestYandexXmlFilesAnnotation:
    """Импорт Яндекс.Крауда, XML и автоматическая разметка."""

    def test_yandex2subtask_with_wrapped_frames(self, tmp_path: Path) -> None:
        """Обёрнутые inputValues/outputValues читаются и сортируются."""
        files = [make_image(tmp_path / f'{ind}.png') for ind in range(3)]

        def frame(number: int) -> dict:
            return {
                'inputValues': {'frame': number},
                'outputValues': {
                    'polygons': [
                        {
                            'label': 'car',
                            'shape': 'polygon',
                            'points': [
                                {'left': 0.1, 'top': 0.1},
                                {'left': 0.4, 'top': 0.1},
                                {'left': 0.4, 'top': 0.4},
                                {'left': 0.1, 'top': 0.4},
                            ],
                        },
                    ],
                },
            }

        json_file = tmp_path / 'yandex.json'
        write_json(json_file, [frame(2), frame(0)])
        df, file, true_frames = cvat.yandex2subtask(str(json_file), files)
        assert file == files
        assert set(df['frame']) == {0, 1}
        assert set(df['true_frame']) == {0, 2}
        assert set(df['label']) == {'car'}
        assert set(df['source']) == {'Yandex'}
        assert true_frames == {0: 0, 1: 2}

    def test_yandex2subtask_none_input_values(self, tmp_path: Path) -> None:
        """inputValues=None заставляет читать кадр как сырой."""
        file = make_image(tmp_path / 'image.png')
        data = [
            {
                'frame': 0,
                'inputValues': None,
                'polygons': [
                    {
                        'label': 'car',
                        'shape': 'polygon',
                        'points': [
                            {'left': 0.1, 'top': 0.1},
                            {'left': 0.2, 'top': 0.1},
                            {'left': 0.2, 'top': 0.2},
                        ],
                    },
                ],
            },
        ]
        json_file = tmp_path / 'none.json'
        write_json(json_file, data)
        df, _, true_frames = cvat.yandex2subtask(str(json_file), file)
        assert set(df['label']) == {'car'}
        assert true_frames == {0: 0}

    def test_yandex2subtask_raw_frames_and_bad_shape(self, tmp_path: Path) -> None:
        """Неперевёрнутые кадры читаются, не-polygon отвергается assert-ом."""
        file = make_image(tmp_path / 'image.png')
        raw: list[dict[str, Any]] = [
            {
                'frame': 0,
                'polygons': [
                    {
                        'label': 'person',
                        'shape': 'polygon',
                        'points': [
                            {'left': 0.1, 'top': 0.1},
                            {'left': 0.2, 'top': 0.1},
                            {'left': 0.2, 'top': 0.2},
                        ],
                    },
                ],
            },
        ]
        json_file = tmp_path / 'raw.json'
        write_json(json_file, raw)
        df, _, true_frames = cvat.yandex2subtask(str(json_file), file)
        assert set(df['label']) == {'person'}
        assert true_frames == {0: 0}

        raw[0]['polygons'][0]['shape'] = 'box'
        write_json(json_file, raw)
        with pytest.raises(AssertionError):
            cvat.yandex2subtask(str(json_file), file)

    def test_yandex2subtask_sorted_flat_none_exact(
        self,
        tmp_path: Path,
    ) -> None:
        """Сортировка по frame и точные координаты для плоских/None кадров."""
        image = make_image(tmp_path / 'frame.png', width=40, height=20)
        polygons = [
            {
                'label': 'cat',
                'shape': 'polygon',
                'points': [
                    {'left': 0.25, 'top': 0.25},
                    {'left': 0.75, 'top': 0.25},
                    {'left': 0.75, 'top': 0.75},
                ],
            },
        ]
        json_file = tmp_path / 'yandex.json'
        write_json(
            json_file,
            [
                {
                    'inputValues': {'frame': 2},
                    'outputValues': {'frame': 2, 'polygons': polygons},
                },
                {
                    'inputValues': None,
                    'frame': 0,
                    'polygons': polygons,
                },
                {
                    'inputValues': {'frame': 1, 'polygons': polygons},
                },
            ],
        )

        df, file, true_frames = cvat.yandex2subtask(str(json_file), image)
        assert file == image
        assert true_frames == {0: 0, 1: 1, 2: 2}
        assert df['frame'].tolist() == [0, 1, 2]
        assert df['true_frame'].tolist() == [0, 1, 2]
        assert df['label'].tolist() == ['cat', 'cat', 'cat']
        assert df['source'].tolist() == ['Yandex', 'Yandex', 'Yandex']
        assert df['points'].iloc[0].tolist() == [10.0, 5.0, 30.0, 5.0, 30.0, 15.0]

    def test_get_single_val_in_df(self) -> None:
        """Возвращает единственное значение и падает на разных/пустых."""
        df = make_df([polygon_row(label='car'), polygon_row(label='car')])
        assert cvat.get_single_val_in_df(df, 'label') == 'car'
        mixed = make_df([polygon_row(label='car'), polygon_row(label='bus')])
        with pytest.raises(AssertionError):
            cvat.get_single_val_in_df(mixed, 'label')
        with pytest.raises(AssertionError):
            cvat.get_single_val_in_df(cvat.new_df(), 'label')

    @staticmethod
    def _xml_df() -> pd.DataFrame:
        """Датафрейм с тегом, формой и треком для XML-теста."""
        return make_df(
            [
                {'label': 'tag', 'frame': 0, 'true_frame': 0, 'type': 'tag'},
                polygon_row(frame=1, true_frame=1, label='shape'),
                polygon_row(
                    frame=0,
                    true_frame=0,
                    label='track',
                    track_id=7,
                    type='rectangle',
                    points=[1.0, 1.0, 5.0, 5.0],
                ),
                polygon_row(
                    frame=1,
                    true_frame=1,
                    label='track',
                    track_id=7,
                    type='rectangle',
                    points=[2.0, 2.0, 6.0, 6.0],
                ),
            ],
        )

    def test_subtask2xml_structure_and_file(self, tmp_path: Path) -> None:
        """Структура XML содержит трек, формы, теги и оба кадра."""
        df = self._xml_df()
        subtask = (df, ['a.png', 'b.png'], {0: 0, 1: 1})

        annotations = cvat.subtask2xml(subtask)
        assert annotations.tag == 'annotations'
        track = annotations.find('track')
        assert track is not None
        assert track.attrib['label'] == 'track'
        assert track.attrib['id'] == '7'
        assert len(track.findall('box')) == 2
        images = annotations.findall('image')
        assert [image.attrib['id'] for image in images] == ['0', '1']
        assert [image.attrib['name'] for image in images] == ['a.png', 'b.png']
        assert len(images[0].findall('tag')) == 1
        assert len(images[1].findall('polygon')) == 1

        xml_file = tmp_path / 'annotation.xml'
        result = cvat.subtask2xml(subtask, str(xml_file))
        assert result == str(xml_file)
        root = ET.parse(xml_file).getroot()  # noqa: S314
        assert root.tag == 'annotations'
        assert len(root.findall('track')) == 1

    def test_subtask2xml_none_dataframe(self) -> None:
        """None-датафрейм заменяется пустым, изображения всё равно пишутся."""
        annotations = cvat.subtask2xml((None, 'single.png', {0: 0, 1: 1}))
        assert len(annotations.findall('image')) == 2
        assert annotations.find('track') is None

    @pytest.mark.parametrize('track_id', [None, 7])
    def test_subtask2xml_empty_points_raises(self, track_id: int | None) -> None:
        """Пустой контур в фигуре или треке не экспортируется в XML."""
        row: dict[str, object] = {
            'type': 'polygon',
            'label': 'empty_poly',
            'frame': 1,
            'points': [],
        }
        if track_id is not None:
            row['track_id'] = track_id
        df = make_df([row])

        with pytest.raises(ValueError, match='пустой контур'):
            cvat.subtask2xml((df, 'video.mp4', {0: 10, 1: 11}))

    def test_subtask2xml_degenerate_polygons_are_padded(self) -> None:
        """Короткие полигоны в треке и фигуре дополняются до трёх точек."""
        df = make_df(
            [
                {
                    'track_id': 7,
                    'label': 'track_poly',
                    'frame': 0,
                    'true_frame': 0,
                    'type': 'polygon',
                    'points': [5.0, 6.0],
                },
                {
                    'track_id': 7,
                    'label': 'track_poly',
                    'frame': 1,
                    'true_frame': 1,
                    'type': 'polygon',
                    'points': [1.0, 2.0, 3.0, 4.0],
                },
                {
                    'type': 'polygon',
                    'label': 'shape_poly',
                    'frame': 0,
                    'true_frame': 0,
                    'points': [7.0, 8.0],
                },
            ],
        )

        root = cvat.subtask2xml((df, 'video.mp4', {0: 10, 1: 11}))

        track = root.find('track')
        assert track is not None
        track_polys = track.findall('polygon')
        assert [poly.attrib['points'] for poly in track_polys] == [
            '5.000000,6.000000;5.000000,6.000000;5.000000,6.000000',
            '1.000000,2.000000;3.000000,4.000000;3.000000,4.000000',
        ]
        shape_poly = root.findall('image')[0].find('polygon')
        assert shape_poly is not None
        assert shape_poly.attrib['points'] == (
            '7.000000,8.000000;7.000000,8.000000;7.000000,8.000000'
        )
        assert all(
            len(poly.attrib['points'].split(';')) >= 3 for poly in root.iter('polygon')
        )

    def test_subtask2xml_all_types_and_attributes(self) -> None:
        """Экспортирует все типы фигур, треки, группы и атрибуты точно."""
        df = make_df(
            [
                {
                    'track_id': 7,
                    'label': 'track_poly',
                    'group': 2,
                    'source': 'auto',
                    'frame': 0,
                    'true_frame': 0,
                    'type': 'polygon',
                    'points': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                    'outside': False,
                    'occluded': True,
                    'z_order': 3,
                },
                {
                    'track_id': 7,
                    'label': 'track_poly',
                    'group': 2,
                    'source': 'auto',
                    'frame': 1,
                    'true_frame': 1,
                    'type': 'polygon',
                    'points': [7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
                    'outside': True,
                    'occluded': False,
                    'z_order': 4,
                },
                {
                    'track_id': 8,
                    'label': 'track_box',
                    'group': 0,
                    'source': 'manual',
                    'frame': 0,
                    'true_frame': 0,
                    'type': 'rectangle',
                    'points': [10.0, 20.0, 30.0, 40.0],
                    'outside': False,
                },
                {
                    'type': 'rectangle',
                    'label': 'box',
                    'frame': 0,
                    'points': [11.0, 21.0, 31.0, 41.0],
                    'occluded': True,
                    'z_order': 1,
                    'group': 4,
                    'source': 'manual',
                },
                {
                    'type': 'ellipse',
                    'label': 'ellipse',
                    'frame': 0,
                    'points': [15.0, 16.0, 17.0, 18.0],
                },
                {
                    'type': 'polygon',
                    'label': 'poly',
                    'frame': 1,
                    'points': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                },
                {
                    'type': 'polyline',
                    'label': 'line',
                    'frame': 1,
                    'points': [1.0, 2.0, 3.0, 4.0],
                },
                {
                    'type': 'points',
                    'label': 'pts',
                    'frame': 1,
                    'points': [1.0, 2.0, 3.0, 4.0],
                },
                {
                    'type': 'tag',
                    'label': 'tag1',
                    'frame': 0,
                    'source': 'auto',
                },
            ],
        )
        subtask = (df, '/data/video.mp4', {0: 10, 1: 11})

        root = cvat.subtask2xml(subtask)

        assert isinstance(root, ET.Element)
        assert root.tag == 'annotations'
        tracks = root.findall('track')
        assert len(tracks) == 2
        track7 = tracks[0]
        assert track7.attrib == {
            'id': '7',
            'label': 'track_poly',
            'source': 'auto',
            'group_id': '2',
        }
        track7_children = list(track7)
        assert len(track7_children) == 2
        assert track7_children[0].tag == 'polygon'
        assert track7_children[0].attrib == {
            'points': '1.000000,2.000000;3.000000,4.000000;5.000000,6.000000',
            'frame': '0',
            'outside': '0',
            'occluded': '1',
            'keyframe': '1',
            'z_order': '3',
        }
        assert track7_children[1].attrib['points'] == (
            '7.000000,8.000000;9.000000,10.000000;11.000000,12.000000'
        )
        assert track7_children[1].attrib['outside'] == '1'

        track8 = tracks[1]
        assert track8.attrib['id'] == '8'
        assert track8.attrib['label'] == 'track_box'
        box_track_child = next(iter(track8))
        assert box_track_child.tag == 'box'
        assert box_track_child.attrib['xtl'] == '10.0'
        assert box_track_child.attrib['ytl'] == '20.0'
        assert box_track_child.attrib['xbr'] == '30.0'
        assert box_track_child.attrib['ybr'] == '40.0'

        images = root.findall('image')
        assert [image.attrib for image in images] == [
            {'id': '0', 'name': 'video.mp4'},
            {'id': '1', 'name': 'video.mp4'},
        ]
        img0 = images[0]
        img0_shapes = {child.attrib['label']: child for child in img0}
        assert img0_shapes['box'].attrib == {
            'rotation': '0.0',
            'xtl': '11.0',
            'ytl': '21.0',
            'xbr': '31.0',
            'ybr': '41.0',
            'label': 'box',
            'occluded': '1',
            'source': 'manual',
            'z_order': '1',
            'group_id': '4',
        }
        ellipse = img0_shapes['ellipse']
        assert ellipse.tag == 'ellipse'
        assert ellipse.attrib == {
            'rotation': '0.0',
            'cx': '15.0',
            'cy': '16.0',
            'rx': '17.0',
            'ry': '18.0',
            'label': 'ellipse',
            'occluded': '0',
            'source': 'manual',
            'z_order': '0',
            'group_id': '0',
        }
        tag = img0_shapes['tag1']
        assert tag.tag == 'tag'
        assert tag.attrib == {
            'rotation': '0.0',
            'label': 'tag1',
            'source': 'auto',
        }

        img1 = images[1]
        img1_shapes = {child.attrib['label']: child for child in img1}
        assert img1_shapes['poly'].attrib == {
            'points': '1.000000,2.000000;3.000000,4.000000;5.000000,6.000000',
            'label': 'poly',
            'occluded': '0',
            'source': 'manual',
            'z_order': '0',
            'group_id': '0',
        }
        assert img1_shapes['line'].tag == 'polyline'
        assert img1_shapes['line'].attrib['points'] == (
            '1.000000,2.000000;3.000000,4.000000'
        )
        assert img1_shapes['pts'].tag == 'points'
        assert img1_shapes['pts'].attrib['points'] == (
            '1.000000,2.000000;3.000000,4.000000'
        )
        assert 'rotation' not in img1_shapes['poly'].attrib

    def test_subtask2xml_none_list_files_empty_and_unknown(
        self,
        tmp_path: Path,
    ) -> None:
        """None/listfiles дают имена по кадру, пустые кадры и неизвестный тип."""
        xml_file = tmp_path / 'annotation.xml'
        subtask = (
            None,
            ['/data/a.png', '/data/b.png'],
            {0: 10, 1: 11},
        )
        result = cvat.subtask2xml(subtask, str(xml_file))
        assert result == str(xml_file)
        root = ET.parse(xml_file).getroot()  # noqa: S314
        assert [image.attrib for image in root.findall('image')] == [
            {'id': '0', 'name': 'a.png'},
            {'id': '1', 'name': 'b.png'},
        ]
        assert root.findall('track') == []

        empty_root = cvat.subtask2xml((None, 'video.mp4', {}))
        assert empty_root.tag == 'annotations'
        assert list(empty_root) == []

        df = make_df(
            [{'type': 'unknown', 'label': 'x', 'frame': 0, 'points': []}],
        )
        with pytest.raises(ValueError, match='Неизвестный тип сегмента'):
            cvat.subtask2xml((df, 'video.mp4', {0: 0}))

    def test_file2unlabeled_subtask(self, tmp_path: Path) -> None:
        """Один файл и папка дают корректный словарь кадров."""
        image = Path(make_image(tmp_path / 'image.png'))
        df, file, true_frames = cvat.file2unlabeled_subtask(str(image))
        assert df is None
        assert file == str(image)
        assert true_frames == {0: 0}

        _, _, checked = cvat.file2unlabeled_subtask(str(image), check_frames=True)
        assert checked == {0: 0}

        images_dir = tmp_path / 'images'
        make_image(images_dir / 'b.png')
        make_image(images_dir / 'a.png')
        (images_dir / 'note.txt').write_text('x', encoding='utf-8')
        _, file, true_frames = cvat.file2unlabeled_subtask(str(images_dir))
        assert isinstance(file, list)
        assert [os.path.basename(path) for path in file] == ['a.png', 'b.png']
        assert true_frames == {0: 0, 1: 1}

        _, file, _ = cvat.file2unlabeled_subtask(
            [str(tmp_path / 'missing.png'), str(image)],
        )
        assert file == str(image)

        with pytest.raises(FileNotFoundError):
            cvat.file2unlabeled_subtask(str(tmp_path / 'missing.png'))

    def test_file2unlabeled_subtask_stops_at_none_frame(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Проверка кадров останавливается на None от VideoGenerator."""

        class FakeVideo:
            def __iter__(self) -> Any:
                return iter([np.zeros((2, 2, 3)), None, np.zeros((2, 2, 3))])

        image = make_image(tmp_path / 'image.png')
        monkeypatch.setattr(cvat, 'VideoGenerator', lambda file: FakeVideo())
        _, _, true_frames = cvat.file2unlabeled_subtask(image, check_frames=True)
        assert true_frames == {0: 0}

    def test_file2unlabeled_subtask_filtering_and_broken(
        self,
        tmp_path: Path,
    ) -> None:
        """Фильтрует расширения, ломается на битом кадре и возвращает []."""
        img1 = make_image(tmp_path / 'a.png')
        img2 = make_image(tmp_path / 'b.png')
        txt = tmp_path / 'note.txt'
        txt.write_text('x', encoding='utf-8')

        df, file, true_frames = cvat.file2unlabeled_subtask(
            [img1, str(tmp_path / 'missing.png'), str(txt), img2],
        )
        assert df is None
        assert file == [img1, img2]
        assert true_frames == {0: 0, 1: 1}

        single_dir = tmp_path / 'single'
        single_image = make_image(single_dir / 'one.png')
        (single_dir / 'note.txt').write_text('x', encoding='utf-8')
        df, file, true_frames = cvat.file2unlabeled_subtask(str(single_dir))
        assert df is None
        assert file == single_image
        assert true_frames == {0: 0}

        broken_dir = tmp_path / 'broken'
        broken_dir.mkdir()
        broken = broken_dir / 'broken.png'
        broken.write_bytes(b'not an image')
        df, file, true_frames = cvat.file2unlabeled_subtask(
            str(broken_dir),
            check_frames=True,
        )
        assert df is None
        assert file == str(broken)
        assert true_frames == {}

        df, file, true_frames = cvat.file2unlabeled_subtask(['missing.png'])
        assert df is None
        assert file == []
        assert true_frames == {}

        missing = str(tmp_path / 'absent.mp4')
        with pytest.raises(FileNotFoundError, match='не найден'):
            cvat.file2unlabeled_subtask(missing)

    def test_dir2files(self, tmp_path: Path) -> None:
        """Видео становится отдельным файлом, изображения — списками."""
        root = tmp_path / 'root'
        root.mkdir()
        video = root / 'video.mp4'
        video.write_bytes(b'')
        make_image(root / 'root.png')
        nested = root / 'nested'
        make_image(nested / 'a.png')
        make_image(nested / 'b.png')
        (nested / 'note.txt').write_text('x', encoding='utf-8')
        empty = root / 'empty'
        empty.mkdir()
        (empty / 'note.txt').write_text('x', encoding='utf-8')

        files = cvat.dir2files(str(root))
        assert len(files) == 3
        assert any(file == str(video) for file in files)
        image_lists = [file for file in files if isinstance(file, list)]
        assert len(image_lists) == 2
        assert [str(root / 'root.png')] in image_lists
        assert [str(nested / 'a.png'), str(nested / 'b.png')] in image_lists

    def test_dir2files_not_a_directory_raises(self, tmp_path: Path) -> None:
        """Несуществующая папка нарушает assert."""
        with pytest.raises(AssertionError):
            cvat.dir2files(str(tmp_path / 'missing'))

    def test_dir2unlabeled_tasks_all_path_forms(self, tmp_path: Path) -> None:
        """Папка, файл, список и множество путей дают отдельные задачи."""
        root = tmp_path / 'root'
        make_image(root / 'a.png')
        make_image(root / 'b.png')
        tasks = cvat.dir2unlabeled_tasks(str(root))
        assert len(tasks) == 1
        assert len(tasks[0]) == 1

        tasks = cvat.dir2unlabeled_tasks(str(root / 'a.png'))
        assert len(tasks) == 1
        assert tasks[0][0][1] == str(root / 'a.png')

        tasks = cvat.dir2unlabeled_tasks([str(root / 'a.png'), str(root / 'b.png')])
        assert len(tasks) == 2
        assert all(len(task) == 1 for task in tasks)

        tasks = cvat.dir2unlabeled_tasks({str(root / 'a.png'), str(root / 'b.png')})
        assert len(tasks) == 2

        tasks = cvat.dir2unlabeled_tasks(str(root / 'a.png'), num_procs=1)
        assert len(tasks) == 1

        with pytest.raises(FileNotFoundError):
            cvat.dir2unlabeled_tasks(str(tmp_path / 'missing'))

    @staticmethod
    def _auto_df(frame: int) -> pd.DataFrame:
        """Результат «авторазметчика» для одного кадра."""
        df = make_df([polygon_row(label='auto', frame=frame, true_frame=frame)])
        df.loc[0, 'label'] = None
        return df

    def test_task_auto_annottation(self, tmp_path: Path) -> None:
        """Авторазметка добавляет новые строки, кадры и метку класса."""
        files = [make_image(tmp_path / 'a.png'), make_image(tmp_path / 'b.png')]
        true_frames = {0: 0, 1: 1}
        original = make_df([polygon_row(label='manual', frame=0, true_frame=0)])

        class Annotator:
            def __init__(self) -> None:
                self.reset_count = 0

            def __call__(self, img: Any) -> Any:
                return TestYandexXmlFilesAnnotation._auto_df(0)

            def reset(self) -> None:
                self.reset_count += 1

        annotator = Annotator()
        task = [(original, files, true_frames)]
        result = cvat.task_auto_annottation(task, annotator, label='auto', desc='auto')
        df = result[0][0]
        assert annotator.reset_count == 1
        assert len(df) == 3
        assert set(df.loc[df['label'] == 'auto', 'frame']) == {0, 1}
        assert set(df.loc[df['label'] == 'auto', 'true_frame']) == {0, 1}

        annotator2 = Annotator()
        result = cvat.task_auto_annottation(
            task,
            annotator2,
            store_prev_annotation=False,
        )
        assert len(result[0][0]) == 2
        assert 'manual' not in set(result[0][0]['label'])

    def test_task_auto_annottation_filters_and_empty_frames(
        self,
        tmp_path: Path,
    ) -> None:
        """Постфильтры применяются, None-кадры и None-датафрейм поддержаны."""
        file = make_image(tmp_path / 'a.png')
        task = [(None, file, {0: 0})]
        calls = []

        def annotator(img: Any) -> Any:
            return self._auto_df(0)

        def processor(subtask: Any) -> Any:
            calls.append(subtask)
            return subtask

        result = cvat.task_auto_annottation(
            task,
            annotator,
            label=None,
            postprocess_filters=[processor],
        )
        assert len(calls) == 1
        assert result[0][0] is not None

        def none_annotator(img: Any) -> Any:
            return None

        result = cvat.task_auto_annottation(task, none_annotator)
        assert result[0][0] is None

    def test_tasks_auto_annottation(self, tmp_path: Path) -> None:
        """Авторазметка применяется ко всем задачам и сбрасывает состояние."""
        files = [make_image(tmp_path / 'a.png')]
        task = [(make_df(), files, {0: 0})]

        class Annotator:
            def __init__(self) -> None:
                self.reset_count = 0
                self.calls = 0

            def __call__(self, img: Any) -> Any:
                self.calls += 1
                return make_df([polygon_row(label='auto', frame=0, true_frame=0)])

            def reset(self) -> None:
                self.reset_count += 1

        annotator = Annotator()
        result = cvat.tasks_auto_annottation(
            [task, task],
            annotator,
            label='auto',
            num_procs=1,
        )
        assert len(result) == 2
        assert annotator.calls == 2
        # Один сброс перед каждой задачей и один общий в конце.
        assert annotator.reset_count == 3

        def plain(img: Any) -> pd.DataFrame:
            return make_df([polygon_row(label='auto', frame=0, true_frame=0)])

        result = cvat.tasks_auto_annottation([task], plain, num_procs=1)
        assert len(result) == 1

    def test_cvat_backup_task_dir2auto_annotation_xml(self, tmp_path: Path) -> None:
        """Авторазметка бекапа сохраняется в annotation.xml."""
        task_dir = make_backup_task(
            tmp_path / 'task1',
            annotations=[{'tags': [], 'shapes': [], 'tracks': []}],
        )

        def annotator(img: Any) -> Any:
            return make_df([polygon_row(label='auto', frame=0, true_frame=0)])

        result = cvat.cvat_backup_task_dir2auto_annotation_xml(
            str(task_dir),
            annotator,
            label='auto',
        )
        assert len(result) == 1
        xml_file = task_dir / 'annotation.xml'
        assert xml_file.is_file()
        root = ET.parse(xml_file).getroot()  # noqa: S314
        assert len(root.findall('image')) == 3

    def test_cvat_backup_task_dir2auto_annotation_xml_rejects_multi_job(
        self,
        tmp_path: Path,
    ) -> None:
        """Несколько подзадач в задаче пока не поддерживаются (assert)."""
        task_dir = make_backup_task(
            tmp_path / 'task1',
            jobs=[
                {'start_frame': 0, 'stop_frame': 1},
                {'start_frame': 2, 'stop_frame': 2},
            ],
            annotations=[
                {'tags': [], 'shapes': [], 'tracks': []},
                {'tags': [], 'shapes': [], 'tracks': []},
            ],
        )
        with pytest.raises(AssertionError):
            cvat.cvat_backup_task_dir2auto_annotation_xml(
                str(task_dir),
                lambda img: None,
            )

    def test_cvat_backup_task_dir2auto_annotation_xml_legacy_multi_branch(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Ветка нескольких подзадач достижима только при подмене функций."""
        task_dir = make_backup_task(
            tmp_path / 'task1',
            annotations=[{'tags': [], 'shapes': [], 'tracks': []}],
        )
        subtask = (make_df(), 'file.png', {0: 0})
        monkeypatch.setattr(cvat, 'cvat_backup_task_dir2task', lambda path: [subtask])
        monkeypatch.setattr(
            cvat,
            'task_auto_annottation',
            lambda *args, **kwargs: [subtask, subtask],
        )
        xml_file = tmp_path / 'out.xml'
        result = cvat.cvat_backup_task_dir2auto_annotation_xml(
            str(task_dir),
            lambda img: None,
            xml_file=str(xml_file),
        )
        assert len(result) == 2
        assert (tmp_path / 'out_1').is_file()
        # Цикл идёт по исходной task длиной 1, поэтому второй файл не пишется.
        assert not (tmp_path / 'out_2').exists()

    def test_cvat_backup_dir2auto_annotation_xmls_missing_dir(
        self,
        tmp_path: Path,
    ) -> None:
        """Несуществующая папка для XML не создаётся и роняет запись."""
        backup_dir = tmp_path / 'backup'
        make_backup_task(
            backup_dir / 'task1',
            annotations=[{'tags': [], 'shapes': [], 'tracks': []}],
        )
        with pytest.raises(FileNotFoundError):
            cvat.cvat_backup_dir2auto_annotation_xmls(
                str(backup_dir),
                lambda img: None,
                xml_dir=str(tmp_path / 'missing' / 'xml'),
            )

    def test_cvat_backup_dir2auto_annotation_xmls(self, tmp_path: Path) -> None:
        """XML-файлы создаются в заданной папке для каждой задачи."""
        backup_dir = tmp_path / 'backup'
        make_backup_task(
            backup_dir / 'task1',
            annotations=[{'tags': [], 'shapes': [], 'tracks': []}],
        )
        (backup_dir / 'not_a_dir.txt').write_text('x', encoding='utf-8')
        xml_dir = tmp_path / 'xml'
        xml_dir.mkdir()

        def annotator(img: Any) -> Any:
            return make_df([polygon_row(label='auto', frame=0, true_frame=0)])

        result = cvat.cvat_backup_dir2auto_annotation_xmls(
            str(backup_dir),
            annotator,
            label='auto',
            xml_dir=str(xml_dir),
        )
        assert len(result) == 1
        assert (xml_dir / 'task1.xml').is_file()

    def test_cvat_backup_dir2auto_annotation_xmls_default_dir(
        self,
        tmp_path: Path,
    ) -> None:
        """Без xml_dir файл кладётся рядом с папкой задачи."""
        backup_dir = tmp_path / 'backup'
        make_backup_task(
            backup_dir / 'task1',
            annotations=[{'tags': [], 'shapes': [], 'tracks': []}],
        )
        cvat.cvat_backup_dir2auto_annotation_xmls(str(backup_dir), lambda img: None)
        assert (backup_dir / 'task1.xml').is_file()


# ============================================================================
# Маски, объекты и объединение датафреймов
# ============================================================================


class TestMasksObjectsAndConcat:
    """Преобразования между датафреймами, масками, рамками и строками."""

    @staticmethod
    def _objects_df() -> pd.DataFrame:
        """Датафрейм с многоугольником и прямоугольником."""
        return make_df(
            [
                polygon_row(points=square(2, 2)),
                polygon_row(
                    label='box',
                    type='rectangle',
                    points=[10.0, 10.0, 15.0, 15.0],
                ),
            ],
        )

    def test_df2masks_eager_and_delayed(self) -> None:
        """Маски создаются сразу или отложенно."""
        df = self._objects_df()
        masks = cvat.df2masks(df, (20, 20))
        assert len(masks) == 2
        assert all(isinstance(mask, cvat.Mask) for mask in masks)
        assert masks[0].array.any()
        assert not masks[0].array.all()

        delayed = cvat.df2masks(df, (20, 20), saving_memory=True)
        assert all(isinstance(mask, cvat.DelayedInit) for mask in delayed)
        assert delayed[0].array.shape == (20, 20)
        assert np.array_equal(delayed[0].array, masks[0].array)

    def test_df2masks_supported_types_exact(self) -> None:
        """Все поддерживаемые типы дают bool-маски с точными пикселями."""
        df = make_df(
            [
                polygon_row(
                    label='poly',
                    type='polygon',
                    points=[1.0, 1.0, 6.0, 1.0, 6.0, 6.0],
                ),
                polygon_row(
                    label='box',
                    type='rectangle',
                    points=[1.0, 2.0, 5.0, 6.0],
                ),
                polygon_row(
                    label='ellipse',
                    type='ellipse',
                    points=[5.0, 5.0, 7.0, 7.0],
                ),
                {
                    'label': 'tag',
                    'type': 'tag',
                    'frame': 0,
                    'true_frame': 0,
                    'points': [],
                },
            ],
        )

        masks = cvat.df2masks(df, (10, 10))
        delayed = cvat.df2masks(df, (10, 10), saving_memory=True)

        assert len(masks) == 4
        assert all(isinstance(mask, cvat.Mask) for mask in masks)
        assert all(mask.array.dtype == bool for mask in masks)
        assert masks[0].array[3, 3]
        assert masks[1].array[4, 4]
        assert masks[2].array[5, 5]
        assert not masks[3].array.any()
        assert len(delayed) == 4
        assert all(type(mask).__name__ == 'DelayedInit' for mask in delayed)
        delayed_mask = delayed[0]
        assert type(delayed_mask).__name__ == 'DelayedInit'
        assert delayed_mask.array[3, 3]
        assert isinstance(delayed_mask, cvat.Mask)
        assert delayed[1].array[4, 4]
        assert delayed[2].array[5, 5]
        assert not delayed[3].array.any()

    def test_df2masks_empty_and_unsupported(self) -> None:
        """Пустой датафрейм даёт [], тип points — точную ValueError."""
        assert cvat.df2masks(cvat.new_df(), (10, 10)) == []
        df = make_df(
            [
                polygon_row(
                    type='points',
                    points=[1.0, 2.0, 3.0, 4.0],
                ),
            ],
        )
        with pytest.raises(
            ValueError,
            match='Неизвестный тип сегмента: points',
        ):
            cvat.df2masks(df, (10, 10))

    def test_df2bboxes_name_error_bug(self) -> None:
        """Старый код обращается к несуществующей mask (баг)."""
        df = make_df([polygon_row(type='rectangle', points=[1.0, 1.0, 5.0, 5.0])])
        with pytest.raises(NameError, match="name 'mask' is not defined"):
            cvat.df2bboxes(df, (20, 20))

    def test_df2bboxes_empty(self) -> None:
        """Пустой датафрейм возвращает пустой список."""
        assert cvat.df2bboxes(cvat.new_df(), (10, 10)) == []

    def test_df2bboxes_returns_global_mask_bug(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """При заданной глобальной mask возвращается она, а не рамки (баг)."""
        marker = cvat.BBox(xyxy=[1.0, 1.0, 5.0, 5.0], imsize=(20, 20))
        monkeypatch.setattr(cvat, 'mask', marker, raising=False)
        df = make_df([polygon_row(type='rectangle', points=[10.0, 10.0, 15.0, 15.0])])
        assert cvat.df2bboxes(df, (20, 20)) == [marker]

    def test_df2objs_and_back(self) -> None:
        """Формы превращаются в Mask/BBox и обратно в датафрейм."""
        df = self._objects_df()
        objs = cvat.df2objs(df, (20, 20))
        assert isinstance(objs[0], cvat.Mask)
        assert isinstance(objs[1], cvat.BBox)

        combined = cvat.objs2df(objs, label='restored')
        assert len(combined) == 2
        assert set(combined['type']) == {'polygon', 'rectangle'}
        # Атрибуты объекта важнее переданных kwargs (закрепляем порядок).
        assert set(combined['label']) == {'car', 'box'}

        rows = cvat.objs2df(objs, concat=False)
        assert isinstance(rows, list)
        assert len(rows) == 2
        assert all(len(row) == 1 for row in rows)

    def test_df2objs_polygon_and_rectangle_exact(self) -> None:
        """Полигон превращается в Mask, прямоугольник — в BBox с полями."""
        df = make_df(
            [
                polygon_row(
                    label='poly',
                    points=[1.0, 1.0, 6.0, 1.0, 6.0, 6.0],
                ),
                polygon_row(
                    label='box',
                    type='rectangle',
                    points=[1.0, 2.0, 5.0, 6.0],
                ),
            ],
        )

        objs = cvat.df2objs(df, (10, 10))

        assert len(objs) == 2
        assert isinstance(objs[0], cvat.Mask)
        assert objs[0].array[3, 3]
        assert isinstance(objs[1], cvat.BBox)
        assert objs[1].xyxy.tolist() == [1.0, 2.0, 5.0, 6.0]
        assert objs[1].imsize == (10, 10)
        assert objs[1].attribs['label'] == 'box'
        assert cvat.df2objs(cvat.new_df(), (10, 10)) == []

        ellipse_df = make_df(
            [
                polygon_row(
                    type='ellipse',
                    points=[5.0, 5.0, 7.0, 7.0],
                ),
            ],
        )
        with pytest.raises(
            TypeError,
            match='Неподдерживаемый тип объекта: ellipse!',
        ):
            cvat.df2objs(ellipse_df, (10, 10))

    def test_df2objs_rejects_tags(self) -> None:
        """Тег не является ни маской, ни прямоугольником."""
        df = make_df([{'label': 'tag', 'type': 'tag', 'frame': 0, 'true_frame': 0}])
        with pytest.raises(TypeError, match='Неподдерживаемый тип'):
            cvat.df2objs(df, (20, 20))

    def test_objs2df_exact_rows_and_empty(self) -> None:
        """Mask и BBox переводятся в строки с frame/source и без потерь."""
        array: np.ndarray = np.zeros((10, 10), dtype=bool)
        array[2:7, 2:7] = True
        mask = cvat.Mask(
            array=array,
            attribs={'label': 'mask_lbl', 'source': 'auto'},
        )
        bbox = cvat.BBox(
            xyxy=[1.0, 2.0, 5.0, 6.0],
            imsize=(10, 10),
            attribs={'label': 'bbox_lbl', 'source': 'manual'},
        )

        df = cvat.objs2df([mask, bbox], frame=3)
        rows = cvat.objs2df((mask, bbox), concat=False, frame=3)

        assert len(df) == 2
        assert df['type'].tolist() == ['polygon', 'rectangle']
        assert df['label'].tolist() == ['mask_lbl', 'bbox_lbl']
        assert df['frame'].tolist() == [3, 3]
        assert df['source'].tolist() == ['auto', 'manual']
        assert isinstance(rows, list)
        assert len(rows) == 2
        assert rows[0]['type'].tolist() == ['polygon']
        assert rows[1]['type'].tolist() == ['rectangle']

    def test_objs2df_kwargs_do_not_override_attribs(self) -> None:
        """Attribs объекта перекрывает одноимённые kwargs."""
        bbox = cvat.BBox(
            xyxy=[1.0, 2.0, 5.0, 6.0],
            attribs={'label': 'from_attribs'},
        )
        df = cvat.objs2df([bbox], label='from_kwargs')
        assert df['label'].tolist() == ['from_attribs']

    def test_objs2df_empty_and_missing_attribs(self) -> None:
        """Пустой список даёт None/[], объект без attribs — AttributeError."""
        assert cvat.objs2df([], concat=True) is None
        assert cvat.objs2df([], concat=False) == []
        with pytest.raises(AttributeError, match='attribs'):
            cvat.objs2df([object()])

    def test_objs2df_rejects_unknown_object(self) -> None:
        """Объект с attribs, но не Mask/BBox, отвергается."""

        class Unknown:
            attribs: dict[str, Any] = {}  # noqa: RUF012

        with pytest.raises(TypeError, match='Неподдерживаемый тип'):
            cvat.objs2df([Unknown()])

    def test_concat_dfs_all_container_forms(self) -> None:
        """Датафреймы, строки, вложенные списки и None объединяются."""
        df1 = make_df([polygon_row(track_id=1)])
        df2 = make_df([polygon_row(track_id=2)])
        series = df1.iloc[0]

        assert cvat.concat_dfs([df1]) is df1
        assert cvat.concat_dfs([df1], smart=True) is df1
        assert cvat.concat_dfs([]) is None
        assert cvat.concat_dfs([None]) is None

        combined = cvat.concat_dfs([df1, series, None, [df2]])
        assert len(combined) == 3
        assert isinstance(cvat.concat_dfs([series]), pd.DataFrame)

        with pytest.raises(ValueError, match='неожиданный тип данных'):
            cvat.concat_dfs([object()])

    def test_concat_dfs_exact_order_index_and_series(self) -> None:
        """Порядок строк и индекс сохраняются при объединении Series/None."""
        df1 = make_df([polygon_row(track_id=1, frame=0)])
        df2 = make_df([polygon_row(track_id=2, frame=1)])
        series = df2.iloc[0]
        result = cvat.concat_dfs([None, df1, series, (df2,)])
        assert result is not None
        assert len(result) == 3
        assert result['frame'].tolist() == [0, 1, 1]
        assert list(result.index) == [0, 1, 2]

    def test_concat_dfs_smart_renumbers_tracks(self) -> None:
        """Smart делает track_id разных датафреймов непересекающимися."""
        df1 = make_df([polygon_row(track_id=1)])
        df2 = make_df([polygon_row(track_id=1), polygon_row(track_id=2)])
        combined = cvat.concat_dfs([df1, df2], smart=True)
        assert list(combined['track_id']) == [1, 0, 2]
        assert list(df2['track_id']) == [1, 2]

        df3 = make_df([polygon_row(track_id=0), polygon_row(track_id=1)])
        df4 = make_df([polygon_row(track_id=1)])
        combined = cvat.concat_dfs([df3, df4], smart=True)
        # Занятые номера 0 и 1 пропускаются, берётся 2.
        assert list(combined['track_id']) == [0, 1, 2]

        left = make_df(
            [
                polygon_row(track_id=0, frame=0, label='a'),
                polygon_row(track_id=1, frame=1, label='b'),
            ],
        )
        right = make_df(
            [
                polygon_row(track_id=0, frame=0, label='c'),
                polygon_row(track_id=1, frame=1, label='d'),
                polygon_row(track_id=2, frame=2, label='e'),
            ],
        )
        original_right = right['track_id'].tolist()
        result = cvat.concat_dfs([left, right], smart=True)
        first_tracks = set(
            result.loc[result['label'].isin(['a', 'b']), 'track_id'],
        )
        second_tracks = set(
            result.loc[result['label'].isin(['c', 'd', 'e']), 'track_id'],
        )
        assert first_tracks == {0, 1}
        assert second_tracks == {2, 3, 4}
        assert first_tracks.isdisjoint(second_tracks)
        assert right['track_id'].tolist() == original_right

    def test_concat_dfs_smart_preserves_none_and_disjoint(self) -> None:
        """smart-режим не трогает None и непересекающиеся треки."""
        df1 = make_df(
            [
                polygon_row(track_id=None, frame=0),
                polygon_row(track_id=5, frame=1),
            ],
        )
        df2 = make_df([polygon_row(track_id=6, frame=2)])
        result = cvat.concat_dfs([df1, df2], smart=True)
        assert result is not None
        assert result['track_id'].tolist() == [None, 5, 6]


# ============================================================================
# Простые операции над датафреймами и задачами
# ============================================================================


class TestDataframeTaskOperations:
    """Исправление, видимость, маски, отрисовка и сортировки."""

    def test_autofix_df(self) -> None:
        """Самый частый класс в треке назначается всем его строкам."""
        df = make_df(
            [
                polygon_row(label='cat', track_id=1),
                polygon_row(label='dog', track_id=1),
                polygon_row(label='cat', track_id=1),
                polygon_row(label='bird', track_id=2),
                polygon_row(label='a', track_id=None),
                polygon_row(label='b', track_id=None),
            ],
        )
        original_labels = df['label'].tolist()
        result = cvat.autofix_df(df)
        assert result is not None
        assert result is not df
        assert result['label'].tolist() == [
            'cat',
            'cat',
            'cat',
            'bird',
            'a',
            'b',
        ]
        assert df['label'].tolist() == original_labels
        assert cvat.autofix_df(None) is None

    def test_hide_skipped_objects_in_df(self) -> None:
        """Пропущенные кадры трека закрываются скрытыми строками."""
        df = make_df(
            [
                polygon_row(frame=0, true_frame=0, track_id=1),
                polygon_row(frame=2, true_frame=2, track_id=1),
                polygon_row(frame=0, true_frame=0, track_id=None),
            ],
        )
        result = cvat.hide_skipped_objects_in_df(df, {0: 0, 1: 1, 2: 2, 3: 3})
        tracked = result[result['track_id'] == 1]
        assert list(tracked['frame']) == [0, 1, 2, 3]
        assert list(tracked['outside']) == [False, True, False, True]
        assert list(tracked['true_frame']) == [0, 1, 2, 3]
        assert cvat.hide_skipped_objects_in_df(None, {0: 0}) is None

    def test_hide_skipped_objects_skips_last_and_present_frames(self) -> None:
        """Последний кадр и уже существующий следующий кадр не дублируются."""
        df = make_df(
            [
                polygon_row(frame=0, true_frame=0, track_id=1),
                polygon_row(frame=1, true_frame=1, track_id=1),
                polygon_row(frame=2, true_frame=2, track_id=1),
            ],
        )
        result = cvat.hide_skipped_objects_in_df(df, {0: 0, 1: 1, 2: 2})
        assert list(result['frame']) == [0, 1, 2]
        assert not result['outside'].any()

    def test_hide_skipped_objects_exact_order_and_empty(self) -> None:
        """Вставленные строки сортируются, None-треки пропускаются."""
        df = make_df(
            [
                polygon_row(track_id=1, frame=0, true_frame=10, outside=False),
                polygon_row(track_id=1, frame=1, true_frame=11, outside=False),
                polygon_row(track_id=1, frame=3, true_frame=13, outside=False),
                polygon_row(track_id=2, frame=4, true_frame=14, outside=False),
                polygon_row(track_id=None, frame=0, true_frame=10, outside=False),
            ],
        )
        true_frames = {0: 10, 1: 11, 2: 12, 3: 13, 4: 14}
        result = cvat.hide_skipped_objects_in_df(df, true_frames)
        assert result is not None
        assert result['frame'].tolist() == [0, 0, 1, 2, 3, 4, 4]
        hidden = result[result['outside']]
        assert len(hidden) == 2
        assert hidden['frame'].tolist() == [2, 4]
        assert hidden['true_frame'].tolist() == [12, 14]
        assert hidden['track_id'].tolist() == [1, 1]

        empty = cvat.new_df()
        result = cvat.hide_skipped_objects_in_df(empty, {0: 0})
        assert result is not None
        assert len(result) == 0

    def test_hide_skipped_objects_rejects_visible_requirement(self) -> None:
        """Уже скрытая строка при обработке нарушает assert."""
        df = make_df(
            [
                polygon_row(
                    track_id=1,
                    frame=0,
                    true_frame=0,
                    outside=True,
                ),
            ],
        )
        with pytest.raises(AssertionError):
            cvat.hide_skipped_objects_in_df(df, {0: 0, 1: 1})

    def test_autofix_and_hide_subtask_wrappers(self) -> None:
        """Обёртки сохраняют файл и словарь кадров."""
        df = make_df(
            [
                polygon_row(frame=0, true_frame=0, track_id=1, label='car'),
                polygon_row(frame=2, true_frame=2, track_id=1, label='bus'),
            ],
        )
        subtask = (df, 'file.avi', {0: 0, 1: 1, 2: 2})
        fixed = cvat.autofix_subtask(subtask)
        assert set(fixed[0]['label']) == {'car'}
        assert fixed[1] == 'file.avi'
        assert fixed[2] is subtask[2]
        hidden = cvat.hide_skipped_objects_in_subtask(subtask)
        assert len(hidden[0]) == 3
        assert hidden[0]['frame'].tolist() == [0, 1, 2]
        assert hidden[0]['outside'].tolist() == [False, True, False]
        assert hidden[1:] == subtask[1:]
        assert hidden[2] is subtask[2]

    def test_split_df_by_visibility(self) -> None:
        """Видимые и скрытые объекты разделяются, пустые — пустые df."""
        df = make_df(
            [
                polygon_row(frame=0, true_frame=0, outside=False),
                polygon_row(frame=1, true_frame=1, outside=True),
                polygon_row(frame=2, true_frame=2, outside=False, track_id=None),
                polygon_row(frame=3, true_frame=3, outside=True),
            ],
        )
        visible, invisible = cvat.split_df_by_visibility(df)
        assert visible['frame'].tolist() == [0, 2]
        assert invisible['frame'].tolist() == [1, 3]
        assert visible['outside'].tolist() == [False, False]
        assert invisible['outside'].tolist() == [True, True]

        visible, invisible = cvat.split_df_by_visibility(cvat.new_df())
        assert len(visible) == 0
        assert len(invisible) == 0
        assert list(visible.columns) == list(cvat.new_df().columns)
        assert list(invisible.columns) == list(cvat.new_df().columns)

    def test_split_df_by_visibility_only_visible(self) -> None:
        """Если скрытых нет, invisible заменяется пустым датафреймом."""
        df = make_df([polygon_row(frame=0, true_frame=0, outside=False)])
        visible, invisible = cvat.split_df_by_visibility(df)
        assert visible['frame'].tolist() == [0]
        assert invisible.empty

    def test_split_df_to_tags_shapes_and_tracks(self) -> None:
        """Датафрейм делится на теги, формы и отдельные/общие треки."""
        df = make_df(
            [
                {
                    'label': 'tag1',
                    'type': 'tag',
                    'frame': 0,
                    'true_frame': 0,
                },
                polygon_row(
                    frame=0,
                    true_frame=0,
                    label='shape1',
                    track_id=None,
                ),
                polygon_row(
                    frame=0,
                    true_frame=0,
                    track_id=1,
                    label='track1',
                ),
                polygon_row(
                    frame=0,
                    true_frame=0,
                    track_id=2,
                    label='track2',
                ),
            ],
        )
        tags, shapes, *track_dfs = cvat.split_df_to_tags_shapes_and_tracks(df)
        assert tags['label'].tolist() == ['tag1']
        assert shapes['label'].tolist() == ['shape1']
        assert len(track_dfs) == 2
        assert track_dfs[0]['label'].tolist() == ['track1']
        assert track_dfs[1]['label'].tolist() == ['track2']

        tags, shapes, tracks = cvat.split_df_to_tags_shapes_and_tracks(
            df,
            separate_tracks=False,
        )
        assert tags['label'].tolist() == ['tag1']
        assert shapes['label'].tolist() == ['shape1']
        assert tracks['label'].tolist() == ['track1', 'track2']

    def test_apply_mask_processing2df_single_frame(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Обработка масок возвращает контуры в тот же датафрейм."""
        monkeypatch.setattr(
            cvat.CVATPoints,
            'from_mask',
            classmethod(lambda cls, mask: cls(SQUARE)),
        )
        df = make_df(
            [polygon_row(points=square(1, 1)), polygon_row(points=square(5, 5))],
        )
        result = cvat.apply_mask_processing2df(df, (20, 20), lambda masks: masks)
        assert len(result) == 2
        assert set(result['frame']) == {0}
        assert all(len(points) == 8 for points in result['points'])

        chain = cvat.apply_mask_processing2df(
            df,
            (20, 20),
            [lambda masks: masks, lambda masks: masks],
        )
        assert len(chain) == 2

    def test_apply_mask_processing2df_multiple_frames_and_empty(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Многокадровый датафрейм обрабатывается, пустой не меняется."""
        monkeypatch.setattr(
            cvat.CVATPoints,
            'from_mask',
            classmethod(lambda cls, mask: cls(SQUARE)),
        )
        df = make_df(
            [
                polygon_row(frame=0, true_frame=0, points=square(1, 1)),
                polygon_row(frame=1, true_frame=1, points=square(2, 2)),
            ],
        )
        result = cvat.apply_mask_processing2df(df, (20, 20), lambda masks: masks)
        assert set(result['frame']) == {0, 1}
        assert len(result) == 2

        empty = cvat.new_df()
        assert cvat.apply_mask_processing2df(
            empty,
            (20, 20),
            lambda masks: masks,
        ).equals(empty)

    def test_apply_mask_processing2df_rejects_count_change(self) -> None:
        """Фильтр, меняющий число масок, приводит к точному ValueError."""
        df = make_df(
            [
                polygon_row(
                    frame=0,
                    true_frame=0,
                    points=[2.0, 2.0, 8.0, 2.0, 8.0, 8.0, 2.0, 8.0],
                ),
                polygon_row(
                    frame=0,
                    true_frame=0,
                    points=[1.0, 1.0, 4.0, 1.0, 4.0, 4.0],
                ),
            ],
        )
        with pytest.raises(
            ValueError,
            match='Фильтрация изменила число масок на 0-м кадре!',
        ):
            cvat.apply_mask_processing2df(df, (10, 10), _drop_one_mask)

    def test_apply_mask_processing2df_real_processors(self) -> None:
        """Реальные обработчики масок дают ndarray или None в points."""
        df = make_df(
            [
                polygon_row(
                    frame=0,
                    true_frame=0,
                    points=[2.0, 2.0, 8.0, 2.0, 8.0, 8.0, 2.0, 8.0],
                ),
            ],
        )
        result = cvat.apply_mask_processing2df(
            df,
            (10, 10),
            [_masks_to_uint8, _identity_masks],
        )
        assert result is df
        points = result['points'].iloc[0]
        assert isinstance(points, np.ndarray)
        assert points.size >= 6

        clear_df = make_df(
            [
                polygon_row(
                    frame=0,
                    true_frame=0,
                    points=[2.0, 2.0, 8.0, 2.0, 8.0, 8.0, 2.0, 8.0],
                ),
            ],
        )
        cleared = cvat.apply_mask_processing2df(
            clear_df,
            (10, 10),
            _clear_masks,
        )
        assert cleared['points'].iloc[0] is None

    def test_apply_mask_processing2df_real_multiple_frames_and_empty(self) -> None:
        """Несколько кадров обрабатываются реально, пустой df — тот же объект."""
        df = make_df(
            [
                polygon_row(
                    frame=0,
                    true_frame=0,
                    points=[2.0, 2.0, 8.0, 2.0, 8.0, 8.0, 2.0, 8.0],
                ),
                polygon_row(
                    frame=1,
                    true_frame=1,
                    type='rectangle',
                    points=[1.0, 1.0, 5.0, 5.0],
                ),
            ],
        )
        result = cvat.apply_mask_processing2df(
            df,
            (10, 10),
            _masks_to_uint8,
            mpmap_kwargs={'num_procs': 1},
        )
        assert len(result) == 2
        assert result['frame'].tolist() == [0, 1]
        assert all(isinstance(points, np.ndarray) for points in result['points'])

        empty = cvat.new_df()
        assert (
            cvat.apply_mask_processing2df(
                empty,
                (10, 10),
                _identity_masks,
            )
            is empty
        )

    def test_apply_mask_processing2df_bool_mask(self) -> None:
        """Булева маска после обработки снова векторизуется в контур."""
        df = make_df([polygon_row()])
        result = cvat.apply_mask_processing2df(df, (20, 20), lambda masks: masks)
        assert len(result) == 1
        points = result['points'].iloc[0]
        assert isinstance(points, np.ndarray)
        assert points.size >= 6

    def test_apply_mask_processing2df_none_points(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Если маска не векторизуется, points становится None."""
        monkeypatch.setattr(
            cvat.CVATPoints,
            'from_mask',
            classmethod(lambda cls, mask: None),
        )
        df = make_df([polygon_row()])
        result = cvat.apply_mask_processing2df(df, (20, 20), lambda masks: masks)
        assert result.iloc[0]['points'] is None

    def test_df2img(self) -> None:
        """Все сегменты рисуются на изображении в заданных цветах."""
        df = make_df(
            [
                polygon_row(points=square(2, 2)),
                polygon_row(
                    label='box',
                    type='rectangle',
                    points=[10.0, 10.0, 15.0, 15.0],
                ),
            ],
        )
        img = cvat.df2img(df, {'car': (255, 0, 0), 'box': (0, 255, 0)}, (20, 20))
        assert img.shape == (20, 20, 3)
        assert img.any()
        provided: np.ndarray = np.zeros((20, 20, 3), np.uint8)
        result = cvat.df2img(
            df,
            {'car': (1, 2, 3), 'box': (4, 5, 6)},
            (20, 20),
            provided,
        )
        assert result.shape == provided.shape
        assert result.any()
        # draw() копирует изображение, поэтому исходный массив не меняется.
        assert result is not provided
        assert not provided.any()

    def test_df2img_exact_pixels_and_empty(self) -> None:
        """Цвета пикселей и пустой df соответствуют исходному поведению."""
        polygon_df = make_df(
            [
                polygon_row(
                    label='cat',
                    type='polygon',
                    points=[2.0, 2.0, 8.0, 2.0, 8.0, 8.0, 2.0, 8.0],
                ),
            ],
        )
        img = cvat.df2img(polygon_df, {'cat': (10, 20, 30)}, (10, 10))
        assert img.shape == (10, 10, 3)
        assert img.dtype == np.uint8
        assert img[5, 5].tolist() == [10, 20, 30]
        assert img[0, 0].tolist() == [0, 0, 0]

        rect_df = make_df(
            [
                polygon_row(
                    label='box',
                    type='rectangle',
                    points=[2.0, 2.0, 8.0, 8.0],
                ),
            ],
        )
        base: np.ndarray = np.zeros((10, 10, 3), dtype=np.uint8)
        result = cvat.df2img(rect_df, {'box': (1, 2, 3)}, (10, 10), img=base)
        assert not base.any()
        assert result is not base
        assert result[2, 5].tolist() == [1, 2, 3]

        empty_base: np.ndarray = np.ones((4, 5, 3), dtype=np.uint8)
        assert cvat.df2img(cvat.new_df(), {}, (4, 5), img=empty_base) is empty_base
        created = cvat.df2img(cvat.new_df(), {}, (4, 5))
        assert created.shape == (4, 5, 3)
        assert not created.any()

    def test_subtask_shapes2tracks_signature_bug(self) -> None:
        """Старая версия падает на get_column_ind с одним аргументом."""
        df = make_df([polygon_row(frame=0, true_frame=0)])
        with pytest.raises(TypeError, match='get_column_ind'):
            cvat.subtask_shapes2tracks((df, 'single.png', {0: 0}), desc=None)

    @staticmethod
    def _fake_iou(
        masks1: Any,
        masks2: Any = None,
        desc: Any = None,
        num_procs: Any = 0,
        **kwargs: Any,
    ) -> np.ndarray:
        """Псевдо-IoU: единица только для совпадающих растров."""
        masks2 = masks1 if masks2 is None else masks2
        matrix: np.ndarray = np.zeros((len(masks1), len(masks2)))
        for ind1, mask1 in enumerate(masks1):
            for ind2, mask2 in enumerate(masks2):
                matrix[ind1, ind2] = float(np.array_equal(mask1.array, mask2.array))
        return matrix

    @staticmethod
    def _overlap_iou(
        masks1: Any,
        masks2: Any = None,
        desc: Any = None,
        num_procs: Any = 0,
        **kwargs: Any,
    ) -> np.ndarray:
        """Настоящий IoU по булевым растрам для выбора лучшей пары."""
        masks2 = masks1 if masks2 is None else masks2
        matrix: np.ndarray = np.zeros((len(masks1), len(masks2)))
        for ind1, mask1 in enumerate(masks1):
            for ind2, mask2 in enumerate(masks2):
                intersection = np.logical_and(mask1.array, mask2.array).sum()
                union = np.logical_or(mask1.array, mask2.array).sum()
                matrix[ind1, ind2] = intersection / union if union else 0
        return matrix

    def test_subtask_shapes2tracks_links_shapes(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """После подмены старого get_column_ind формы связываются в трек."""
        monkeypatch.setattr(
            cvat,
            'get_column_ind',
            lambda column: list(cvat.df_columns_type).index(column),
        )
        monkeypatch.setattr(cvat, 'build_masks_IoU_matrix', self._fake_iou)
        files = [make_image(tmp_path / f'{ind}.png') for ind in range(3)]
        df = make_df([polygon_row(frame=frame, true_frame=frame) for frame in range(3)])
        result = cvat.subtask_shapes2tracks(
            (df, files, {0: 0, 1: 1, 2: 2}),
            depth=2,
            minIoU=0.3,
            desc=None,
            num_procs=1,
            memory_saving=False,
        )
        tracked = result[0]
        assert len(tracked) == 3
        assert set(tracked['track_id']) == {0}

    def test_subtask_shapes2tracks_links_to_previous_frame(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Связь может прийти из более раннего кадра, чем предыдущий."""
        monkeypatch.setattr(
            cvat,
            'get_column_ind',
            lambda column: list(cvat.df_columns_type).index(column),
        )
        monkeypatch.setattr(cvat, 'build_masks_IoU_matrix', self._overlap_iou)
        files = [make_image(tmp_path / f'{ind}.png') for ind in range(3)]
        df = make_df(
            [
                polygon_row(frame=0, true_frame=0, points=square(1, 1)),
                polygon_row(frame=1, true_frame=1, points=square(1.5, 1.5)),
                polygon_row(frame=2, true_frame=2, points=square(1.5, 1.5)),
            ],
        )
        result = cvat.subtask_shapes2tracks(
            (df, files, {0: 0, 1: 1, 2: 2}),
            depth=2,
            minIoU=0.3,
            desc=None,
            num_procs=1,
            memory_saving=False,
        )
        result_df = result[0]
        assert len(result_df) == 3
        assert set(result_df['track_id']) == {0}

    def test_subtask_shapes2tracks_cut_tails_and_untracked(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """cut_tails создаёт скрытое продолжение, untracked можно оставить."""
        monkeypatch.setattr(
            cvat,
            'get_column_ind',
            lambda column: list(cvat.df_columns_type).index(column),
        )
        monkeypatch.setattr(cvat, 'build_masks_IoU_matrix', self._fake_iou)
        files = [make_image(tmp_path / f'{ind}.png') for ind in range(3)]
        df = make_df(
            [
                polygon_row(frame=0, true_frame=0, points=square(1, 1)),
                polygon_row(frame=1, true_frame=1, points=square(1, 1)),
                polygon_row(frame=2, true_frame=2, points=square(10, 10)),
            ],
        )
        result = cvat.subtask_shapes2tracks(
            (df, files, {0: 0, 1: 1, 2: 2}),
            depth=2,
            minIoU=0.3,
            desc=None,
            num_procs=1,
            cut_tails=True,
            drop_untracked_shapes=False,
            memory_saving=False,
        )
        result_df = result[0]
        # Старый код записывает outside строкой "1" (закрепляем баг).
        outside_mask = result_df['outside'].astype(str).isin(['True', '1'])
        assert outside_mask.any()
        assert any(result_df['track_id'].isna())
        closure = result_df[outside_mask].iloc[0]
        assert closure['frame'] == 2
        assert 'tacker' in closure['source']

    def test_subtask_shapes2tracks_existing_track_range(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """При существующих треках новые номера начинаются с максимума."""
        monkeypatch.setattr(
            cvat,
            'get_column_ind',
            lambda column: list(cvat.df_columns_type).index(column),
        )
        monkeypatch.setattr(cvat, 'build_masks_IoU_matrix', self._fake_iou)
        files = [make_image(tmp_path / f'{ind}.png') for ind in range(2)]
        df = make_df(
            [
                polygon_row(
                    frame=0,
                    true_frame=0,
                    label='unlabeled',
                    points=square(1, 1),
                ),
                polygon_row(
                    frame=0,
                    true_frame=0,
                    label='car',
                    track_id=3,
                    points=square(10, 10),
                ),
                polygon_row(
                    frame=1,
                    true_frame=1,
                    label='unlabeled',
                    points=square(1, 1),
                ),
            ],
        )
        result = cvat.subtask_shapes2tracks(
            (df, files, {0: 0, 1: 1}),
            depth=1,
            minIoU=0.3,
            desc=None,
            num_procs=1,
            memory_saving=False,
        )
        # Уже размеченный трек остаётся, а форма без трека — нет.
        assert set(result[0]['track_id']) == {3}

    def test_subtask_shapes2tracks_cut_tails_skips_survived_and_untracked(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """cut_tails не трогает доживший трек и формы без track_id."""
        monkeypatch.setattr(
            cvat,
            'get_column_ind',
            lambda column: list(cvat.df_columns_type).index(column),
        )
        monkeypatch.setattr(cvat, 'build_masks_IoU_matrix', self._fake_iou)
        files = [make_image(tmp_path / f'{ind}.png') for ind in range(4)]
        df = make_df(
            [
                polygon_row(frame=0, true_frame=0, label='car', points=square(1, 1)),
                polygon_row(frame=0, true_frame=0, label='car', points=square(10, 10)),
                polygon_row(
                    frame=1,
                    true_frame=1,
                    label='unlabeled',
                    points=square(1, 1),
                ),
                polygon_row(
                    frame=1,
                    true_frame=1,
                    label='unlabeled',
                    points=square(10, 10),
                ),
                polygon_row(
                    frame=2,
                    true_frame=2,
                    label='unlabeled',
                    points=square(1, 1),
                ),
                polygon_row(
                    frame=2,
                    true_frame=2,
                    label='unlabeled',
                    points=square(10, 10),
                ),
                polygon_row(
                    frame=2,
                    true_frame=2,
                    label='unlabeled',
                    points=square(20, 20),
                ),
                polygon_row(
                    frame=3,
                    true_frame=3,
                    label='unlabeled',
                    points=square(1, 1),
                ),
            ],
        )
        result = cvat.subtask_shapes2tracks(
            (df, files, {0: 0, 1: 1, 2: 2, 3: 3}),
            depth=3,
            minIoU=0.3,
            desc=None,
            num_procs=1,
            cut_tails=True,
            drop_untracked_shapes=False,
            memory_saving=False,
        )
        result_df = result[0]
        outside_mask = result_df['outside'].astype(str).isin(['True', '1'])
        assert outside_mask.sum() == 1
        closure = result_df[outside_mask].iloc[0]
        assert closure['frame'] == 3
        assert closure['track_id'] == 1
        # Форма без трека осталась в среднем кадре.
        assert result_df.loc[result_df['frame'] == 2, 'track_id'].isna().any()
        assert len(result_df) == 9

    def test_subtask_shapes2tracks_drops_duplicate_track_link(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Второй сегмент, претендующий на тот же трек, отбрасывается."""
        monkeypatch.setattr(
            cvat,
            'get_column_ind',
            lambda column: list(cvat.df_columns_type).index(column),
        )
        monkeypatch.setattr(cvat, 'build_masks_IoU_matrix', self._overlap_iou)
        files = [make_image(tmp_path / f'{ind}.png') for ind in range(3)]
        df = make_df(
            [
                polygon_row(frame=0, true_frame=0, label='car', points=square(1, 1)),
                polygon_row(
                    frame=1,
                    true_frame=1,
                    label='unlabeled',
                    points=square(2, 2),
                ),
                polygon_row(
                    frame=2,
                    true_frame=2,
                    label='unlabeled',
                    points=square(1, 1),
                ),
                polygon_row(
                    frame=2,
                    true_frame=2,
                    label='unlabeled',
                    points=square(2, 2),
                ),
            ],
        )
        result = cvat.subtask_shapes2tracks(
            (df, files, {0: 0, 1: 1, 2: 2}),
            depth=2,
            minIoU=0.3,
            desc=None,
            num_procs=1,
            memory_saving=False,
        )
        result_df = result[0]
        # Обе формы второго кадра связались с треком 0, поэтому вторая
        # осталась без трека и была выброшена.
        assert len(result_df) == 3
        assert set(result_df['track_id']) == {0}

    def test_tracks_shapes_handles_duplicates_and_unmatched(self) -> None:
        """Трекинг связывает формы, отбрасывает дубликаты и нулевые связи."""
        df = _make_shapes_df(
            [
                _row(None, 'car', 0, 10),
                _row(None, 'unlabeled', 0, 10),
                _row(None, 'unlabeled', 1, 11),
                _row(None, 'bus', 1, 11),
                _row(None, 'unlabeled', 2, 12),
                _row(None, 'bus', 2, 12),
            ],
        )
        matrices = {
            (0, 1): [[0.9, 0.1], [0.2, 0.3]],
            (0, 2): [[0.8, 0.0], [0.0, 0.0]],
            (1, 2): [[0.0, 0.7], [0.0, 0.0]],
        }
        factory = _MaskFactory(matrices)
        subtask = (df, 'video.mp4', {0: 10, 1: 11, 2: 12})
        with _subtask_env(factory) as buffer:
            result, file, true_frames = cvat.subtask_shapes2tracks(
                subtask,
                depth=2,
                desc=None,
                num_procs=1,
            )
        assert file == 'video.mp4'
        assert true_frames == {0: 10, 1: 11, 2: 12}
        assert list(result['track_id']) == [0, 0, 0]
        assert list(result['label']) == ['car', 'car', 'car']
        assert list(result['frame']) == [0, 1, 2]
        assert list(result['true_frame']) == [10, 11, 12]
        assert buffer.frames == [0, 1, 2]
        assert factory.calls == [
            (0, 2, True),
            (1, 2, True),
            (2, 2, True),
        ]
        assert all(mask.rectangle_calls == 0 for mask in factory.created_masks)
        assert all(mask.area_calls == 0 for mask in factory.created_masks)

    def test_memory_saving_false_indexes_masks_and_keeps_untracked(self) -> None:
        """Без экономии памяти маски индексируются, а untracked остаются."""
        df = _make_shapes_df(
            [
                _row(3, 'existing', 0, 10),
                _row(None, 'car', 0, 10),
                _row(None, 'unlabeled', 0, 10),
            ],
        )
        factory = _MaskFactory({})
        subtask = (df, 'video.mp4', {0: 10})
        with _subtask_env(factory):
            result, _file, _true_frames = cvat.subtask_shapes2tracks(
                subtask,
                memory_saving=False,
                drop_untracked_shapes=False,
                desc=None,
                num_procs=1,
            )
        assert list(result['track_id'][:2]) == [3, 3]
        assert result['track_id'].iloc[2] is None
        assert list(result['label']) == ['existing', 'car', 'unlabeled']
        assert factory.calls == [(0, 2, False)]
        assert [mask.rectangle_calls for mask in factory.created_masks] == [1, 1]
        assert [mask.area_calls for mask in factory.created_masks] == [1, 1]

    def test_cut_tails_adds_outside_stub_for_lost_track(self) -> None:
        """Обрезание хвостов добавляет outside-заглушку потерянному треку."""
        df = _make_shapes_df(
            [
                _row(None, 'car', 0, 10),
                _row(None, 'bus', 0, 10),
                _row(None, 'unlabeled', 0, 10),
                _row(None, 'unlabeled', 1, 11),
                _row(None, 'unlabeled', 1, 11),
                _row(None, 'unlabeled', 1, 11),
                _row(None, 'unlabeled', 2, 12),
            ],
        )
        matrices = {
            (0, 1): [[0.9, 0.0, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, 0.0]],
            (0, 2): [[0.0], [0.0], [0.0]],
            (1, 2): [[0.95], [0.0], [0.0]],
        }
        factory = _MaskFactory(matrices)
        subtask = (df, 'video.mp4', {0: 10, 1: 11, 2: 12})
        with _subtask_env(factory):
            result, _file, _true_frames = cvat.subtask_shapes2tracks(
                subtask,
                depth=2,
                cut_tails=True,
                drop_untracked_shapes=False,
                desc=None,
                num_procs=1,
            )
        assert list(result['label']) == [
            'car',
            'bus',
            'unlabeled',
            'car',
            'bus',
            'unlabeled',
            'car',
            'bus',
        ]
        assert list(result['track_id'])[:6] == [0, 1, None, 0, 1, None]
        assert list(result['track_id'])[6:] == [0, 1]
        stub = result.iloc[-1]
        assert stub['frame'] == 2
        assert stub['true_frame'] == 12
        assert str(stub['outside']) == '1'
        assert stub['source'] == 'manual + tacker'

    def test_empty_true_frames_raises_indexerror(self) -> None:
        """Пустой словарь кадров приводит к IndexError на shape_dfs[0]."""
        df = cvat.new_df()
        factory = _MaskFactory({})
        with _subtask_env(factory), pytest.raises(IndexError):
            cvat.subtask_shapes2tracks(
                (df, 'video.mp4', {}),
                desc=None,
                num_procs=1,
            )

    def test_depth_zero_raises_value_error_on_empty_vstack(self) -> None:
        """Нулевая глубина не даёт предыдущих кадров для vstack."""
        df = _make_shapes_df(
            [
                _row(None, 'car', 0, 10),
                _row(None, 'unlabeled', 1, 11),
            ],
        )
        factory = _MaskFactory({})
        with _subtask_env(factory), pytest.raises(ValueError, match='at least'):
            cvat.subtask_shapes2tracks(
                (df, 'video.mp4', {0: 10, 1: 11}),
                depth=0,
                desc=None,
                num_procs=1,
            )

    def test_bidirectional_subtask_shapes2tracks(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Ключевой кадр в середине связывает формы в обе стороны."""
        monkeypatch.setattr(
            cvat,
            'get_column_ind',
            lambda column: list(cvat.df_columns_type).index(column),
        )
        monkeypatch.setattr(
            cvat,
            'build_masks_IoU_matrix',
            lambda masks1, masks2=None, desc=None, num_procs=0: np.ones(
                (len(masks1), len(masks2 or masks1)),
            ),
        )
        files = [make_image(tmp_path / f'{ind}.png') for ind in range(3)]
        df = make_df(
            [
                polygon_row(
                    frame=0,
                    true_frame=0,
                    label='unlabeled',
                    points=square(1, 1),
                ),
                polygon_row(frame=1, true_frame=1, label='car', points=square(1, 1)),
                polygon_row(
                    frame=2,
                    true_frame=2,
                    label='unlabeled',
                    points=square(1, 1),
                ),
            ],
        )
        result = cvat.bidirectional_subtask_shapes2tracks(
            (df, files, {0: 0, 1: 1, 2: 2}),
            depth=2,
            minIoU=0.3,
            desc='bidirectional',
            num_procs=1,
        )
        result_df = result[0]
        assert set(result_df['frame']) == {0, 1, 2}
        assert set(result_df['track_id']) == {0}
        assert result_df.loc[result_df['frame'] == 1, 'label'].iloc[0] == 'car'

    def test_bidirectional_subtask_shapes2tracks_without_desc(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Без desc направления запускаются без уточнения имени."""
        monkeypatch.setattr(
            cvat,
            'get_column_ind',
            lambda column: list(cvat.df_columns_type).index(column),
        )
        monkeypatch.setattr(
            cvat,
            'build_masks_IoU_matrix',
            lambda masks1, masks2=None, desc=None, num_procs=0: np.ones(
                (len(masks1), len(masks2 or masks1)),
            ),
        )
        files = [make_image(tmp_path / f'{ind}.png') for ind in range(3)]
        df = make_df(
            [
                polygon_row(frame=0, true_frame=0, label='unlabeled'),
                polygon_row(frame=1, true_frame=1, label='car'),
                polygon_row(frame=2, true_frame=2, label='unlabeled'),
            ],
        )
        result = cvat.bidirectional_subtask_shapes2tracks(
            (df, files, {0: 0, 1: 1, 2: 2}),
            depth=2,
            minIoU=0.3,
            desc=None,
            num_procs=1,
        )
        assert set(result[0]['track_id']) == {0}

    def test_bidirectional_subtask_shapes2tracks_first_key(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Ключевой первый кадр — частный случай обычного трекинга."""
        monkeypatch.setattr(
            cvat,
            'get_column_ind',
            lambda column: list(cvat.df_columns_type).index(column),
        )
        monkeypatch.setattr(
            cvat,
            'build_masks_IoU_matrix',
            lambda masks1, masks2=None, desc=None, num_procs=0: np.ones(
                (len(masks1), len(masks2 or masks1)),
            ),
        )
        files = [make_image(tmp_path / f'{ind}.png') for ind in range(2)]
        df = make_df(
            [
                polygon_row(frame=0, true_frame=0, label='car'),
                polygon_row(frame=1, true_frame=1, label='unlabeled'),
            ],
        )
        result = cvat.bidirectional_subtask_shapes2tracks(
            (df, files, {0: 0, 1: 1}),
            depth=1,
            minIoU=0.3,
            desc=None,
            num_procs=1,
        )
        assert set(result[0]['label']) == {'car'}

    def test_bidirectional_subtask_shapes2tracks_requires_single_key(self) -> None:
        """Больше одного ключевого кадра не поддерживается (assert)."""
        df = make_df(
            [
                polygon_row(frame=0, true_frame=0, label='car'),
                polygon_row(frame=1, true_frame=1, label='bus'),
            ],
        )
        with pytest.raises(AssertionError):
            cvat.bidirectional_subtask_shapes2tracks(
                (df, 'file.png', {0: 0, 1: 1}),
                desc=None,
            )

    def test_bidirectional_raises_without_key_frame(self) -> None:
        """Без кадра с размеченными объектами срабатывает assert."""
        df = _make_shapes_df(
            [
                _row(None, 'unlabeled', 0, 10),
                _row(None, 'unlabeled', 1, 11),
            ],
        )
        with pytest.raises(AssertionError):
            cvat.bidirectional_subtask_shapes2tracks(
                (df, 'video.mp4', {0: 10, 1: 11}),
            )

    def test_bidirectional_key_frame_first_delegates_without_filtering(
        self,
    ) -> None:
        """Первый ключевой кадр передаёт исходную подзадачу без фильтрации."""
        df = _make_shapes_df(
            [
                _row(None, 'car', 0, 10),
                _row(None, 'unlabeled', 0, 10),
                _row(None, 'unlabeled', 1, 11),
            ],
        )
        matrices = {(0, 1): [[0.9], [0.0]]}
        factory = _MaskFactory(matrices)
        subtask = (df, 'video.mp4', {0: 10, 1: 11})
        with _subtask_env(factory):
            result, file, true_frames = cvat.bidirectional_subtask_shapes2tracks(
                subtask,
                depth=2,
                drop_untracked_shapes=False,
                desc=None,
                num_procs=1,
            )
        assert file == 'video.mp4'
        assert true_frames == {0: 10, 1: 11}
        assert list(result['label']) == ['car', 'unlabeled', 'car']
        assert result['track_id'].iloc[0] == 0
        assert result['track_id'].iloc[1] is None
        assert result['track_id'].iloc[2] == 0

    def test_bidirectional_tracks_in_both_directions_from_middle_key_frame(
        self,
    ) -> None:
        """Трекинг идёт от среднего ключевого кадра в обе стороны."""
        df = _make_shapes_df(
            [
                _row(None, 'unlabeled', 0, 10),
                _row(None, 'car', 1, 11),
                _row(None, 'unlabeled', 1, 11),
                _row(None, 'unlabeled', 2, 12),
            ],
        )
        matrices = {(1, 2): [[0.9]], (0, 1): [[0.9]]}
        factory = _MaskFactory(matrices)
        subtask = (df, 'video.mp4', {0: 10, 1: 11, 2: 12})
        with _subtask_env(factory) as buffer:
            result, file, true_frames = cvat.bidirectional_subtask_shapes2tracks(
                subtask,
                depth=2,
                desc='',
                num_procs=1,
            )
        assert file == 'video.mp4'
        assert true_frames == {0: 10, 1: 11, 2: 12}
        assert list(result['frame']) == [0, 1, 2]
        assert list(result['true_frame']) == [10, 11, 12]
        assert list(result['label']) == ['car', 'car', 'car']
        assert list(result['track_id']) == [0, 0, 0]
        assert buffer.frames == [1, 2, 0, 1]

    def test_bidirectional_key_frame_last_and_nonempty_desc(self) -> None:
        """Ключевой кадр в конце и непустой desc проходят обе ветки."""
        df = _make_shapes_df(
            [
                _row(None, 'unlabeled', 0, 10),
                _row(None, 'car', 1, 11),
            ],
        )
        matrices = {(0, 1): [[0.9]]}
        factory = _MaskFactory(matrices)
        subtask = (df, 'video.mp4', {0: 10, 1: 11})
        with _subtask_env(factory):
            result, file, true_frames = cvat.bidirectional_subtask_shapes2tracks(
                subtask,
                depth=1,
                desc='Трекинг',
                num_procs=1,
            )
        assert file == 'video.mp4'
        assert true_frames == {0: 10, 1: 11}
        assert list(result['frame']) == [0, 1]
        assert list(result['true_frame']) == [10, 11]
        assert list(result['label']) == ['car', 'car']
        assert list(result['track_id']) == [0, 0]

    def test_tasks2_train_val_test_other(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Раскладывает задачи по сабсетам и печатает неоднозначные."""

        def write_task_dir(base: Path, name: str, subset: str) -> Path:
            """Создаёт папку задачи с файлом task.json."""
            task_dir = base / name
            task_dir.mkdir(parents=True, exist_ok=True)
            write_json(
                task_dir / 'task.json',
                {'subset': subset, 'name': name},
            )
            return task_dir

        train_dir = write_task_dir(tmp_path, 'train_task', 'Train')
        val_dir = write_task_dir(tmp_path, 'val_task', 'Validation')
        test_dir = write_task_dir(tmp_path, 'test_task', 'TEST')
        other1_dir = write_task_dir(tmp_path, 'other1', 'custom')
        other2_dir = write_task_dir(tmp_path, 'other2', 'custom')
        misc_dir = write_task_dir(tmp_path, 'misc', 'misc')

        train_task = [
            _subtask(
                [
                    str(train_dir / 'images' / 'a.jpg'),
                    str(train_dir / 'images' / 'b.jpg'),
                ],
            ),
            _subtask(
                (
                    str(train_dir / 'images' / 'c.jpg'),
                    str(train_dir / 'images' / 'd.jpg'),
                ),
            ),
            _subtask({str(train_dir / 'images' / 'e.jpg')}),
            _subtask(str(train_dir / 'images' / 's.jpg')),
            _subtask(train_dir / 'images' / 'p.jpg'),
        ]
        val_task = [_subtask(str(val_dir / 'images' / 'v.jpg'))]
        test_task = [_subtask(str(test_dir / 'images' / 't.jpg'))]
        other1_task = [_subtask(str(other1_dir / 'images' / 'o.jpg'))]
        other2_task = [_subtask(str(other2_dir / 'images' / 'o.jpg'))]
        misc_task = [_subtask(str(misc_dir / 'images' / 'm.jpg'))]

        tasks = [
            train_task,
            val_task,
            test_task,
            other1_task,
            other2_task,
            misc_task,
        ]
        result = cvat.tasks2_train_val_test_other(tasks)
        train_tasks, val_tasks, test_tasks, other_tasks = result

        assert len(train_tasks) == 1
        assert train_tasks[0] is train_task
        assert len(val_tasks) == 1
        assert val_tasks[0] is val_task
        assert len(test_tasks) == 1
        assert test_tasks[0] is test_task
        assert other_tasks == {
            'custom': [other1_task, other2_task],
            'misc': [misc_task],
        }
        output = capsys.readouterr().out
        assert output.count('Неоднозначная подвыборка') == 3
        assert '"custom"' in output
        assert '"misc"' in output

    def test_tasks2_train_val_test_other_rejects_mixed_dirs(
        self,
        tmp_path: Path,
    ) -> None:
        """Файлы одной задачи должны лежать в одной папке задачи."""
        file1 = make_image(tmp_path / 'one' / 'data' / 'image.png')
        file2 = make_image(tmp_path / 'two' / 'data' / 'image.png')
        task = [(make_df(), file1, {0: 0}), (make_df(), [file2], {0: 0})]
        with pytest.raises(AssertionError):
            cvat.tasks2_train_val_test_other([task])

    def test_tasks2_train_val_test_other_rejects_path_without_string_files(
        self,
    ) -> None:
        """Path вместо str не попадает в task_dirs и ломает assert."""
        task = [_subtask(Path('/data/one/images/a.jpg'))]
        with pytest.raises(AssertionError):
            cvat.tasks2_train_val_test_other([task])

    def test_tasks2_train_val_test_other_missing_task_json(
        self,
        tmp_path: Path,
    ) -> None:
        """Отсутствие task.json приводит к FileNotFoundError."""
        task_dir = tmp_path / 'missing'
        task = [_subtask(str(task_dir / 'images' / 'a.jpg'))]
        with pytest.raises(FileNotFoundError):
            cvat.tasks2_train_val_test_other([task])

    def test_flat_tasks(self) -> None:
        """Группирует подзадачи по файлу, преобразуя список в кортеж."""
        df_a, df_b, df_c, df_d, df_e = (object() for _ in range(5))
        sub_a = (df_a, ['/v/a.jpg', '/v/b.jpg'], {'id': 'a'})
        sub_b = (df_b, ('/v/a.jpg', '/v/b.jpg'), {'id': 'b'})
        sub_c = (df_c, '/v/c.jpg', {'id': 'c'})
        sub_d = (df_d, ['/v/a.jpg', '/v/b.jpg'], {'id': 'd'})
        sub_e = (df_e, '/v/c.jpg', {'id': 'e'})
        tasks = [
            [sub_a, sub_c],
            [sub_b, sub_e],
            [sub_d],
        ]
        result = cvat.flat_tasks(tasks)
        assert result == [[sub_a, sub_b, sub_d], [sub_c, sub_e]]

    def test_flat_tasks_empty(self) -> None:
        """Пустой список задач и пустая задача дают пустой результат."""
        assert cvat.flat_tasks([]) == []
        sub: tuple[object, str, dict[str, int]] = (object(), '/v/a.jpg', {})
        assert cvat.flat_tasks([[], [sub]]) == [[sub]]

    def test_sort_tasks_by_len(self) -> None:
        """Сортирует задачи по числу кадров и переставляет extra-списки."""
        tasks = [
            _task_with_frames(1),
            _task_with_frames(3),
            _task_with_frames(0),
            _task_with_frames(2),
        ]
        labels = ['a', 'b', 'c', 'd']
        numbers = [10, 20, 30, 40]
        result = cvat.sort_tasks_by_len(tasks, labels, numbers)
        task_lens, sorted_tasks, sorted_labels, sorted_numbers = result
        assert task_lens == [3, 2, 1, 0]
        assert sorted_tasks == [tasks[1], tasks[3], tasks[0], tasks[2]]
        assert sorted_labels == ['b', 'd', 'a', 'c']
        assert sorted_numbers == [20, 40, 10, 30]

    def test_sort_tasks_by_len_empty_with_extras(self) -> None:
        """На пустом списке задач возвращаются пустые списки аргументов."""
        result = cvat.sort_tasks_by_len([], ['x'], [1])
        assert result == ([], [], [], [])

    def test_drop_bbox_labled_cvat_tasks(self) -> None:
        """Удаляет подзадачи с маркером bbox и пустые после фильтрации."""
        keep1 = _subtask('/data/seg/images/a.jpg')
        keep2 = _subtask(('/data/seg/images/b.jpg',))
        drop1 = _subtask(f'/data/{_BBOX_MARKER}/images/c.jpg')
        drop2 = _subtask(f'/data/seg/{_BBOX_MARKER}/d.jpg')
        mixed_task = [keep1, drop1, keep2]
        bbox_task = [drop1, drop2]
        keep_task = [keep2]
        empty_task: list[tuple[pd.DataFrame, object, dict[int, int]]] = []
        result = cvat.drop_bbox_labled_cvat_tasks(
            [mixed_task, bbox_task, keep_task, empty_task],
        )
        assert result == [[keep1, keep2], [keep2]]
        assert cvat.drop_bbox_labled_cvat_tasks([]) == []

    def test_crop_df_labels(self) -> None:
        """Rectangle/polygon/ellipse/polyline режутся и становятся rectangle."""
        df = _make_tiles_df(
            {'label': 'rect', 'type': 'rectangle', 'points': [0, 0, 10, 10]},
            {
                'label': 'poly',
                'type': 'polygon',
                'points': [0, 0, 20, 0, 20, 20, 0, 20],
            },
            {'label': 'ellipse', 'type': 'ellipse', 'points': [10, 10, 5, 6]},
            {'label': 'line', 'type': 'polyline', 'points': [2, 2, 8, 8]},
        )

        result = cvat.crop_df_labels(df, [2, 2, 8, 8], 0.0)

        assert result is not df
        assert result['label'].tolist() == ['rect', 'poly', 'ellipse', 'line']
        assert result['type'].tolist() == ['rectangle'] * 4
        expected_points = [
            [0, 0, 6, 6],
            [0, 0, 6, 6],
            [3, 4, 6, 6],
            [0, 0, 6, 6],
        ]
        for actual, expected in zip(result['points'], expected_points, strict=True):
            np.testing.assert_array_equal(actual, expected)
        assert df['type'].tolist() == [
            'rectangle',
            'polygon',
            'ellipse',
            'polyline',
        ]
        assert df.iloc[0]['points'] == [0, 0, 10, 10]

    def test_crop_df_labels_area_part_threshold_and_boundary(self) -> None:
        """Порог отсекает долю меньше area_part_th, равенство сохраняется."""
        df = _make_tiles_df(
            {'label': 'r', 'type': 'rectangle', 'points': [0, 0, 10, 10]},
        )

        assert cvat.crop_df_labels(df, [2, 2, 8, 8], 0.5).empty
        kept = cvat.crop_df_labels(df, [0, 0, 5, 10], 0.5)
        assert len(kept) == 1
        np.testing.assert_array_equal(kept.iloc[0]['points'], [0, 0, 5, 10])
        assert cvat.crop_df_labels(df, [0, 0, 5, 10], 0.5001).empty

    def test_crop_df_labels_no_intersection_zero_area_and_empty_df(self) -> None:
        """Нет пересечения, нулевая площадь и пустой df отфильтровываются."""
        no_inter = _make_tiles_df(
            {'label': 'r', 'type': 'rectangle', 'points': [20, 20, 30, 30]},
        )
        assert cvat.crop_df_labels(no_inter, [0, 0, 10, 10], 0.0).empty

        zero_area = _make_tiles_df(
            {'label': 'z', 'type': 'rectangle', 'points': [2, 2, 2, 8]},
        )
        assert cvat.crop_df_labels(zero_area, [0, 0, 5, 5], 0.0).empty

        empty = cvat.new_df()
        result = cvat.crop_df_labels(empty, [0, 0, 5, 5], 0.5)
        assert result.empty
        assert list(result.columns) == list(cvat.new_df().columns)

    @pytest.mark.parametrize(
        ('row', 'match'),
        [
            (
                {'label': 'p', 'type': 'points', 'points': [5, 5]},
                'Неизвестный тип сегмента: points',
            ),
            (
                {'label': 't', 'type': 'tag', 'points': []},
                'Для конвертации тега в прямоугольник',
            ),
        ],
    )
    def test_crop_df_labels_unsupported_shape_types_raise(
        self,
        row: dict[str, object],
        match: str,
    ) -> None:
        """Типы points и tag не поддерживаются asrectangle и дают ValueError."""
        df = _make_tiles_df(row)

        with pytest.raises(ValueError, match=match):
            cvat.crop_df_labels(df, [0, 0, 5, 5], 0.0)

    def test_split_image_and_labels2tiles_small(self) -> None:
        """Маленькое изображение не режется, но метки обрезаются по границам."""
        image: np.ndarray = np.zeros((4, 5, 3), dtype=np.uint8)
        df = _make_tiles_df(
            {'label': 'keep', 'type': 'rectangle', 'points': [-1, -1, 3, 3]},
            {'label': 'drop', 'type': 'rectangle', 'points': [10, 10, 20, 20]},
        )

        tiles = cvat.split_image_and_labels2tiles(df, image)

        assert len(tiles) == 1
        tile_df, tile_image = tiles[0]
        assert tile_image is image
        assert tile_df['label'].tolist() == ['keep']
        np.testing.assert_array_equal(tile_df.iloc[0]['points'], [0, 0, 3, 3])

    def test_split_image_and_labels2tiles_large(self) -> None:
        """Большое изображение режется на 4 пересекающихся тайла 6x6."""
        image: np.ndarray = np.arange(10 * 10 * 3, dtype=np.uint8).reshape(
            (10, 10, 3),
        )
        df = _make_tiles_df(
            {'label': 'tl', 'type': 'rectangle', 'points': [0, 0, 5, 5]},
            {'label': 'br', 'type': 'rectangle', 'points': [5, 5, 9, 9]},
        )

        tiles = cvat.split_image_and_labels2tiles(
            df,
            image,
            max_im_size=(6, 6),
        )

        assert len(tiles) == 4
        bounds = [(0, 6, 0, 6), (0, 6, 4, 10), (4, 10, 0, 6), (4, 10, 4, 10)]
        for (_, tile_image), (y0, y1, x0, x1) in zip(
            tiles,
            bounds,
            strict=True,
        ):
            assert tile_image.shape == (6, 6, 3)
            np.testing.assert_array_equal(tile_image, image[y0:y1, x0:x1, :])

        assert tiles[0][0]['label'].tolist() == ['tl']
        np.testing.assert_array_equal(
            tiles[0][0].iloc[0]['points'],
            [0, 0, 5, 5],
        )
        assert tiles[1][0].empty
        assert tiles[2][0].empty
        assert tiles[3][0]['label'].tolist() == ['br']
        np.testing.assert_array_equal(
            tiles[3][0].iloc[0]['points'],
            [1, 1, 5, 5],
        )

    def test_split_image_and_labels2tiles_one_axis_smaller(self) -> None:
        """Если ось меньше max_im_size, шаг по ней равен нулю."""
        image: np.ndarray = np.arange(5 * 10 * 3, dtype=np.uint8).reshape(
            (5, 10, 3),
        )
        df = _make_tiles_df(
            {'label': 'r', 'type': 'rectangle', 'points': [0, 0, 10, 5]},
        )

        tiles = cvat.split_image_and_labels2tiles(
            df,
            image,
            max_im_size=(6, 6),
        )

        assert len(tiles) == 2
        np.testing.assert_array_equal(tiles[0][1], image[:, 0:6, :])
        np.testing.assert_array_equal(tiles[1][1], image[:, 4:10, :])
        for tile_df, _ in tiles:
            assert tile_df['label'].tolist() == ['r']
            assert tile_df['type'].tolist() == ['rectangle']
            np.testing.assert_array_equal(
                tile_df.iloc[0]['points'],
                [0, 0, 6, 5],
            )

    def test_fill_na_in_track_id_no_missing_returns_copy_unchanged(self) -> None:
        """Без пропусков возвращается копия исходного df без изменений."""
        df = _make_tiles_df(
            {'label': 'a', 'track_id': 1},
            {'label': 'b', 'track_id': 2},
        )

        result = cvat.fill_na_in_track_id(df)

        assert result is not df
        pd.testing.assert_frame_equal(result, df)
        assert cvat.fill_na_in_track_id(cvat.new_df()).empty

    def test_fill_na_in_track_id_all_missing_fills_sequential(self) -> None:
        """Если пропущены все track_id, они нумеруются с нуля подряд."""
        df = _make_tiles_df({'label': 'a'}, {'label': 'b'}, {'label': 'c'})

        result = cvat.fill_na_in_track_id(df)

        assert result['track_id'].tolist() == [0, 1, 2]
        assert df['track_id'].tolist() == [None, None, None]

    def test_fill_na_in_track_id_mixed_duplicate(self) -> None:
        """При смешанных значениях нумерация начинается с max, давая дубль."""
        df = _make_tiles_df(
            {'label': 'a', 'track_id': 0},
            {'label': 'b'},
            {'label': 'c', 'track_id': 2},
        )

        result = cvat.fill_na_in_track_id(df)

        assert result['track_id'].tolist() == [0, 2, 2]
        assert df['track_id'].tolist() == [0, None, 2]

    def test_fill_na_in_track_id_float_track_id_raises(self) -> None:
        """Вещественный максимальный track_id ломает range при заполнении."""
        df = _make_tiles_df(
            {'label': 'a', 'track_id': 1.0},
            {'label': 'b', 'track_id': np.nan},
        )

        with pytest.raises(
            TypeError,
            match="'float' object cannot be interpreted as an integer",
        ):
            cvat.fill_na_in_track_id(df)

    def test_fill_na_in_track_id_in_all_tasks(self) -> None:
        """Заполняет df во всех подзадачах, сохраняя файлы и true_frames."""
        df1 = _make_tiles_df({'label': 'a'}, {'label': 'b'})
        df2 = _make_tiles_df(
            {'label': 'c', 'track_id': 5},
            {'label': 'd', 'track_id': 6},
        )
        df3 = _make_tiles_df({'label': 'e'})
        task_tuple = (
            (df1, 'a.mp4', {1: 1}),
            (df2, ['b.mp4'], {2: 2}),
        )
        tasks = [task_tuple, [(df3, 'c.mp4', {3: 3})]]

        result = cvat.fill_na_in_track_id_in_all_tasks(tasks)

        assert len(result) == 2
        assert isinstance(result[0], list)
        assert result[0][0][0]['track_id'].tolist() == [0, 1]
        assert result[0][0][1] == 'a.mp4'
        assert result[0][0][2] == {1: 1}
        assert result[0][1][0]['track_id'].tolist() == [5, 6]
        assert result[0][1][1] == ['b.mp4']
        assert result[0][1][2] == {2: 2}
        assert result[1][0][0]['track_id'].tolist() == [0]
        assert df1['track_id'].tolist() == [None, None]
        assert cvat.fill_na_in_track_id_in_all_tasks([]) == []

    def test_sort_tasks(self) -> None:
        """Сортировка идёт по первому файлу первой подзадачи задачи."""
        df = cvat.new_df()
        task_b: list[tuple[pd.DataFrame, object, dict[int, int]]] = [
            (df, 'b.mp4', {}),
            (df, 'a.mp4', {}),
        ]
        task_a: list[tuple[pd.DataFrame, object, dict[int, int]]] = [
            (df, ['a.mp4', 'z.mp4'], {}),
        ]
        task_c: list[tuple[pd.DataFrame, object, dict[int, int]]] = [
            (df, ('c.mp4', 'd.mp4'), {}),
        ]
        tasks = [task_b, task_a, task_c]

        result = cvat.sort_tasks(tasks)

        assert result[0] is task_a
        assert result[1] is task_b
        assert result[2] is task_c
        assert tasks == [task_b, task_a, task_c]
        assert cvat.sort_tasks([]) == []

    def test_img_or_size2img_and_size_size_two(self) -> None:
        """Размер из 2 чисел создаёт пустое 2D-изображение."""
        img, imsize = cvat.img_or_size2img_and_size((4, 5))

        assert img.shape == (4, 5)
        assert img.dtype == np.uint8
        assert not img.any()
        assert isinstance(imsize, np.ndarray)
        np.testing.assert_array_equal(imsize, [4, 5])

    def test_img_or_size2img_and_size_size_three(self) -> None:
        """Размер из 3 чисел создаёт пустое 3D-изображение."""
        img, imsize = cvat.img_or_size2img_and_size([4, 5, 3])

        assert img.shape == (4, 5, 3)
        assert img.dtype == np.uint8
        assert not img.any()
        np.testing.assert_array_equal(imsize, [4, 5, 3])

    @pytest.mark.parametrize(
        ('shape', 'expected_imsize'),
        [
            ((4, 5), (4, 5)),
            ((4, 5, 3), (4, 5, 3)),
        ],
    )
    def test_img_or_size2img_and_size_image_array_preserved(
        self,
        shape: tuple[int, ...],
        expected_imsize: tuple[int, ...],
    ) -> None:
        """Готовое изображение возвращается копией, imsize равен его форме."""
        image: np.ndarray = np.arange(
            int(np.prod(shape)),
            dtype=np.uint8,
        ).reshape(shape)

        img, imsize = cvat.img_or_size2img_and_size(image)

        np.testing.assert_array_equal(img, image)
        assert imsize == expected_imsize
        assert isinstance(imsize, tuple)

    def test_img_or_size2img_and_size_small_2d_image_raises(self) -> None:
        """Изображение формы (1, 2) трактуется как размер и падает в zeros."""
        image: np.ndarray = np.array([[10, 20]], dtype=np.uint8)

        with pytest.raises(
            TypeError,
            match='only integer scalar arrays can be converted',
        ):
            cvat.img_or_size2img_and_size(image)

    def test_draw_df_frame_draws_all_shapes_and_skips_outside(self) -> None:
        """Все типы фигур рисуются цветами из словаря, outside пропускается."""
        df = _make_tiles_df(
            {
                'label': 'rect',
                'type': 'rectangle',
                'points': [2, 2, 8, 8],
                'outside': False,
            },
            {
                'label': 'poly',
                'type': 'polygon',
                'points': [2, 8, 8, 8, 8, 14, 2, 14],
                'outside': False,
            },
            {
                'label': 'ell',
                'type': 'ellipse',
                'points': [12, 12, 4, 4],
                'outside': False,
            },
            {
                'label': 'pts',
                'type': 'points',
                'points': [4, 16, 6, 16, 8, 16],
                'outside': False,
            },
            {
                'label': 'hidden',
                'type': 'rectangle',
                'points': [0, 0, 2, 2],
                'outside': True,
            },
        )
        label2color = {
            'rect': (0, 0, 255),
            'poly': (0, 255, 0),
            'ell': (255, 0, 0),
            'pts': (255, 255, 0),
        }
        img: np.ndarray = np.zeros((24, 24, 3), dtype=np.uint8)

        result = cvat.draw_df_frame(
            df,
            img,
            label2color=label2color,
            caption=True,
            thickness=1,
        )

        assert result.shape == (24, 24, 3)
        assert result.dtype == np.uint8
        assert result.any()
        assert not img.any()

    @pytest.mark.parametrize('shape', [(12, 12), (12, 12, 1), (12, 12, 3)])
    def test_draw_df_frame_auto_color_for_image_shapes(
        self,
        shape: tuple[int, ...],
    ) -> None:
        """Автовыбор цвета учитывает 2D, одноканальное и цветное изображение."""
        df = _make_tiles_df(
            {
                'label': 'cat',
                'type': 'rectangle',
                'points': [2, 2, 8, 8],
                'outside': False,
            },
        )
        img: np.ndarray = np.zeros(shape, dtype=np.uint8)

        result = cvat.draw_df_frame(
            df,
            img,
            label2color=None,
            caption=False,
            thickness=1,
        )

        assert result.shape == shape
        assert result.dtype == np.uint8
        assert result.any()

    def test_draw_df_frame_empty_df_returns_image_unchanged(self) -> None:
        """Пустой датафрейм не изменяет изображение."""
        img: np.ndarray = np.zeros((10, 10, 3), dtype=np.uint8)

        result = cvat.draw_df_frame(
            cvat.new_df(),
            img,
            label2color=None,
            caption=False,
            thickness=1,
        )

        np.testing.assert_array_equal(result, img)

    def test_draw_df_frame_default_thickness_none_raises(self) -> None:
        """Оставленный по умолчанию thickness=None ломает отрисовку polygon."""
        df = _make_tiles_df(
            {
                'label': 'poly',
                'type': 'polygon',
                'points': [1, 1, 5, 1, 5, 5, 1, 5],
                'outside': False,
            },
        )
        img: np.ndarray = np.zeros((10, 10, 3), dtype=np.uint8)

        with pytest.raises(
            TypeError,
            match='not supported between instances of',
        ):
            cvat.draw_df_frame(df, img)

    def test_draw_df_frame_missing_label_raises_key_error(self) -> None:
        """Отсутствие метки в label2color приводит к KeyError."""
        df = _make_tiles_df(
            {
                'label': 'cat',
                'type': 'rectangle',
                'points': [1, 1, 5, 5],
                'outside': False,
            },
        )
        img: np.ndarray = np.zeros((10, 10, 3), dtype=np.uint8)

        with pytest.raises(KeyError, match='cat'):
            cvat.draw_df_frame(
                df,
                img,
                label2color={'dog': (0, 0, 0)},
                caption=False,
                thickness=1,
            )

    def test_ergonomic_draw_df_frame_color_image_all_shapes(self) -> None:
        """Цветное изображение: заливка, контуры и подписи всех фигур."""
        df = _make_tiles_df(
            {
                'label': 'rect',
                'type': 'rectangle',
                'points': [2, 2, 8, 8],
                'outside': False,
            },
            {
                'label': 'poly',
                'type': 'polygon',
                'points': [2, 8, 8, 8, 8, 14, 2, 14],
                'outside': False,
            },
            {
                'label': 'ell',
                'type': 'ellipse',
                'points': [12, 12, 4, 4],
                'outside': False,
            },
            {
                'label': 'pts',
                'type': 'points',
                'points': [4, 16, 6, 16, 8, 16],
                'outside': False,
            },
            {
                'label': 'hidden',
                'type': 'rectangle',
                'points': [0, 0, 2, 2],
                'outside': True,
            },
        )
        label2color = {
            'rect': (0, 0, 255),
            'poly': (0, 255, 0),
            'ell': (255, 0, 0),
            'pts': (255, 255, 0),
        }
        img: np.ndarray = np.full((24, 24, 3), 50, dtype=np.uint8)

        result = cvat.ergonomic_draw_df_frame(
            df,
            img,
            label2color=label2color,
            alpha=0.5,
        )

        assert result.shape == img.shape
        assert result.dtype == img.dtype
        assert not np.array_equal(result, img)
        assert np.all(img == 50)

    @pytest.mark.parametrize('alpha', [0.0, 0.5, 1.0])
    def test_ergonomic_draw_df_frame_grayscale_image_alpha(
        self,
        alpha: float,
    ) -> None:
        """Полутоновое изображение рисуется при разных alpha."""
        df = _make_tiles_df(
            {
                'label': 'rect',
                'type': 'rectangle',
                'points': [2, 2, 10, 10],
                'outside': False,
            },
        )
        img: np.ndarray = np.full((16, 16), 40, dtype=np.uint8)

        result = cvat.ergonomic_draw_df_frame(
            df,
            img,
            label2color=None,
            alpha=alpha,
        )

        assert result.shape == img.shape
        assert result.dtype == img.dtype
        assert not np.array_equal(result, img)

    def test_ergonomic_draw_df_frame_empty_df_returns_same_pixels(self) -> None:
        """Пустой датафрейм возвращает изображение с теми же пикселями."""
        img: np.ndarray = np.full((12, 12, 3), 50, dtype=np.uint8)

        result = cvat.ergonomic_draw_df_frame(cvat.new_df(), img)

        assert result.shape == img.shape
        assert result.dtype == img.dtype
        np.testing.assert_array_equal(result, img)

    def test_subtask2preview_mp4(
        self,
        preview_env: _PreviewEnv,
        tmp_path: Path,
    ) -> None:
        """Для .mp4 включается пересжатие, а postprocessor сбрасывается."""
        df = _make_tiles_df(
            {
                'label': 'cat',
                'frame': 0,
                'true_frame': 0,
                'type': 'ellipse',
                'points': [12, 12, 5, 5],
                'outside': False,
            },
            {
                'label': 'cat',
                'frame': 1,
                'true_frame': 1,
                'type': 'rectangle',
                'points': [2, 2, 8, 8],
                'outside': False,
            },
        )
        out_file = str(tmp_path / 'preview.mp4')
        label2color = {'cat': (10, 20, 30)}
        postprocessor = _ResettablePostprocessor()

        result = cvat.subtask2preview(
            (df, 'video.mp4', {0: 0, 1: 1}),
            out_file=out_file,
            label2color=label2color,
            alpha=0.3,
            fps=12,
            postprocessor=postprocessor,
            recompress2mp4=False,
            desc='Превью',
        )

        assert result is None
        assert preview_env.tqdm_calls == [('Превью', False)]
        assert preview_env.videos[0].requested_indices == [0, 1]
        assert len(preview_env.visaves) == 1
        visave = preview_env.visaves[0]
        assert visave.path == out_file + '_tmp.avi'
        assert visave.fps == 12
        assert visave.entered
        assert visave.exited
        assert len(visave.frames) == 2
        assert np.all(visave.frames[0] == 77)
        assert np.all(visave.frames[1] == 77)
        assert postprocessor.calls == 2
        assert postprocessor.resets == 1
        assert preview_env.recomp_calls == [(out_file + '_tmp.avi', out_file)]

    def test_subtask2preview_avi_without_recompression(
        self,
        preview_env: _PreviewEnv,
        tmp_path: Path,
    ) -> None:
        """Для .avi без пересжатия пишет кадр напрямую в out_file."""
        df = _make_tiles_df(
            {
                'label': 'cat',
                'frame': 10,
                'true_frame': 3,
                'type': 'rectangle',
                'points': [2, 2, 12, 12],
                'outside': False,
            },
            {
                'label': 'dog',
                'frame': 10,
                'true_frame': 3,
                'type': 'polygon',
                'points': [4, 4, 12, 4, 12, 12, 4, 12],
                'outside': False,
            },
        )
        out_file = str(tmp_path / 'preview.avi')
        true_frames = {10: 3}

        result = cvat.subtask2preview(
            (df, 'video.mp4', true_frames),
            out_file=out_file,
            alpha=0.5,
            fps=7,
            recompress2mp4=False,
            desc=None,
            postprocessor=None,
        )

        assert result is None
        assert preview_env.interp_calls == [(df, true_frames)]
        assert preview_env.tqdm_calls == [(None, True)]
        assert preview_env.videos[0].file == 'video.mp4'
        assert preview_env.videos[0].requested_indices == [3]
        assert preview_env.recomp_calls == []
        assert len(preview_env.visaves) == 1
        visave = preview_env.visaves[0]
        assert visave.path == out_file
        assert visave.fps == 7
        assert visave.entered
        assert visave.exited
        assert len(visave.frames) == 1
        assert visave.frames[0].shape == (24, 24, 3)
        assert not np.array_equal(
            visave.frames[0],
            np.full((24, 24, 3), 30, dtype=np.uint8),
        )

    def test_subtask2preview_df_none_uppercase_avi_and_plain_postprocessor(
        self,
        preview_env: _PreviewEnv,
        tmp_path: Path,
    ) -> None:
        """df=None создаёт пустой df; .AVI не форсирует пересжатие."""
        out_file = str(tmp_path / 'preview.AVI')
        true_frames = {1: 3}

        result = cvat.subtask2preview(
            (None, 'video.mp4', true_frames),
            out_file=out_file,
            recompress2mp4=False,
            postprocessor=_plain_postprocessor,
            desc=None,
        )

        assert result is None
        assert len(preview_env.interp_calls) == 1
        captured_df, captured_true_frames = preview_env.interp_calls[0]
        assert captured_df.empty
        assert list(captured_df.columns) == list(cvat.new_df().columns)
        assert captured_true_frames == true_frames
        assert preview_env.tqdm_calls == [(None, True)]
        assert preview_env.videos[0].requested_indices == [3]
        assert preview_env.recomp_calls == []
        assert len(preview_env.visaves) == 1
        visave = preview_env.visaves[0]
        assert visave.path == out_file
        assert visave.entered
        assert visave.exited
        assert len(visave.frames) == 1

    def test_subtask2preview_path_out_file_with_recompress_raises(
        self,
        preview_env: _PreviewEnv,
        tmp_path: Path,
    ) -> None:
        """Path в out_file при пересжатии падает на конкатенации со строкой."""
        out_file = tmp_path / 'preview.mp4'

        with pytest.raises(TypeError, match='unsupported operand type'):
            cvat.subtask2preview(
                (None, 'video.mp4', {1: 3}),
                out_file=out_file,
            )

        assert preview_env.visaves == []
        assert preview_env.recomp_calls == []

    def test_tasks2preview(
        self,
        tasks_env: _Tasks2PreviewEnv,
        tmp_path: Path,
    ) -> None:
        """Формирует превью-фрагменты, список concat и удаляет временные файлы."""
        tasks = [
            [(cvat.new_df(), 'a.mp4', {1: 1})],
            [(cvat.new_df(), 'b.mp4', {1: 1, 2: 2, 3: 3})],
        ]
        out_file = tmp_path / 'preview.mp4'
        label2color = {'cat': (10, 20, 30)}
        postprocessor = _ResettablePostprocessor()

        result = cvat.tasks2preview(
            tasks,
            out_file=out_file,
            label2color=label2color,
            alpha=0.25,
            fps=8,
            postprocessor=postprocessor,
            recompress2mp4=False,
            desc='общее превью',
            num_procs=2,
        )

        assert result is out_file
        assert tasks_env.func is cvat.subtask2preview
        assert [subtask[1] for subtask in tasks_env.subtasks] == [
            'b.mp4',
            'a.mp4',
        ]
        assert tasks_env.out_files == [
            str(tmp_path / 'preview_00000001.mp4'),
            str(tmp_path / 'preview_00000000.mp4'),
        ]
        assert len(tasks_env.label2colors) == 2
        assert all(color is label2color for color in tasks_env.label2colors)
        assert tasks_env.alphas == [0.25, 0.25]
        assert tasks_env.fpss == [8, 8]
        assert len(tasks_env.postprocessors) == 2
        assert all(
            postprocessor_ is postprocessor
            for postprocessor_ in tasks_env.postprocessors
        )
        assert tasks_env.recompress_flags == [False, False]
        assert tasks_env.desc == 'общее превью'
        assert tasks_env.kwargs == {'num_procs': 2}
        file_list = f'{out_file}.list'
        assert tasks_env.commands == [
            (
                'ffmpeg -hide_banner -loglevel quiet -y -f concat -safe 0 '
                f'-i "{file_list}" -c copy "{out_file}"'
            ),
        ]
        assert tasks_env.list_contents == [
            "file 'preview_00000000.mp4'\nfile 'preview_00000001.mp4'\n",
        ]
        assert list(tmp_path.iterdir()) == []

    def test_tasks2preview_empty_tasks(
        self,
        tasks_env: _Tasks2PreviewEnv,
        tmp_path: Path,
    ) -> None:
        """Пустой список задач создаёт пустой список concat и не падает."""
        out_file = tmp_path / 'empty.mp4'

        result = cvat.tasks2preview([], out_file=out_file)

        assert result is out_file
        assert tasks_env.subtasks == []
        assert tasks_env.out_files == []
        assert tasks_env.label2colors == []
        assert tasks_env.alphas == []
        assert tasks_env.fpss == []
        assert tasks_env.postprocessors == []
        assert tasks_env.recompress_flags == []
        assert tasks_env.desc == 'Формирование общего превью'
        assert tasks_env.kwargs == {}
        assert len(tasks_env.commands) == 1
        assert tasks_env.list_contents == ['']
        assert list(tmp_path.iterdir()) == []

    def test_tasks2preview_multiple_subtasks_in_one_task_raises(
        self,
        tasks_env: _Tasks2PreviewEnv,
        tmp_path: Path,
    ) -> None:
        """Две подзадачи в одной задаче ломают подбор имён для mpmap."""
        tasks = [
            [
                (cvat.new_df(), 'a.mp4', {1: 1}),
                (cvat.new_df(), 'b.mp4', {1: 1, 2: 2}),
            ],
        ]
        out_file = tmp_path / 'bad.mp4'

        with pytest.raises(IndexError):
            cvat.tasks2preview(tasks, out_file=out_file)

        assert tasks_env.commands == []
        assert list(tmp_path.iterdir()) == []
