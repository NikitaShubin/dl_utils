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
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest

import cvat

# ============================================================================
# Вспомогательные функции
# ============================================================================


SQUARE = [1.0, 1.0, 5.0, 1.0, 5.0, 5.0, 1.0, 5.0]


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
        """Простое слияние убирает повторяющиеся точки контура."""
        closed = [*square(), 1.0, 1.0]
        fused = cvat.fuse_multipoly_in_df(closed)
        assert len(fused) == 8
        assert fused.tolist() == SQUARE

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

    def test_drop_unlabeled_frames_filters_by_true_frame(self) -> None:
        """Остаются только кадры, значение true_frame которых размечено."""
        df = make_df([polygon_row(frame=1, true_frame=5)])
        tasks = [[(df, 'file.avi', {0: 0, 1: 5, 2: 10})]]
        filtered = cvat.drop_unlabeled_frames(tasks)
        assert filtered[0][0][2] == {1: 5}

    def test_task_fuse_multipoly_and_tasks(self) -> None:
        """Постобработка чистит контуры и не меняет исходный датафрейм."""
        closed = [*square(), 1.0, 1.0]
        df = make_df(
            [
                polygon_row(points=closed),
                polygon_row(label='box', type='rectangle', points=[1.0, 1.0, 5.0, 5.0]),
            ],
        )
        original = [list(points) for points in df['points']]
        task = [(df, 'file.avi', {0: 0})]

        result = cvat.task_fuse_multipoly(task, smart=False)
        assert len(result[0][0].iloc[0]['points']) == 8
        assert list(df['points'].iloc[1]) == [1.0, 1.0, 5.0, 5.0]
        assert [list(points) for points in df['points']] == original

        result_smart = cvat.task_fuse_multipoly(task, smart=True)
        assert len(result_smart[0][0].iloc[0]['points']) == 8

        none_task = [(None, 'none.avi', {0: 0})]
        assert cvat.task_fuse_multipoly(none_task)[0][0] is None

        tasks = cvat.tasks_fuse_multipoly([task, task], smart=False, desc='fuse')
        assert len(tasks) == 2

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

    def test_get_single_val_in_df(self) -> None:
        """Возвращает единственное значение и падает на разных."""
        df = make_df([polygon_row(label='car'), polygon_row(label='car')])
        assert cvat.get_single_val_in_df(df, 'label') == 'car'
        mixed = make_df([polygon_row(label='car'), polygon_row(label='bus')])
        with pytest.raises(AssertionError):
            cvat.get_single_val_in_df(mixed, 'label')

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
        assert any(file == str(video) for file in files)
        image_lists = [file for file in files if isinstance(file, list)]
        assert len(image_lists) == 2
        assert any(len(images) == 1 for images in image_lists)
        assert any(
            [os.path.basename(path) for path in images] == ['a.png', 'b.png']
            for images in image_lists
        )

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

    def test_df2bboxes_name_error_bug(self) -> None:
        """Старый код обращается к несуществующей mask (баг)."""
        df = make_df([polygon_row(type='rectangle', points=[1.0, 1.0, 5.0, 5.0])])
        with pytest.raises(NameError, match='mask'):
            cvat.df2bboxes(df, (20, 20))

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

    def test_df2objs_rejects_tags(self) -> None:
        """Тег не является ни маской, ни прямоугольником."""
        df = make_df([{'label': 'tag', 'type': 'tag', 'frame': 0, 'true_frame': 0}])
        with pytest.raises(TypeError, match='Неподдерживаемый тип'):
            cvat.df2objs(df, (20, 20))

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
        assert cvat.concat_dfs([]) is None

        combined = cvat.concat_dfs([df1, series, None, [df2]])
        assert len(combined) == 3
        assert isinstance(cvat.concat_dfs([series]), pd.DataFrame)

        with pytest.raises(ValueError, match='неожиданный тип'):
            cvat.concat_dfs([object()])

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


# ============================================================================
# Простые операции над датафреймами и задачами
# ============================================================================


class TestDataframeTaskOperations:
    """Исправление, видимость, маски, отрисовка и сортировки."""

    def test_autofix_df(self) -> None:
        """Самый частый класс в треке назначается всем его строкам."""
        df = make_df(
            [
                polygon_row(label='car', track_id=1),
                polygon_row(label='car', track_id=1),
                polygon_row(label='truck', track_id=1),
                polygon_row(label='bus', track_id=None),
                polygon_row(label='plane', track_id=2),
            ],
        )
        result = cvat.autofix_df(df)
        assert set(result.loc[result['track_id'] == 1, 'label']) == {'car'}
        assert result.loc[result['track_id'].isna(), 'label'].iloc[0] == 'bus'
        assert set(result.loc[result['track_id'] == 2, 'label']) == {'plane'}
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
        hidden = cvat.hide_skipped_objects_in_subtask(subtask)
        assert len(hidden[0]) == 3
        assert hidden[1:] == subtask[1:]

    def test_split_df_by_visibility(self) -> None:
        """Видимые и скрытые объекты разделяются, пустые — пустые df."""
        df = make_df(
            [
                polygon_row(frame=0, true_frame=0, outside=False),
                polygon_row(frame=1, true_frame=1, outside=True),
            ],
        )
        visible, invisible = cvat.split_df_by_visibility(df)
        assert len(visible) == 1
        assert len(invisible) == 1
        assert not visible['outside'].any()
        assert invisible['outside'].all()

        visible, invisible = cvat.split_df_by_visibility(cvat.new_df())
        assert len(visible) == 0
        assert len(invisible) == 0

    def test_split_df_to_tags_shapes_and_tracks(self) -> None:
        """Датафрейм делится на теги, формы и отдельные/общие треки."""
        df = make_df(
            [
                {'label': 'tag', 'type': 'tag', 'frame': 0, 'true_frame': 0},
                polygon_row(frame=0, true_frame=0, track_id=None),
                polygon_row(frame=0, true_frame=0, track_id=1),
                polygon_row(frame=0, true_frame=0, track_id=2),
            ],
        )
        tags, shapes, *track_dfs = cvat.split_df_to_tags_shapes_and_tracks(df)
        assert len(tags) == 1
        assert len(shapes) == 1
        assert len(track_dfs) == 2
        assert {int(track['track_id'].iloc[0]) for track in track_dfs} == {1, 2}

        tags, shapes, tracks = cvat.split_df_to_tags_shapes_and_tracks(
            df,
            separate_tracks=False,
        )
        assert len(tags) == 1
        assert len(shapes) == 1
        assert len(tracks) == 2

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
        """Фильтр, меняющий число масок, приводит к ValueError."""
        df = make_df([polygon_row()])
        with pytest.raises(ValueError, match='изменила число масок'):
            cvat.apply_mask_processing2df(df, (20, 20), lambda masks: masks[:0])

    def test_apply_mask_processing2df_bool_mask(self) -> None:
        """Булева маска после обработки снова векторизуется в контур."""
        df = make_df([polygon_row()])
        result = cvat.apply_mask_processing2df(df, (20, 20), lambda masks: masks)
        assert len(result) == 1
        assert result.iloc[0]['points'] is not None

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

    def test_tasks2_train_val_test_other(self, tmp_path: Path) -> None:
        """Задачи раскладываются по subset, остальные попадают в словарь."""

        def task(subset: str, name: str) -> list:
            task_dir = tmp_path / subset.lower()
            task_dir.mkdir(exist_ok=True)
            write_json(
                task_dir / 'task.json',
                {'name': name, 'subset': subset, 'status': 'done'},
            )
            file = make_image(task_dir / 'data' / 'image.png')
            return [(make_df(), file, {0: 0})]

        train = task('Train', 'train')
        path_task = task('Train', 'path_task')
        path_task.append((make_df(), Path(path_task[0][1]), {0: 0}))
        val = task('Validation', 'val')
        test = task('TEST', 'test')
        other = task('Custom', 'other')
        train_, val_, test_, other_ = cvat.tasks2_train_val_test_other(
            [train, path_task, val, test, other],
        )
        assert train_ == [train, path_task]
        assert val_ == [val]
        assert test_ == [test]
        assert set(other_) == {'Custom'}
        assert other_['Custom'] == [other]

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

    def test_flat_tasks(self) -> None:
        """Подзадачи группируются по хешируемому имени файла."""
        subtask1 = (make_df(), ['a.png', 'b.png'], {0: 0})
        subtask2 = (make_df(), ('a.png', 'b.png'), {0: 0})
        subtask3 = (make_df(), 'c.png', {0: 0})
        result = cvat.flat_tasks([[subtask1, subtask3], [subtask2]])
        assert len(result) == 2
        assert len(result[0]) == 2
        assert len(result[1]) == 1

    def test_sort_tasks_by_len(self) -> None:
        """Задачи и дополнительные списки сортируются по длине."""
        short = [(make_df(), 'a', {0: 0})]
        long = [(make_df(), 'b', {0: 0, 1: 1, 2: 2})]
        middle = [(make_df(), 'c', {0: 0, 1: 1})]
        lengths, tasks, extra = cvat.sort_tasks_by_len(
            [short, long, middle],
            ['short', 'long', 'middle'],
        )
        assert lengths == [3, 2, 1]
        assert tasks == [long, middle, short]
        assert extra == ['long', 'middle', 'short']

    def test_drop_bbox_labled_cvat_tasks(self) -> None:
        """Задачи с разметкой только прямоугольниками отбрасываются."""
        marker = 'project_video_annotations_bounding boxes_backup'

        def task(file: str) -> list:
            return [(make_df(), file, {0: 0})]

        tasks = [
            task(f'/data/{marker}/a.avi'),
            task('/data/normal/a.avi'),
            [task('/data/normal/a.avi')[0], task(f'/data/{marker}/b.avi')[0]],
        ]
        result = cvat.drop_bbox_labled_cvat_tasks(tasks)
        assert len(result) == 2
        assert len(result[0]) == 1
        assert len(result[1]) == 1
        assert marker not in result[0][0][1]

    def test_crop_df_labels(self) -> None:
        """Обрезка конвертирует сегменты в рамки и фильтрует по площади."""
        df = make_df(
            [
                polygon_row(label='inside', points=square(1, 1, 2)),
                polygon_row(label='partial', points=square(0, 0, 4)),
                polygon_row(label='outside', points=square(20, 20, 4)),
            ],
        )
        result = cvat.crop_df_labels(df, [1, 1, 5, 5], 0.1)
        assert set(result['label']) == {'inside', 'partial'}
        assert set(result['type']) == {'rectangle'}
        assert all(len(points) == 4 for points in result['points'])

        filtered = cvat.crop_df_labels(df, [1, 1, 5, 5], 0.9)
        assert 'partial' not in set(filtered['label'])
        assert len(cvat.crop_df_labels(cvat.new_df(), [0, 0, 1, 1], 0.5)) == 0

    def test_split_image_and_labels2tiles_small(self) -> None:
        """Маленькое изображение возвращается одним фрагментом."""
        df = make_df([polygon_row(points=square(1, 1))])
        image: np.ndarray = np.zeros((10, 12, 3), np.uint8)
        tiles = cvat.split_image_and_labels2tiles(
            df,
            image,
            max_im_size=(20, 20),
            area_part_th=0.5,
        )
        assert len(tiles) == 1
        assert tiles[0][1].shape == (10, 12, 3)
        assert len(tiles[0][0]) == 1

    def test_split_image_and_labels2tiles_large(self) -> None:
        """Большое изображение режется на перекрывающиеся фрагменты."""
        df = make_df([polygon_row(points=square(1, 1, 6))])
        image: np.ndarray = np.arange(10 * 10 * 3, dtype=np.uint8).reshape(
            10,
            10,
            3,
        )
        tiles = cvat.split_image_and_labels2tiles(
            df,
            image,
            max_im_size=(6, 6),
            area_part_th=0.0,
        )
        assert len(tiles) == 4
        assert all(tile_image.shape == (6, 6, 3) for _, tile_image in tiles)

    def test_fill_na_in_track_id(self) -> None:
        """Пропуски заполняются номерами, начиная с максимального (баг)."""
        df = make_df(
            [
                polygon_row(track_id=0),
                polygon_row(track_id=None),
                polygon_row(track_id=5),
                polygon_row(track_id=None),
            ],
        )
        result = cvat.fill_na_in_track_id(df)
        assert list(result['track_id']) == [0, 5, 5, 6]
        assert result['track_id'].tolist() != df['track_id'].tolist()

        all_none = make_df([polygon_row(), polygon_row()])
        assert list(cvat.fill_na_in_track_id(all_none)['track_id']) == [0, 1]

        filled = make_df([polygon_row(track_id=3)])
        result = cvat.fill_na_in_track_id(filled)
        assert list(result['track_id']) == [3]
        assert result is not filled

    def test_fill_na_in_track_id_in_all_tasks(self) -> None:
        """Пропуски заполняются во всех подзадачах всех задач."""
        task = [(make_df([polygon_row(), polygon_row()]), 'a', {0: 0})]
        result = cvat.fill_na_in_track_id_in_all_tasks([task])
        assert list(result[0][0][0]['track_id']) == [0, 1]

    def test_sort_tasks(self) -> None:
        """Задачи сортируются по имени первого файла."""
        tasks = [
            [(make_df(), 'b.avi', {0: 0})],
            [(make_df(), ['a.png', 'b.png'], {0: 0})],
            [(make_df(), 'c.avi', {0: 0})],
        ]
        result = cvat.sort_tasks(tasks)
        assert [task[0][1] for task in result] == [['a.png', 'b.png'], 'b.avi', 'c.avi']
        assert result is not tasks

    def test_img_or_size2img_and_size(self) -> None:
        """Размер и изображение распознаются по числу элементов."""
        img, imsize = cvat.img_or_size2img_and_size((20, 30))
        assert img.shape == (20, 30)
        assert np.array_equal(imsize, [20, 30])

        img, imsize = cvat.img_or_size2img_and_size((20, 30, 3))
        assert img.shape == (20, 30, 3)
        assert np.array_equal(imsize, [20, 30, 3])

        source: np.ndarray = np.ones((5, 6, 3), np.uint8)
        img, imsize = cvat.img_or_size2img_and_size(source)
        assert img is source or np.array_equal(img, source)
        assert img.shape == (5, 6, 3)

    def test_draw_df_frame_and_ergonomic(self) -> None:
        """Отрисовка и эргономичная визуализация не портят размеры."""
        df = make_df(
            [
                polygon_row(label='car', points=square(2, 2)),
                polygon_row(label='hidden', points=square(10, 10), outside=True),
            ],
        )
        # При thickness=None многоугольник роняет draw() (закрепляем баг).
        with pytest.raises(TypeError):
            cvat.draw_df_frame(df, (30, 40))

        gray = cvat.draw_df_frame(df, (30, 40), thickness=1)
        assert gray.shape == (30, 40)
        assert gray.any()

        color = cvat.draw_df_frame(
            df,
            (30, 40, 3),
            label2color={'car': (255, 0, 0), 'hidden': (0, 255, 0)},
            caption=True,
            thickness=1,
        )
        assert color.shape == (30, 40, 3)
        assert color.any()

        provided: np.ndarray = np.zeros((30, 40, 3), np.uint8)
        result = cvat.draw_df_frame(
            df,
            provided,
            label2color={'car': (1, 2, 3), 'hidden': (4, 5, 6)},
            thickness=-1,
        )
        assert result.shape == provided.shape
        assert result is not provided

        ergonomic = cvat.ergonomic_draw_df_frame(
            df,
            (30, 40),
            label2color={'car': (255, 0, 0), 'hidden': (0, 255, 0)},
        )
        assert ergonomic.shape == (30, 40)

    def test_subtask2preview_mp4(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Превью в mp4 пишется во временный avi и пересжимается."""
        frames: list[np.ndarray] = [
            np.full((20, 30, 3), value, np.uint8) for value in (10, 20)
        ]
        written = []
        recompressed = []

        class FakeVideo:
            def __getitem__(self, index: Any) -> Any:
                return frames[index].copy()

        class FakeViSave:
            def __init__(self, file: Any, fps: Any = 3) -> None:
                self.file = file

            def __enter__(self) -> Any:
                return self

            def __call__(self, img: Any) -> None:
                written.append(img.copy())

            def __exit__(self, *args: object) -> Any:
                return False

        class Postprocessor:
            def __init__(self) -> None:
                self.reset_count = 0

            def __call__(self, img: Any) -> Any:
                return img

            def reset(self) -> None:
                self.reset_count += 1

        monkeypatch.setattr(cvat, 'VideoGenerator', lambda file: FakeVideo())
        monkeypatch.setattr(cvat, 'ViSave', FakeViSave)
        monkeypatch.setattr(
            cvat,
            'recomp2mp4',
            lambda src, dst: recompressed.append((src, dst)),
        )

        df = make_df([polygon_row(points=square(2, 2))])
        postprocessor = Postprocessor()
        out_file = tmp_path / 'preview.mp4'
        result = cvat.subtask2preview(
            (df, 'video.avi', {0: 0, 1: 1}),
            out_file=str(out_file),
            label2color={'car': (255, 0, 0)},
            alpha=0.4,
            postprocessor=postprocessor,
            recompress2mp4=False,
            desc='preview',
        )
        assert result is None
        assert len(written) == 2
        assert postprocessor.reset_count == 1
        assert recompressed == [(str(out_file) + '_tmp.avi', str(out_file))]

    def test_subtask2preview_avi_without_recompression(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Avi без пересжатия пишется напрямую, None-разметка допустима."""
        written = []

        class FakeVideo:
            def __getitem__(self, index: Any) -> Any:
                return np.zeros((10, 10, 3), np.uint8)

        class FakeViSave:
            def __init__(self, file: Any, fps: Any = 3) -> None:
                self.file = file

            def __enter__(self) -> Any:
                return self

            def __call__(self, img: Any) -> None:
                written.append(img)

            def __exit__(self, *args: object) -> Any:
                return False

        monkeypatch.setattr(cvat, 'VideoGenerator', lambda file: FakeVideo())
        monkeypatch.setattr(cvat, 'ViSave', FakeViSave)
        monkeypatch.setattr(
            cvat,
            'recomp2mp4',
            lambda *args: pytest.fail('пересжатие не нужно'),
        )

        out_file = tmp_path / 'preview.avi'
        cvat.subtask2preview(
            (None, 'video.avi', {0: 0}),
            out_file=str(out_file),
            recompress2mp4=False,
        )
        assert len(written) == 1

        df = make_df([polygon_row(points=square(1, 1))])
        cvat.subtask2preview(
            (df, 'video.avi', {0: 0}),
            out_file=str(tmp_path / 'colored.avi'),
            label2color=None,
            recompress2mp4=False,
        )
        assert len(written) == 2

    def test_tasks2preview(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Общее превью собирается, список ffmpeg и фрагменты удаляются."""
        calls: list[tuple[Any, Any]] = []
        system_calls: list[str] = []

        def fake_preview(
            subtask: Any,
            out_file: Any,
            *args: Any,
            **kwargs: Any,
        ) -> None:
            calls.append((subtask, out_file))
            Path(out_file).write_bytes(b'x')

        monkeypatch.setattr(cvat, 'subtask2preview', fake_preview)
        monkeypatch.setattr(
            cvat.os,
            'system',
            system_calls.append,
        )

        tasks = [[(make_df(), 'a.avi', {0: 0})], [(make_df(), 'b.avi', {0: 0})]]
        out_file = tmp_path / 'preview.mp4'
        result = cvat.tasks2preview(tasks, out_file=str(out_file))
        assert result == str(out_file)
        assert len(calls) == 2
        assert len(system_calls) == 1
        assert '-f concat' in system_calls[0]
        assert not (tmp_path / 'preview.mp4.list').exists()
        assert all(not Path(call[1]).exists() for call in calls)

    def test_tasks2preview_output_count_bug(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Число выходных файлов считается по задачам, а не подзадачам."""
        calls = []

        def fake_preview(
            subtask: Any,
            out_file: Any,
            *args: Any,
            **kwargs: Any,
        ) -> None:
            calls.append(out_file)
            Path(out_file).write_bytes(b'x')

        monkeypatch.setattr(cvat, 'subtask2preview', fake_preview)
        monkeypatch.setattr(cvat.os, 'system', lambda command: 0)

        one_task_two_subtasks = [
            [(make_df(), 'a.avi', {0: 0}), (make_df(), 'b.avi', {0: 0})],
        ]
        # Длины задач и имён файлов расходятся, reorder_lists падает.
        with pytest.raises(IndexError):
            cvat.tasks2preview(
                one_task_two_subtasks,
                out_file=str(tmp_path / 'preview.mp4'),
            )
        assert calls == []
