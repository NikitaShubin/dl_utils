"""Полные characterization-тесты для cvat.py."""

from __future__ import annotations

import copy
import gc
import json
import warnings
import xml.etree.ElementTree as ET
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Self
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

import cvat
from cv_utils import BBox, Mask
from cvat import CVATPoints, Triangle

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from types import TracebackType


# dataframes:
@pytest.fixture
def mpmap_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str | None, int]]:
    """Подменяет cvat.mpmap последовательным вызовом и записывает desc."""
    calls: list[tuple[str | None, int]] = []

    def fake_mpmap(
        func: Callable[[object], object],
        *args: list[object],
        **kwargs: object,
    ) -> list[object]:
        """Последовательно вызывает func для элементов первого аргумента."""
        desc = kwargs.get('desc')
        calls.append((desc if isinstance(desc, str) else None, len(args[0])))
        return [func(item) for item in args[0]]

    monkeypatch.setattr(cvat, 'mpmap', fake_mpmap)
    return calls


def make_df(*rows: dict[str, object]) -> pd.DataFrame:
    """Собирает датафрейм из строк, добавляемых через add_row2df."""
    df = cvat.new_df()
    for row in rows:
        df = cvat.add_row2df(df, **row)
    return df


def make_annotation(
    *,
    tags: list[dict[str, object]] | None = None,
    shapes: list[dict[str, object]] | None = None,
    tracks: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Создаёт словарь аннотации одной подзадачи CVAT."""
    return {
        'tags': tags or [],
        'shapes': shapes or [],
        'tracks': tracks or [],
    }


def make_task_desc(
    jobs: list[dict[str, object]],
    data: dict[str, object] | None = None,
    name: str = 'task',
) -> dict[str, object]:
    """Создаёт описание задачи для task.json."""
    return {
        'name': name,
        'jobs': jobs,
        'data': data or {'start_frame': 0, 'stop_frame': 2},
    }


def prepare_task_dir(
    task_dir: Path,
    *,
    task_desc: dict[str, object],
    annotations: list[dict[str, object]],
    files: tuple[str, ...] = ('img.png',),
    manifest: list[dict[str, object]] | None = None,
) -> Path:
    """Создаёт минимальную структуру распакованной задачи CVAT."""
    task_dir.mkdir(parents=True, exist_ok=True)
    data_dir = task_dir / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)
    for filename in files:
        (data_dir / filename).write_bytes(b'data')
    if manifest is not None:
        manifest_text = '\n'.join(json.dumps(item) for item in manifest)
        (data_dir / 'manifest.jsonl').write_text(
            manifest_text + '\n',
            encoding='utf-8',
        )
    (task_dir / 'task.json').write_text(
        json.dumps(task_desc),
        encoding='utf-8',
    )
    (task_dir / 'annotations.json').write_text(
        json.dumps(annotations),
        encoding='utf-8',
    )
    return task_dir


def sample_annotation() -> dict[str, object]:
    """Возвращает аннотацию с тегом, формой и треком из двух кадров."""
    return make_annotation(
        tags=[
            {
                'label': 'tag1',
                'frame': 0,
                'group': 1,
                'source': 'manual',
                'attributes': ['ta'],
                'mutable_attributes': ['tm'],
            },
        ],
        shapes=[
            {
                'label': 'shape_car',
                'frame': 1,
                'type': 'polygon',
                'points': [1, 2, 3, 4],
                'occluded': False,
                'outside': False,
                'z_order': 0,
                'rotation': 0.0,
                'attributes': ['sa'],
                'mutable_attributes': ['sm'],
                'group': 2,
                'source': 'manual',
                'elements': [],
            },
        ],
        tracks=[
            {
                'label': 'track_bus',
                'group': 3,
                'source': 'auto',
                'attributes': ['imm'],
                'elements': ['el'],
                'shapes': [
                    {
                        'frame': 0,
                        'type': 'polygon',
                        'points': [1, 2, 3, 4],
                        'occluded': False,
                        'outside': False,
                        'z_order': 1,
                        'rotation': 0.0,
                        'attributes': ['mut0'],
                    },
                    {
                        'frame': 2,
                        'type': 'polygon',
                        'points': [5, 6, 7, 8],
                        'occluded': False,
                        'outside': False,
                        'z_order': 1,
                        'rotation': 0.0,
                        'attributes': ['mut2'],
                    },
                ],
            },
        ],
    )


def save_image(path: Path, size: tuple[int, int]) -> Path:
    """Создаёт RGB-изображение заданного размера и возвращает путь."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', size).save(path)
    return path


def default_tsv_row() -> list[str]:
    """Возвращает корректную строку TSV для проверки df_load."""
    return [
        'None',
        'label',
        '0',
        '0',
        'polygon',
        '[]',
        'False',
        'False',
        '0',
        '0.0',
        '[]',
        '[]',
        '{}',
        '0',
        'manual',
        '[]',
    ]


def write_custom_tsv(path: Path, row: list[str]) -> None:
    """Записывает TSV с полным набором столбцов df_columns_type."""
    header = '\t'.join(cvat.df_columns_type)
    path.write_text(
        header + '\n' + '\t'.join(row) + '\n',
        encoding='utf-8',
    )


def make_hashable_attribs(df: pd.DataFrame) -> pd.DataFrame:
    """Заменяет словарь в столбце attribs на None для хеширования строк."""
    result = df.copy()
    result['attribs'] = pd.Series(
        [None] * len(result),
        index=result.index,
        dtype=object,
    )
    return result


def make_info_task(
    root: Path,
    proj_name: str,
    task_desc: dict[str, object] | None = None,
) -> Path:
    """Создаёт задачу с task.json внутри папки проекта proj_name."""
    task_dir = root / proj_name / 'task'
    task_dir.mkdir(parents=True)
    desc = (
        task_desc
        if task_desc is not None
        else {
            'name': 'task_name',
            'subset': 'train',
            'status': 'completed',
        }
    )
    (task_dir / 'task.json').write_text(
        json.dumps(desc),
        encoding='utf-8',
    )
    (task_dir / 'data').mkdir()
    return task_dir


class TestGetColumnInd:
    """Тесты для функции get_column_ind."""

    def test_existing_column_returns_index(self) -> None:
        """Номер существующего столбца находится по имени."""
        df = cvat.new_df()
        assert cvat.get_column_ind(df, 'track_id') == 0
        assert cvat.get_column_ind(df, 'frame') == 2

    def test_missing_column_raises_index_error(self) -> None:
        """Отсутствующий столбец приводит к IndexError."""
        with pytest.raises(IndexError):
            cvat.get_column_ind(cvat.new_df(), 'missing')


class TestNewDf:
    """Тесты для функции new_df."""

    def test_returns_empty_dataframe_with_typed_columns(self) -> None:
        """Создаётся пустой датафрейм с полным набором типизированных колонок."""
        df = cvat.new_df()
        expected_columns = [
            'track_id',
            'label',
            'frame',
            'true_frame',
            'type',
            'points',
            'occluded',
            'outside',
            'z_order',
            'rotation',
            'attributes',
            'mutable_attributes',
            'attribs',
            'group',
            'source',
            'elements',
        ]
        expected_dtypes = {
            'track_id': 'object',
            'label': 'object',
            'frame': 'int64',
            'true_frame': 'int64',
            'type': 'object',
            'points': 'object',
            'occluded': 'bool',
            'outside': 'bool',
            'z_order': 'int64',
            'rotation': 'float64',
            'attributes': 'object',
            'mutable_attributes': 'object',
            'attribs': 'object',
            'group': 'int64',
            'source': 'object',
            'elements': 'object',
        }
        assert len(df) == 0
        assert list(df.columns) == expected_columns
        assert {name: str(dtype) for name, dtype in df.dtypes.items()} == (
            expected_dtypes
        )


class TestUpdateRow:
    """Тесты для функции update_row."""

    def test_not_inplace_returns_copy_with_updates_and_attribs(self) -> None:
        """Без inplace исходная строка не меняется, новые поля идут в attribs."""
        row = pd.Series(cvat.df_default_vals)
        updated = cvat.update_row(row, label='car', frame=5, extra=10)
        assert updated is not row
        assert updated['label'] == 'car'
        assert updated['frame'] == 5
        assert updated['attribs'] == {'extra': 10}
        assert row['label'] == ''
        assert row['frame'] == 0
        assert row['attribs'] == {}

        inplace_row = pd.Series(cvat.df_default_vals)
        result = cvat.update_row(inplace_row, inplace=True, label='bus', foo='bar')
        assert result is inplace_row
        assert inplace_row['label'] == 'bus'
        assert inplace_row['attribs'] == {'foo': 'bar'}

    def test_existing_and_unknown_keys_update_existing_columns(self) -> None:
        """Существующие в строке поля заменяются, остальные попадают в attribs."""
        row = pd.Series({'label': 'old', 'custom': 1})
        updated = cvat.update_row(row, label='new', custom=2, new_field=3)
        assert updated['label'] == 'new'
        assert updated['custom'] == 2
        assert updated['attribs'] == {'new_field': 3}

    def test_attribs_argument_is_overwritten_by_collected_attribs(self) -> None:
        """Переданный attribs затирается словарём неизвестных полей."""
        row = pd.Series(cvat.df_default_vals)
        row['attribs'] = {'old': 1}
        updated = cvat.update_row(row, attribs={'new': 2})
        assert updated['attribs'] == {}
        assert row['attribs'] == {'old': 1}

        row2 = pd.Series(cvat.df_default_vals)
        row2['attribs'] = {'old': 1}
        updated2 = cvat.update_row(row2, extra=3)
        assert updated2['attribs'] == {'extra': 3}


class TestRow2Df:
    """Тесты для функции row2df."""

    def test_converts_series_to_typed_single_row_dataframe(self) -> None:
        """Строка датафрейма превращается в однострочный типизированный датафрейм."""
        row = pd.Series(cvat.df_default_vals)
        row['label'] = 'car'
        row['frame'] = 3
        row['points'] = [1, 2]
        result = cvat.row2df(row)
        assert len(result) == 1
        assert list(result.columns) == list(cvat.df_columns_type)
        assert result.index.tolist() == [0]
        record = result.iloc[0]
        assert record['label'] == 'car'
        assert record['frame'] == 3
        assert record['points'] == [1, 2]
        assert str(result['frame'].dtype) == 'int64'
        assert str(result['occluded'].dtype) == 'bool'
        assert str(result['rotation'].dtype) == 'float64'

    def test_invalid_value_raises_value_error(self) -> None:
        """Некорректное значение для int-колонки даёт ValueError."""
        row = pd.Series(cvat.df_default_vals)
        row['frame'] = 'bad'
        with pytest.raises(ValueError, match='invalid literal'):
            cvat.row2df(row)


class TestAddRow2Df:
    """Тесты для функции add_row2df."""

    def test_without_df_returns_defaults_and_overrides(self) -> None:
        """Без исходного датафрейма возвращается одна строка с дефолтами."""
        result = cvat.add_row2df(
            label='car',
            frame=7,
            mutable_attributes=['m'],
            extra='v',
        )
        assert len(result) == 1
        record = result.iloc[0]
        assert record['label'] == 'car'
        assert record['frame'] == 7
        assert record['true_frame'] == 0
        assert record['type'] == 'polygon'
        assert record['z_order'] == 0
        assert record['source'] == 'manual'
        assert record['mutable_attributes'] == ['m']
        assert record['attribs'] == {'extra': 'v'}
        assert str(result['frame'].dtype) == 'int64'

    def test_with_df_appends_row_and_keeps_existing(self) -> None:
        """С переданным датафреймом новая строка добавляется в конец."""
        base = cvat.add_row2df(label='car', frame=0, true_frame=0)
        combined = cvat.add_row2df(
            base,
            label='bus',
            frame=1,
            true_frame=1,
        )
        assert len(base) == 1
        assert len(combined) == 2
        assert combined['label'].tolist() == ['car', 'bus']
        assert combined['frame'].tolist() == [0, 1]
        assert combined.index.tolist() == [0, 0]


class TestDisableSettingWithCopyWarning:
    """Тесты для контекстного менеджера DisableSettingWithCopyWarning."""

    def test_restores_previous_chained_assignment_value(self) -> None:
        """Внутри контекста опция отключена, после выхода восстанавливается."""
        previous = pd.options.mode.chained_assignment
        pd.options.mode.chained_assignment = 'warn'
        try:
            with cvat.DisableSettingWithCopyWarning() as manager:
                assert isinstance(manager, cvat.DisableSettingWithCopyWarning)
                assert pd.options.mode.chained_assignment is None
            assert pd.options.mode.chained_assignment == 'warn'
        finally:
            pd.options.mode.chained_assignment = previous

    def test_restores_option_after_exception(self) -> None:
        """При исключении исходное значение опции также восстанавливается."""
        previous = pd.options.mode.chained_assignment
        pd.options.mode.chained_assignment = 'raise'
        msg = 'boom'
        try:
            with (
                pytest.raises(RuntimeError, match='boom'),
                cvat.DisableSettingWithCopyWarning(),
            ):
                raise RuntimeError(msg)
            assert pd.options.mode.chained_assignment == 'raise'
        finally:
            pd.options.mode.chained_assignment = previous


class TestCheckDf:
    """Тесты для функции check_df."""

    def test_empty_df_returns_empty_problems(self) -> None:
        """Для пустого датафрейма проблем не находится."""
        result = cvat.check_df(cvat.new_df())
        assert isinstance(result, defaultdict)
        assert result == {}

    def test_labels_and_true_frames_mismatches(self) -> None:
        """Находятся неподдерживаемые метки, несовпадения и чужие кадры."""
        df = make_df(
            {'label': 'car', 'frame': 0, 'true_frame': 0},
            {'label': 'bus', 'frame': 1, 'true_frame': 9},
            {'label': 'truck', 'frame': 5, 'true_frame': 5},
            {'label': 'bike', 'frame': 2, 'true_frame': 2},
        )
        result = cvat.check_df(
            df,
            true_frames={0: 0, 1: 1, 2: 2},
            labels=['car', 'bus', 'truck'],
        )
        assert result == {
            '"true_frame" не соответствует "frame"': {(1, 9)},
            'Несуществующий "frame"': {5},
            'Неподдерживаемые метки': {'bike'},
        }

    def test_labels_are_converted_to_strings(self) -> None:
        """Числовые метки в фильтре приводятся к строкам."""
        df = make_df({'label': '42', 'frame': 0, 'true_frame': 0})
        result = cvat.check_df(df, true_frames={0: 0}, labels=[42])
        assert result == {}

    def test_empty_true_frames_checks_consistency_inside_df(self) -> None:
        """Без словаря true_frames проверяется согласованность колонок."""
        df = make_df(
            {'label': 'x', 'frame': 0, 'true_frame': 5},
            {'label': 'x', 'frame': 0, 'true_frame': 7},
            {'label': 'x', 'frame': 0, 'true_frame': 5},
            {'label': 'x', 'frame': 1, 'true_frame': 3},
            {'label': 'x', 'frame': 1, 'true_frame': 3},
        )
        result = cvat.check_df(df, true_frames={})
        assert result == {
            'На один "frame" встречается несколько "true_frame"': {
                (0, (5, 7)),
            },
        }

    def test_duplicate_track_frame_detection(self) -> None:
        """Дублирование трека на одном кадре фиксируется по каждому треку."""
        df = make_df(
            {'label': 'car', 'frame': 1, 'true_frame': 1, 'track_id': 0},
            {'label': 'car', 'frame': 0, 'true_frame': 0, 'track_id': 0},
            {'label': 'car', 'frame': 0, 'true_frame': 0, 'track_id': 0},
            {'label': 'bus', 'frame': 0, 'true_frame': 0, 'track_id': 1},
            {'label': 'bus', 'frame': 1, 'true_frame': 1, 'track_id': 1},
        )
        result = cvat.check_df(df, true_frames={0: 0, 1: 1})
        assert result == {
            'Трек продублирован на одном кадре': {(0, 0)},
        }


class TestTag2Df:
    """Тесты для функции tag2df."""

    def test_creates_tag_row_with_overrides(self) -> None:
        """Тег превращается в строку с типом tag и переданными полями."""
        result = cvat.tag2df(
            {
                'label': 'tag1',
                'frame': 3,
                'group': 2,
                'source': 'auto',
                'attributes': ['a'],
                'mutable_attributes': ['m'],
                'extra': 'v',
            },
        )
        assert len(result) == 1
        row = result.iloc[0]
        assert row['type'] == 'tag'
        assert row['label'] == 'tag1'
        assert row['frame'] == 3
        assert row['group'] == 2
        assert row['source'] == 'auto'
        assert row['attributes'] == ['a']
        assert row['mutable_attributes'] == ['m']
        assert row['attribs'] == {'extra': 'v'}
        assert row['true_frame'] == 0

    def test_type_key_conflict_raises_type_error(self) -> None:
        """Переданный в теге type приводит к конфликту аргументов."""
        with pytest.raises(TypeError, match='multiple values'):
            cvat.tag2df({'type': 'shape'})


class TestShape2Df:
    """Тесты для функции shape2df."""

    def test_combines_shape_parent_and_defaults(self) -> None:
        """Значения берутся из shape, затем из parent, затем дефолтные."""
        shape = {
            'label': 'car',
            'type': 'polygon',
            'frame': 4,
            'points': [1, 2, 3, 4],
            'attributes': ['a'],
            'mutable_attributes': ['m'],
        }
        parent = {
            'label': 'bus',
            'group': 2,
            'source': 'auto',
            'elements': ['e'],
            'z_order': 5,
            'shapes': [],
        }
        result = cvat.shape2df(shape, parent, track_id=5)
        assert len(result) == 1
        assert set(result.columns) == (set(cvat.df_columns_type) - {'true_frame'})
        row = result.iloc[0]
        assert row['track_id'] == 5
        assert row['label'] == 'car'
        assert row['type'] == 'polygon'
        assert row['frame'] == 4
        assert row['points'] == [1, 2, 3, 4]
        assert row['attributes'] == ['a']
        assert row['mutable_attributes'] == ['m']
        assert row['group'] == 2
        assert row['source'] == 'auto'
        assert row['elements'] == ['e']
        assert row['z_order'] == 5
        assert not row['occluded']
        assert not row['outside']
        assert row['rotation'] == 0.0
        assert row['attribs'] == {}

    def test_track_id_argument_overrides_and_true_frame_ignored(self) -> None:
        """track_id из аргумента важнее shape/parent, true_frame игнорируется."""
        shape = {'track_id': 99, 'true_frame': 77, 'label': 'car'}
        parent = {'track_id': 88, 'label': 'bus', 'z_order': 3}
        result = cvat.shape2df(shape, parent, track_id=7)
        row = result.iloc[0]
        assert row['track_id'] == 7
        assert row['label'] == 'car'
        assert row['z_order'] == 3
        assert 'true_frame' not in result.columns

    def test_appends_to_existing_df(self) -> None:
        """При переданном df строка добавляется в конец без сброса индекса."""
        existing = cvat.add_row2df(label='old', frame=0, true_frame=0)
        result = cvat.shape2df({'label': 'new'}, df=existing)
        assert len(existing) == 1
        assert len(result) == 2
        assert result['label'].tolist() == ['old', 'new']
        assert result.index.tolist() == [0, 0]
        assert result.iloc[1]['frame'] == 0
        assert pd.isna(result.iloc[1]['true_frame'])

    def test_unused_shape_field_raises_key_error(self) -> None:
        """Неизвестное поле shape приводит к KeyError."""
        with pytest.raises(KeyError, match='bad_field'):
            cvat.shape2df({'bad_field': 1})

    def test_unused_parent_field_raises_key_error(self) -> None:
        """Неизвестное поле parent приводит к KeyError."""
        with pytest.raises(KeyError, match='parent_bad'):
            cvat.shape2df({'label': 'x'}, {'parent_bad': 1})


class TestDf2Annotations:
    """Тесты для функции df2annotations."""

    def test_empty_df_returns_empty_annotations(self) -> None:
        """Для пустого датафрейма возвращаются пустые списки."""
        result = cvat.df2annotations(cvat.new_df())
        assert result == {
            'version': 0,
            'tags': [],
            'shapes': [],
            'tracks': [],
        }

    def test_converts_tags_shapes_and_tracks(self) -> None:
        """Теги, формы и треки преобразуются в структуру annotations.json."""
        df = cvat.new_df()
        df = cvat.add_row2df(
            df,
            type='tag',
            label='tag1',
            frame=2,
            true_frame=2,
            group=1,
            source='manual',
            attributes=['ta'],
            mutable_attributes=['tm'],
        )
        df = cvat.add_row2df(
            df,
            type='polygon',
            label='shape_obj',
            frame=3,
            true_frame=3,
            group=2,
            source='auto',
            attributes=['sa'],
            mutable_attributes=['sm'],
            elements=['e'],
            points=[1, 2, 3, 4],
            occluded=True,
            outside=False,
            z_order=1,
            rotation=0.5,
        )
        df = cvat.add_row2df(
            df,
            type='polygon',
            label='track_obj',
            frame=5,
            true_frame=5,
            track_id=0,
            group=3,
            source='auto',
            attributes=['imm5'],
            mutable_attributes=['mut5'],
            elements=['el5'],
            points=[1, 2, 3, 4],
            occluded=True,
            outside=False,
            z_order=1,
            rotation=0.25,
        )
        df = cvat.add_row2df(
            df,
            type='polygon',
            label='track_obj',
            frame=0,
            true_frame=0,
            track_id=0,
            group=3,
            source='auto',
            attributes=['imm0'],
            mutable_attributes=['mut0'],
            elements=['el0'],
            points=[9, 10, 11, 12],
            occluded=False,
            outside=True,
            z_order=2,
            rotation=0.0,
        )
        result = cvat.df2annotations(df)
        expected = {
            'version': 0,
            'tags': [
                {
                    'frame': 2,
                    'group': 1,
                    'source': 'manual',
                    'attributes': ['ta', 'tm'],
                    'label': 'tag1',
                },
            ],
            'shapes': [
                {
                    'group': 2,
                    'source': 'auto',
                    'attributes': ['sa', 'sm'],
                    'elements': ['e'],
                    'label': 'shape_obj',
                    'type': 'polygon',
                    'occluded': True,
                    'outside': False,
                    'z_order': 1,
                    'rotation': 0.5,
                    'points': [1, 2, 3, 4],
                    'frame': 3,
                },
            ],
            'tracks': [
                {
                    'group': 3,
                    'source': 'auto',
                    'attributes': ['imm0'],
                    'elements': ['el0'],
                    'label': 'track_obj',
                    'frame': 0,
                    'shapes': [
                        {
                            'type': 'polygon',
                            'occluded': True,
                            'outside': False,
                            'z_order': 1,
                            'rotation': 0.25,
                            'points': [1, 2, 3, 4],
                            'frame': 5,
                            'attributes': ['mut5'],
                        },
                        {
                            'type': 'polygon',
                            'occluded': False,
                            'outside': True,
                            'z_order': 2,
                            'rotation': 0.0,
                            'points': [9, 10, 11, 12],
                            'frame': 0,
                            'attributes': ['mut0'],
                        },
                    ],
                },
            ],
        }
        assert result == expected
        assert df.loc[df['label'] == 'tag1', 'attributes'].iloc[0] == [
            'ta',
            'tm',
        ]
        assert df.loc[df['label'] == 'shape_obj', 'attributes'].iloc[0] == [
            'sa',
            'sm',
        ]


class TestCvatBackupTaskDir2Task:
    """Тесты для функции cvat_backup_task_dir2task."""

    def test_non_directory_returns_none(self, tmp_path: Path) -> None:
        """Для файла или несуществующего пути возвращается None."""
        file_path = tmp_path / 'file.txt'
        file_path.write_text('x', encoding='utf-8')
        assert cvat.cvat_backup_task_dir2task(file_path) is None
        assert cvat.cvat_backup_task_dir2task(tmp_path / 'missing') is None

    def test_parses_manifest_annotations_and_returns_meta(
        self,
        tmp_path: Path,
    ) -> None:
        """Задача с manifest, тегами, форме и треком парсится полностью."""
        task_dir = tmp_path / 'task'
        task_desc = make_task_desc(
            jobs=[{'start_frame': 0, 'stop_frame': 2}],
            data={'start_frame': 0, 'stop_frame': 2},
            name='my_task',
        )
        annotations = [sample_annotation()]
        prepare_task_dir(
            task_dir,
            task_desc=task_desc,
            annotations=annotations,
            manifest=[{'name': 'img', 'extension': '.png'}],
        )
        result, meta = cvat.cvat_backup_task_dir2task(
            str(task_dir),
            also_return_meta=True,
        )
        assert meta == task_desc
        assert len(result) == 1
        df, file, true_frames = result[0]
        assert file == str(task_dir / 'data' / 'img.png')
        assert {int(k): int(v) for k, v in true_frames.items()} == {
            0: 0,
            1: 1,
            2: 2,
        }
        assert len(df) == 4
        assert df['type'].tolist() == ['tag', 'polygon', 'polygon', 'polygon']
        assert df['label'].tolist() == [
            'tag1',
            'shape_car',
            'track_bus',
            'track_bus',
        ]
        assert df['frame'].tolist() == [0, 1, 0, 2]
        assert df['true_frame'].tolist() == [0, 1, 0, 2]
        assert df['track_id'].tolist() == [None, None, 0, 0]
        assert df['attributes'].tolist() == [
            ['ta'],
            ['sa'],
            ['imm'],
            ['imm'],
        ]
        assert df['mutable_attributes'].tolist() == [
            ['tm'],
            ['sm'],
            ['mut0'],
            ['mut2'],
        ]
        assert list(df.columns) == list(cvat.df_columns_type)

    def test_manifest_without_name_uses_sorted_file_fallback(
        self,
        tmp_path: Path,
    ) -> None:
        """Manifest без name игнорируется, файлы ищутся в data и сортируются."""
        task_dir = tmp_path / 'task_fallback_multi'
        task_desc = make_task_desc(
            jobs=[{'start_frame': 0, 'stop_frame': 2}],
            data={'start_frame': 0, 'stop_frame': 2},
        )
        prepare_task_dir(
            task_dir,
            task_desc=task_desc,
            annotations=[make_annotation()],
            files=('b.png', 'a.jpg', 'note.txt'),
            manifest=[{'extension': '.png'}],
        )
        result = cvat.cvat_backup_task_dir2task(str(task_dir))
        df, file, true_frames = result[0]
        assert file == [
            str(task_dir / 'data' / 'a.jpg'),
            str(task_dir / 'data' / 'b.png'),
        ]
        assert len(df) == 0
        assert list(df.columns) == list(cvat.df_columns_type)
        assert {int(k): int(v) for k, v in true_frames.items()} == {
            0: 0,
            1: 1,
            2: 2,
        }

    def test_manifest_with_multiple_names_returns_path_list(
        self,
        tmp_path: Path,
    ) -> None:
        """Manifest с несколькими name формирует список путей."""
        task_dir = tmp_path / 'task_manifest_multi'
        task_desc = make_task_desc(
            jobs=[{'start_frame': 0, 'stop_frame': 2}],
            data={'start_frame': 0, 'stop_frame': 2},
        )
        prepare_task_dir(
            task_dir,
            task_desc=task_desc,
            annotations=[make_annotation()],
            manifest=[
                {'name': 'first', 'extension': '.png'},
                {'name': 'second', 'extension': '.jpg'},
            ],
        )
        result = cvat.cvat_backup_task_dir2task(str(task_dir))
        df, file, _ = result[0]
        expected_file = [
            str(task_dir / 'data' / 'first.png'),
            str(task_dir / 'data' / 'second.jpg'),
        ]
        assert file == expected_file
        assert len(df) == 0

    def test_fallback_single_file_returns_string(self, tmp_path: Path) -> None:
        """Без manifest единственный файл возвращается строкой."""
        task_dir = tmp_path / 'task_single'
        task_desc = make_task_desc(
            jobs=[{'start_frame': 0, 'stop_frame': 2}],
            data={'start_frame': 0, 'stop_frame': 2},
        )
        prepare_task_dir(
            task_dir,
            task_desc=task_desc,
            annotations=[make_annotation()],
            files=('only.png',),
        )
        result = cvat.cvat_backup_task_dir2task(str(task_dir))
        df, file, _ = result[0]
        assert file == str(task_dir / 'data' / 'only.png')
        assert isinstance(file, str)
        assert len(df) == 0

    def test_empty_data_dir_gives_empty_file_list(self, tmp_path: Path) -> None:
        """При пустой папке data список файлов остаётся пустым списком."""
        task_dir = tmp_path / 'task_empty'
        task_desc = make_task_desc(
            jobs=[{'start_frame': 0, 'stop_frame': 2}],
            data={'start_frame': 0, 'stop_frame': 2},
        )
        prepare_task_dir(
            task_dir,
            task_desc=task_desc,
            annotations=[make_annotation()],
            files=(),
        )
        result = cvat.cvat_backup_task_dir2task(str(task_dir))
        _, file, _ = result[0]
        assert file == []

    def test_relative_single_file_fallback_keeps_relative_path(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """При относительном пути к задаче fallback не дублирует префикс."""
        task_dir = tmp_path / 'task'
        task_desc = make_task_desc(
            jobs=[{'start_frame': 0, 'stop_frame': 2}],
            data={'start_frame': 0, 'stop_frame': 2},
        )
        prepare_task_dir(
            task_dir,
            task_desc=task_desc,
            annotations=[make_annotation()],
            files=('only.png',),
        )
        monkeypatch.chdir(tmp_path)
        result = cvat.cvat_backup_task_dir2task('task')
        assert result[0][1] == 'task/data/only.png'

    def test_deleted_frames_and_custom_frame_filter(
        self,
        tmp_path: Path,
    ) -> None:
        """Удалённые кадры скрываются только при hide_deleted_frames."""
        task_dir = tmp_path / 'task_deleted'
        task_desc = make_task_desc(
            jobs=[{'start_frame': 0, 'stop_frame': 2}],
            data={
                'start_frame': 0,
                'stop_frame': 5,
                'frame_filter': 'filter=2',
                'deleted_frames': [1, 99],
            },
        )
        tags = [
            {'label': 't0', 'frame': 0},
            {'label': 't1', 'frame': 1},
            {'label': 't2', 'frame': 2},
        ]
        prepare_task_dir(
            task_dir,
            task_desc=task_desc,
            annotations=[make_annotation(tags=tags)],
        )
        hidden = cvat.cvat_backup_task_dir2task(str(task_dir))
        df_hidden, _, tfs_hidden = hidden[0]
        assert df_hidden['frame'].tolist() == [0, 2]
        assert {int(k): int(v) for k, v in tfs_hidden.items()} == {
            0: 0,
            2: 4,
        }

        visible = cvat.cvat_backup_task_dir2task(
            str(task_dir),
            hide_deleted_frames=False,
        )
        df_visible, _, tfs_visible = visible[0]
        assert df_visible['frame'].tolist() == [0, 1, 2]
        assert {int(k): int(v) for k, v in tfs_visible.items()} == {
            0: 0,
            1: 2,
            2: 4,
        }

    def test_multiple_jobs_are_zipped_with_annotations(
        self,
        tmp_path: Path,
    ) -> None:
        """Несколько подзадач дают несколько фрагментов со своими кадрами."""
        task_dir = tmp_path / 'task_multi_job'
        task_desc = make_task_desc(
            jobs=[
                {'start_frame': 0, 'stop_frame': 1},
                {'start_frame': 2, 'stop_frame': 3},
            ],
            data={'start_frame': 0, 'stop_frame': 3},
        )
        annotations = [
            make_annotation(tags=[{'label': 'j0', 'frame': 0}]),
            make_annotation(tags=[{'label': 'j2', 'frame': 2}]),
        ]
        prepare_task_dir(
            task_dir,
            task_desc=task_desc,
            annotations=annotations,
        )
        result = cvat.cvat_backup_task_dir2task(str(task_dir))
        assert len(result) == 2
        df0, _, tfs0 = result[0]
        df1, _, tfs1 = result[1]
        assert df0['frame'].tolist() == [0]
        assert df0['true_frame'].tolist() == [0]
        assert df0['label'].tolist() == ['j0']
        assert {int(k): int(v) for k, v in tfs0.items()} == {0: 0, 1: 1}
        assert df1['frame'].tolist() == [2]
        assert df1['true_frame'].tolist() == [2]
        assert df1['label'].tolist() == ['j2']
        assert {int(k): int(v) for k, v in tfs1.items()} == {2: 2, 3: 3}

    def test_missing_json_files_raise_file_not_found(
        self,
        tmp_path: Path,
    ) -> None:
        """Отсутствие task.json или annotations.json даёт FileNotFoundError."""
        missing_annotations = tmp_path / 'missing_annotations'
        missing_annotations.mkdir()
        (missing_annotations / 'task.json').write_text('{}', encoding='utf-8')
        with pytest.raises(FileNotFoundError, match=r'annotations\.json'):
            cvat.cvat_backup_task_dir2task(str(missing_annotations))

        missing_task = tmp_path / 'missing_task'
        missing_task.mkdir()
        (missing_task / 'annotations.json').write_text('[]', encoding='utf-8')
        with pytest.raises(FileNotFoundError, match=r'task\.json'):
            cvat.cvat_backup_task_dir2task(str(missing_task))

    def test_unknown_shape_field_raises_key_error(self, tmp_path: Path) -> None:
        """Неизвестное поле формы при парсинге задачи даёт KeyError."""
        task_dir = tmp_path / 'task_bad_shape'
        task_desc = make_task_desc(
            jobs=[{'start_frame': 0, 'stop_frame': 2}],
            data={'start_frame': 0, 'stop_frame': 2},
        )
        annotations = [
            make_annotation(shapes=[{'label': 'x', 'bad_field': 1}]),
        ]
        prepare_task_dir(
            task_dir,
            task_desc=task_desc,
            annotations=annotations,
        )
        with pytest.raises(KeyError, match='bad_field'):
            cvat.cvat_backup_task_dir2task(str(task_dir))

    def test_out_of_range_frame_raises_key_error(self, tmp_path: Path) -> None:
        """Кадр, отсутствующий в true_frames, даёт KeyError."""
        task_dir = tmp_path / 'task_bad_frame'
        task_desc = make_task_desc(
            jobs=[{'start_frame': 0, 'stop_frame': 2}],
            data={'start_frame': 0, 'stop_frame': 2},
        )
        annotations = [make_annotation(shapes=[{'frame': 9}])]
        prepare_task_dir(
            task_dir,
            task_desc=task_desc,
            annotations=annotations,
        )
        with pytest.raises(KeyError, match='9'):
            cvat.cvat_backup_task_dir2task(str(task_dir))

    def test_track_without_shapes_raises_type_error(
        self,
        tmp_path: Path,
    ) -> None:
        """Трек без shapes приводит к TypeError при обработке None."""
        task_dir = tmp_path / 'task_empty_track'
        task_desc = make_task_desc(
            jobs=[{'start_frame': 0, 'stop_frame': 2}],
            data={'start_frame': 0, 'stop_frame': 2},
        )
        annotations = [
            make_annotation(
                tracks=[{'label': 'car', 'attributes': [], 'shapes': []}],
            ),
        ]
        prepare_task_dir(
            task_dir,
            task_desc=task_desc,
            annotations=annotations,
        )
        with pytest.raises(TypeError, match='NoneType'):
            cvat.cvat_backup_task_dir2task(str(task_dir))

    def test_missing_job_boundaries_raise_key_error(
        self,
        tmp_path: Path,
    ) -> None:
        """Отсутствие границ подзадачи в job даёт KeyError."""
        task_dir = tmp_path / 'task_bad_job'
        task_desc = make_task_desc(
            jobs=[{}],
            data={'start_frame': 0, 'stop_frame': 2},
        )
        prepare_task_dir(
            task_dir,
            task_desc=task_desc,
            annotations=[make_annotation()],
        )
        with pytest.raises(KeyError, match='start_frame'):
            cvat.cvat_backup_task_dir2task(str(task_dir))


class TestCvatBackups2RawTasks:
    """Тесты для функции cvat_backups2raw_tasks."""

    def test_traverses_dirs_filters_empty_and_passes_desc(
        self,
        tmp_path: Path,
        mpmap_calls: list[tuple[str | None, int]],
    ) -> None:
        """Обходятся только папки датасетов, пустые задачи отбрасываются."""
        root = tmp_path / 'backups'
        root.mkdir()
        (root / 'stray.txt').write_text('x', encoding='utf-8')
        dataset_dir = root / 'dataset1'
        dataset_dir.mkdir()
        (dataset_dir / 'not_a_task.txt').write_text('x', encoding='utf-8')
        task_dir = dataset_dir / 'valid_task'
        task_desc = make_task_desc(
            jobs=[{'start_frame': 0, 'stop_frame': 2}],
            data={'start_frame': 0, 'stop_frame': 2},
        )
        prepare_task_dir(
            task_dir,
            task_desc=task_desc,
            annotations=[make_annotation()],
        )
        (root / 'empty_dataset').mkdir()

        result = cvat.cvat_backups2raw_tasks(str(root), desc='parse')
        assert mpmap_calls == [('parse', 2)]
        assert len(result) == 1
        parsed_task = result[0]
        assert len(parsed_task) == 1
        df, file, true_frames = parsed_task[0]
        assert file == str(task_dir / 'data' / 'img.png')
        assert len(df) == 0
        assert {int(k): int(v) for k, v in true_frames.items()} == {
            0: 0,
            1: 1,
            2: 2,
        }

    def test_empty_root_returns_empty_list(
        self,
        tmp_path: Path,
        mpmap_calls: list[tuple[str | None, int]],
    ) -> None:
        """Для пустого корня возвращается пустой список."""
        root = tmp_path / 'empty_backups'
        root.mkdir()
        result = cvat.cvat_backups2raw_tasks(root)
        assert result == []
        assert mpmap_calls == [(None, 0)]

    def test_missing_root_raises_file_not_found(self, tmp_path: Path) -> None:
        """Несуществующий корень приводит к FileNotFoundError."""
        missing = tmp_path / 'missing_backups'
        with pytest.raises(FileNotFoundError, match='missing_backups'):
            cvat.cvat_backups2raw_tasks(str(missing))


class TestGetRelatedFiles:
    """Тесты для функции get_related_files."""

    def test_single_string_returns_dict_with_related_files(
        self,
        tmp_path: Path,
    ) -> None:
        """Для строки-картинки возвращается словарь связанных файлов."""
        data_dir = tmp_path / 'data'
        image = save_image(data_dir / 'photo.png', (7, 5))
        related_dir = data_dir / 'related_images' / 'photo_png'
        image_a = save_image(related_dir / 'a.png', (2, 2))
        image_b = save_image(related_dir / 'nested' / 'b.jpg', (3, 3))
        note = related_dir / 'note.txt'
        note.write_text('text', encoding='utf-8')

        result = cvat.get_related_files(str(image))
        assert set(result.keys()) == {str(image)}
        assert set(result[str(image)]) == {
            str(image_a),
            str(image_b),
            str(note),
        }

        images_only = cvat.get_related_files(str(image), images_only=True)
        assert set(images_only[str(image)]) == {
            str(image_a),
            str(image_b),
        }

    def test_list_input_missing_related_dir_and_empty_input(
        self,
        tmp_path: Path,
    ) -> None:
        """Список файлов обрабатывается поштучно, без папки список пуст."""
        data_dir = tmp_path / 'data2'
        image_one = save_image(data_dir / 'one.jpg', (4, 4))
        related_dir = data_dir / 'related_images' / 'one_jpg'
        related_image = save_image(related_dir / 'r.png', (1, 1))
        image_two = save_image(data_dir / 'two.jpg', (5, 5))

        result = cvat.get_related_files([str(image_one), str(image_two)])
        assert list(result.keys()) == [str(image_one), str(image_two)]
        assert result[str(image_one)] == [str(related_image)]
        assert result[str(image_two)] == []
        assert cvat.get_related_files([]) == {}
        assert cvat.get_related_files([], as_manifest=True) == []

    def test_path_object_raises_type_error(self, tmp_path: Path) -> None:
        """Path не считается одиночным файлом и падает при итерации."""
        with pytest.raises(TypeError, match='not iterable'):
            cvat.get_related_files(tmp_path / 'image.png')

    def test_as_manifest_returns_metadata_and_relative_paths(
        self,
        tmp_path: Path,
    ) -> None:
        """В режиме manifest возвращаются размеры и относительные пути."""
        data_dir = tmp_path / 'data3'
        image = save_image(data_dir / 'photo.png', (7, 5))
        related_dir = data_dir / 'related_images' / 'photo_png'
        save_image(related_dir / 'a.png', (2, 2))
        save_image(related_dir / 'nested' / 'b.jpg', (3, 3))
        (related_dir / 'note.txt').write_text('text', encoding='utf-8')

        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ResourceWarning)
            result = cvat.get_related_files(
                str(image),
                images_only=True,
                as_manifest=True,
            )
            gc.collect()
        assert len(result) == 1
        entry = result[0]
        assert entry['name'] == 'photo'
        assert entry['extension'] == '.png'
        assert entry['width'] == 7
        assert entry['height'] == 5
        assert set(entry['meta']['related_images']) == {
            'related_images/photo_png/a.png',
            'related_images/photo_png/nested/b.jpg',
        }

    def test_as_manifest_without_extension_and_missing_related_dir(
        self,
        tmp_path: Path,
    ) -> None:
        """В manifest попадает файл без расширения и без related_images."""
        data_dir = tmp_path / 'data4'
        data_dir.mkdir(parents=True)
        image_no_ext = data_dir / 'photo'
        Image.new('RGB', (6, 8)).save(image_no_ext, format='PNG')

        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ResourceWarning)
            result = cvat.get_related_files(
                [str(image_no_ext)],
                as_manifest=True,
            )
            gc.collect()
        assert result == [
            {
                'name': 'photo',
                'extension': '',
                'width': 6,
                'height': 8,
                'meta': {'related_images': []},
            },
        ]


class TestCvatBackupTaskDir2Info:
    """Тесты для функции cvat_backup_task_dir2info."""

    @pytest.mark.parametrize(
        ('proj_dir_name', 'expected_proj'),
        [
            ('project_myproj_backup_2023_01_01_12_00_00', 'myproj'),
            ('PROJECT_UP_BACKUP_2025_12_31_23_59_59', 'UP'),
            ('plainproj', 'plainproj'),
            ('project_onlypref', 'onlypref'),
            ('only_backup_2023_01_01_12_00_00', 'only'),
            ('prefix_backup_badlen', 'prefix_backup_badlen'),
        ],
    )
    def test_strips_project_prefix_and_backup_suffix(
        self,
        tmp_path: Path,
        proj_dir_name: str,
        expected_proj: str,
    ) -> None:
        """Префикс project_ и суффикс _backup с датой отбрасываются."""
        task_dir = make_info_task(tmp_path, proj_dir_name)
        result = cvat.cvat_backup_task_dir2info(task_dir)
        assert result == {
            'proj_name': expected_proj,
            'task_name': 'task_name',
            'task_subset': 'train',
            'task_status': 'completed',
        }

    def test_accepts_list_tuple_file_and_data_dir(
        self,
        tmp_path: Path,
    ) -> None:
        """Поддерживаются список, кортеж, файл и папка data."""
        task_dir = make_info_task(tmp_path, 'abc')
        expected = {
            'proj_name': 'abc',
            'task_name': 'task_name',
            'task_subset': 'train',
            'task_status': 'completed',
        }
        assert cvat.cvat_backup_task_dir2info([str(task_dir)]) == expected
        assert cvat.cvat_backup_task_dir2info((str(task_dir),)) == expected
        assert cvat.cvat_backup_task_dir2info(str(task_dir)) == expected
        assert cvat.cvat_backup_task_dir2info(task_dir) == expected

        data_dir = task_dir / 'data'
        data_file = data_dir / 'img.png'
        data_file.write_bytes(b'x')
        assert cvat.cvat_backup_task_dir2info(data_file) == expected
        task_file = task_dir / 'image.png'
        task_file.write_bytes(b'x')
        assert cvat.cvat_backup_task_dir2info(task_file) == expected
        assert cvat.cvat_backup_task_dir2info(data_dir) == expected

    def test_empty_list_raises_index_error(self) -> None:
        """Пустой список путей приводит к IndexError."""
        with pytest.raises(IndexError):
            cvat.cvat_backup_task_dir2info([])

    def test_missing_task_json_raises_file_not_found(
        self,
        tmp_path: Path,
    ) -> None:
        """Без task.json поднимается FileNotFoundError."""
        task_dir = tmp_path / 'noproj' / 'task'
        task_dir.mkdir(parents=True)
        with pytest.raises(FileNotFoundError, match=r'task\.json'):
            cvat.cvat_backup_task_dir2info(task_dir)

    def test_missing_task_key_raises_key_error(self, tmp_path: Path) -> None:
        """Отсутствие subset в task.json даёт KeyError."""
        task_dir = make_info_task(tmp_path, 'keyproj', {'name': 'x'})
        with pytest.raises(KeyError, match='subset'):
            cvat.cvat_backup_task_dir2info(task_dir)


class TestList2Tuple:
    """Тесты для функции list2tuple."""

    def test_list_becomes_tuple(self) -> None:
        """Список преобразуется в кортеж."""
        result = cvat.list2tuple([1, 2, 3])
        assert result == (1, 2, 3)
        assert isinstance(result, tuple)

    def test_non_list_returned_unchanged(self) -> None:
        """Не-список возвращается без изменений."""
        tuple_value = (1, 2)
        mapping = {'a': 1}
        assert cvat.list2tuple(tuple_value) is tuple_value
        assert cvat.list2tuple(mapping) is mapping
        assert cvat.list2tuple('abc') == 'abc'
        assert cvat.list2tuple(None) is None


class TestTuple2List:
    """Тесты для функции tuple2list."""

    def test_tuple_becomes_list(self) -> None:
        """Кортеж преобразуется в список."""
        result = cvat.tuple2list((1, 2))
        assert result == [1, 2]
        assert isinstance(result, list)

    def test_non_tuple_returned_unchanged(self) -> None:
        """Не-кортеж возвращается без изменений."""
        list_value = [1, 2]
        assert cvat.tuple2list(list_value) is list_value
        assert cvat.tuple2list('abc') == 'abc'
        assert cvat.tuple2list(None) is None


class TestApplyFunc2DfColumns:
    """Тесты для функции apply_func2df_columns."""

    def test_empty_df_returned_unchanged_even_with_invalid_columns(self) -> None:
        """Пустой датафрейм возвращается без проверки columns."""
        df = cvat.new_df()
        result = cvat.apply_func2df_columns(df, str.upper, columns=123)
        assert result is df

    def test_all_and_none_apply_to_every_column(self) -> None:
        """columns='all' и columns=None обрабатывают все столбцы."""
        df = pd.DataFrame({'a': ['x', 'y'], 'b': [1, 2]})
        result_all = cvat.apply_func2df_columns(
            df,
            lambda column: column.astype(str),
            columns='all',
        )
        assert result_all.to_dict('list') == {'a': ['x', 'y'], 'b': ['1', '2']}
        result_none = cvat.apply_func2df_columns(
            df,
            lambda column: column.astype(str),
        )
        assert result_none.to_dict('list') == {
            'a': ['x', 'y'],
            'b': ['1', '2'],
        }
        assert df['b'].tolist() == [1, 2]

    def test_string_and_sequence_columns_modify_in_place(self) -> None:
        """Строка и коллекции имён столбцов обрабатываются на месте."""
        df = pd.DataFrame({'label': ['a', 'b'], 'other': ['x', 'y']})
        source = df.copy()
        result = cvat.apply_func2df_columns(source, str.upper, columns='label')
        assert result is source
        assert source['label'].tolist() == ['A', 'B']
        assert source['other'].tolist() == ['x', 'y']

        for columns in (['label', 'missing'], ('label',), {'label'}):
            current = df.copy()
            transformed = cvat.apply_func2df_columns(
                current,
                str.upper,
                columns=columns,
            )
            assert transformed['label'].tolist() == ['A', 'B']
            assert transformed['other'].tolist() == ['x', 'y']

    def test_missing_columns_only_returns_unchanged(self) -> None:
        """Если ни одного столбца не найдено, датафрейм не меняется."""
        df = pd.DataFrame({'label': ['a']})
        result = cvat.apply_func2df_columns(df, str.upper, columns=['missing'])
        assert result is df
        assert result['label'].tolist() == ['a']

    def test_invalid_columns_type_raises_value_error(self) -> None:
        """Некорректный тип columns приводит к ValueError."""
        df = pd.DataFrame({'label': ['a']})
        for invalid in (123, {'label': 1}):
            with pytest.raises(ValueError, match='Неожиданный тип columns'):
                cvat.apply_func2df_columns(df, str.upper, columns=invalid)


class TestDfList2Tuple:
    """Тесты для функции df_list2tuple."""

    def test_converts_default_list_columns_in_place(self) -> None:
        """Стандартные list-колонки переводятся в кортежи на месте."""
        df = cvat.add_row2df(
            label='car',
            frame=1,
            true_frame=1,
            points=[1, 2],
            attributes=['a'],
            mutable_attributes=['m'],
            elements=['e'],
            extra=5,
        )
        result = cvat.df_list2tuple(df)
        assert result is df
        row = df.iloc[0]
        assert row['points'] == (1, 2)
        assert row['attributes'] == ('a',)
        assert row['mutable_attributes'] == ('m',)
        assert row['elements'] == ('e',)
        assert isinstance(row['points'], tuple)
        assert isinstance(row['attributes'], tuple)
        assert isinstance(row['mutable_attributes'], tuple)
        assert isinstance(row['elements'], tuple)
        assert row['attribs'] == {'extra': 5}
        assert row['label'] == 'car'

    def test_custom_columns_only_convert_selected(self) -> None:
        """При указании columns преобразуются только выбранные столбцы."""
        df = pd.DataFrame({'a': [[1]], 'b': [[2]]})
        cvat.df_list2tuple(df, columns=['a'])
        assert df.iloc[0]['a'] == (1,)
        assert isinstance(df.iloc[0]['a'], tuple)
        assert df.iloc[0]['b'] == [2]
        assert isinstance(df.iloc[0]['b'], list)


class TestDfTuple2List:
    """Тесты для функции df_tuple2list."""

    def test_converts_default_tuple_columns(self) -> None:
        """Стандартные list-колонки после хеширования снова становятся списками."""
        df = cvat.add_row2df(
            label='car',
            frame=1,
            true_frame=1,
            points=[1, 2],
            attributes=['a'],
            mutable_attributes=['m'],
            elements=['e'],
        )
        cvat.df_list2tuple(df)
        result = cvat.df_tuple2list(df)
        assert result is df
        row = df.iloc[0]
        assert row['points'] == [1, 2]
        assert row['attributes'] == ['a']
        assert row['mutable_attributes'] == ['m']
        assert row['elements'] == ['e']
        assert isinstance(row['points'], list)
        assert isinstance(row['attributes'], list)
        assert isinstance(row['mutable_attributes'], list)
        assert isinstance(row['elements'], list)

    def test_custom_columns_only_convert_selected(self) -> None:
        """При указании columns преобразуются только выбранные столбцы."""
        df = pd.DataFrame({'a': [(1,)], 'b': [(2,)]})
        cvat.df_tuple2list(df, columns=['a'])
        assert df.iloc[0]['a'] == [1]
        assert isinstance(df.iloc[0]['a'], list)
        assert df.iloc[0]['b'] == (2,)
        assert isinstance(df.iloc[0]['b'], tuple)


class TestDfSave:
    """Тесты для функции df_save."""

    def test_default_filename_roundtrip(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Сохранение в df.tsv по умолчанию даёт корректный TSV."""
        monkeypatch.chdir(tmp_path)
        df = cvat.new_df()
        df = cvat.add_row2df(
            df,
            label='car',
            frame=3,
            true_frame=3,
            track_id=7,
            points=[1, 2, 3, 4],
            attributes=['a'],
            mutable_attributes=['m'],
            elements=['e'],
            extra=5,
        )
        df = cvat.add_row2df(
            df,
            label='bus',
            frame=0,
            true_frame=0,
            occluded=True,
            outside=True,
            z_order=2,
            rotation=1.5,
        )
        result = cvat.df_save(df)
        assert result is None
        saved = tmp_path / 'df.tsv'
        assert saved.exists()
        text = saved.read_text(encoding='utf-8')
        lines = text.splitlines()
        assert len(lines) == 3
        assert lines[0].split('\t')[0] == 'track_id'
        assert '\t' in lines[1]
        assert any(line.startswith('None\t') for line in lines)
        loaded = cvat.df_load()
        assert loaded.to_dict('records') == df.to_dict('records')
        assert loaded['track_id'].tolist() == [7, None]

    def test_custom_path_converts_tuples_and_mutates_df(
        self,
        tmp_path: Path,
    ) -> None:
        """Перед сохранением кортежи в df превращаются обратно в списки."""
        df = cvat.add_row2df(
            label='car',
            frame=0,
            true_frame=0,
            points=[1, 2],
            attributes=['a'],
            mutable_attributes=['m'],
            elements=['e'],
        )
        cvat.df_list2tuple(df)
        path = tmp_path / 'custom.tsv'
        result = cvat.df_save(df, str(path))
        assert result is None
        row = df.iloc[0]
        assert row['points'] == [1, 2]
        assert row['attributes'] == ['a']
        assert row['mutable_attributes'] == ['m']
        assert row['elements'] == ['e']
        assert isinstance(row['points'], list)
        loaded = cvat.df_load(str(path))
        assert loaded.iloc[0]['points'] == [1, 2]
        assert loaded.iloc[0]['attributes'] == ['a']

    def test_empty_dataframe_roundtrip(self, tmp_path: Path) -> None:
        """Пустой датафрейм сохраняется и загружается без потери колонок."""
        path = tmp_path / 'empty.tsv'
        df = cvat.new_df()
        result = cvat.df_save(df, path)
        assert result is None
        loaded = cvat.df_load(path)
        assert len(loaded) == 0
        assert list(loaded.columns) == list(cvat.df_columns_type)


class TestDfLoad:
    """Тесты для функции df_load."""

    def test_non_string_cells_are_kept(self, tmp_path: Path) -> None:
        """Ячейки, разобранные pandas не в строки, не проходят literal_eval."""
        path = tmp_path / 'custom.tsv'
        row = default_tsv_row()
        row[5] = ''
        row[10] = '5'
        write_custom_tsv(path, row)
        loaded = cvat.df_load(str(path))
        record = loaded.iloc[0]
        assert record['track_id'] is None
        assert pd.isna(record['points'])
        assert record['attributes'] == 5
        assert record['mutable_attributes'] == []
        assert record['attribs'] == {}
        assert record['elements'] == []
        assert bool(record['occluded']) is False
        assert record['frame'] == 0

    def test_malformed_literal_raises_syntax_error(self, tmp_path: Path) -> None:
        """Некорректный литерал в points даёт SyntaxError."""
        path = tmp_path / 'bad_literal.tsv'
        row = default_tsv_row()
        row[5] = '['
        write_custom_tsv(path, row)
        with pytest.raises(SyntaxError, match='never closed'):
            cvat.df_load(str(path))

    def test_invalid_track_id_raises_value_error(self, tmp_path: Path) -> None:
        """Нечисловой track_id приводит к ValueError."""
        path = tmp_path / 'bad_track_id.tsv'
        row = default_tsv_row()
        row[0] = 'abc'
        write_custom_tsv(path, row)
        with pytest.raises(ValueError, match='abc'):
            cvat.df_load(str(path))

    def test_missing_file_raises_file_not_found(self, tmp_path: Path) -> None:
        """Отсутствующий файл даёт FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match=r'missing\.tsv'):
            cvat.df_load(str(tmp_path / 'missing.tsv'))

    def test_missing_columns_raises_key_error(self, tmp_path: Path) -> None:
        """Неполный TSV приводит к KeyError."""
        path = tmp_path / 'missing_columns.tsv'
        path.write_text('track_id\nNone\n', encoding='utf-8')
        with pytest.raises(KeyError, match='points'):
            cvat.df_load(str(path))


class TestDropLabelDuplicates:
    """Тесты для функций удаления дублей разметки."""

    def test_dict_attribs_raises_type_error(self) -> None:
        """Стандартный словарь attribs делает строки нехешируемыми."""
        df = cvat.add_row2df(
            label='car',
            frame=0,
            true_frame=0,
            points=[1, 2],
        )
        df = cvat.add_row2df(
            df,
            label='car',
            frame=0,
            true_frame=0,
            points=[1, 2],
        )
        task = [(df, 'file.png', {0: 0})]
        with pytest.raises(TypeError, match='unhashable type'):
            cvat.drop_label_duplicates_in_task(task)
        assert isinstance(df.iloc[0]['points'], tuple)

    def test_no_duplicates_returns_same_subtask_with_tuples(self) -> None:
        """Без дублей подзадача возвращается с кортежами в list-колонках."""
        df = make_hashable_attribs(
            cvat.add_row2df(
                label='car',
                frame=0,
                true_frame=0,
                points=[1, 2],
                attributes=['a'],
                mutable_attributes=['m'],
                elements=['e'],
            ),
        )
        file_value = ['img1.png', 'img2.png']
        true_frames = {0: 0}
        result = cvat.drop_label_duplicates_in_task(
            [(df, file_value, true_frames)],
        )
        assert len(result) == 1
        out_df, out_file, out_true_frames = result[0]
        assert out_df is df
        assert out_file is file_value
        assert out_true_frames is true_frames
        row = out_df.iloc[0]
        assert row['points'] == (1, 2)
        assert row['attributes'] == ('a',)
        assert row['mutable_attributes'] == ('m',)
        assert row['elements'] == ('e',)
        assert isinstance(row['points'], tuple)
        assert row['attribs'] is None

    def test_duplicates_are_kept_and_lists_restored(self) -> None:
        """Дубликаты фактически не удаляются, а списки восстанавливаются."""
        df = cvat.add_row2df(
            label='car',
            frame=0,
            true_frame=0,
            points=[1, 2],
            attributes=['a'],
            mutable_attributes=['m'],
            elements=['e'],
        )
        df = cvat.add_row2df(
            df,
            label='car',
            frame=0,
            true_frame=0,
            points=[1, 2],
            attributes=['a'],
            mutable_attributes=['m'],
            elements=['e'],
        )
        df = make_hashable_attribs(df)
        result = cvat.drop_label_duplicates_in_task(
            [(df, 'file.png', {0: 0})],
        )
        out_df = result[0][0]
        assert out_df is df
        assert len(out_df) == 2
        row = out_df.iloc[0]
        assert row['points'] == [1, 2]
        assert row['attributes'] == ['a']
        assert row['mutable_attributes'] == ['m']
        assert row['elements'] == ['e']
        assert isinstance(row['points'], list)
        assert isinstance(row['attributes'], list)
        assert isinstance(row['mutable_attributes'], list)
        assert isinstance(row['elements'], list)

    def test_empty_subtask_and_empty_task(self) -> None:
        """Пустая подзадача и пустой список задач обрабатываются корректно."""
        empty = cvat.new_df()
        result = cvat.drop_label_duplicates_in_task(
            [(empty, 'file.png', {})],
        )
        assert len(result) == 1
        assert result[0][0] is empty
        assert result[0][1] == 'file.png'
        assert result[0][2] == {}
        assert cvat.drop_label_duplicates_in_task([]) == []


class TestDropLabelDuplicatesInTasks:
    """Тесты для функции drop_label_duplicates_in_tasks."""

    def test_uses_mpmap_and_passes_desc(
        self,
        mpmap_calls: list[tuple[str | None, int]],
    ) -> None:
        """Функция делегирует обработку mpmap и передаёт desc."""
        df = make_hashable_attribs(
            cvat.add_row2df(
                label='car',
                frame=0,
                true_frame=0,
                points=[1, 2],
            ),
        )
        subtask = (df, 'file.png', {0: 0})
        result = cvat.drop_label_duplicates_in_tasks(
            [[subtask]],
            desc='dedup',
        )
        assert mpmap_calls == [('dedup', 1)]
        assert len(result) == 1
        out_df, out_file, out_true_frames = result[0][0]
        assert out_df is df
        assert out_file == 'file.png'
        assert out_true_frames == {0: 0}

    def test_default_desc_and_empty_list(
        self,
        mpmap_calls: list[tuple[str | None, int]],
    ) -> None:
        """Для пустого списка задач mpmap вызывается с desc=None."""
        result = cvat.drop_label_duplicates_in_tasks([])
        assert result == []
        assert mpmap_calls == [(None, 0)]


# points_geometry:
@pytest.fixture
def square_polygon() -> CVATPoints:
    """Полигон-квадрат 4x4 с размерами изображения и атрибутами."""
    return CVATPoints(
        [[0, 0], [4, 0], [4, 4], [0, 4]],
        'polygon',
        imsize=(10, 10),
        attribs={'label': 'square'},
    )


class TestTriangle:
    """Тесты для класса Triangle."""

    def test_init_area_center_and_cache(self) -> None:
        """Площадь со знаком и центр масс вычисляются и кэшируются."""
        triangle = Triangle([0, 0, 0, 1, 1, 0])

        assert triangle.points.shape == (3, 2)
        assert triangle.area() == pytest.approx(0.5)
        assert triangle.area() == pytest.approx(0.5)
        assert np.allclose(triangle.center(), [1 / 3, 1 / 3])
        assert np.allclose(triangle.center(), [1 / 3, 1 / 3])

    def test_negative_signed_area(self) -> None:
        """При противоположном обходе площадь отрицательна."""
        triangle = Triangle([(0, 0), (1, 0), (0, 1)])

        assert triangle.area() == pytest.approx(-0.5)

    def test_invalid_points_shape(self) -> None:
        """Неверное число координат приводит к ошибке reshape."""
        with pytest.raises(ValueError, match='reshape'):
            Triangle([0, 0, 0])

    def test_triangles_area_and_center(self) -> None:
        """Общие площадь и центр масс списка треугольников."""
        triangle1 = Triangle([0, 0, 0, 1, 1, 0])
        triangle2 = Triangle([(2, 0), (2, 1), (4, 0)])

        assert Triangle.triangles_area([triangle1, triangle2]) == pytest.approx(1.5)
        assert Triangle.triangles_area([]) == 0

        area, center = Triangle.triangles_area_center([triangle1, triangle2])
        assert area == pytest.approx(1.5)
        assert np.allclose(center, [17 / 9, 1 / 3])

        assert np.allclose(
            Triangle.triangles_center([triangle1, triangle2]),
            [17 / 9, 1 / 3],
        )

    def test_triangles_area_center_zero_area(self) -> None:
        """При нулевой суммарной площади берётся центр описанного прямоугольника."""
        triangle = Triangle([0, 0, 2, 0, 4, 0])

        area, center = Triangle.triangles_area_center([triangle])

        assert area == 0
        assert np.allclose(center, [2, 0])
        assert np.allclose(Triangle.triangles_center([triangle]), [2, 0])

    def test_poly2triangles_without_and_with_center(self) -> None:
        """Разбиение многоугольника на треугольники с явным и неявным центром."""
        points = np.array([[0, 0], [4, 0], [4, 4], [0, 4]])

        triangles = Triangle.poly2triangles(points)
        assert len(triangles) == 2
        assert np.array_equal(triangles[0].points, [[0, 0], [4, 0], [4, 4]])
        assert np.array_equal(triangles[1].points, [[0, 0], [4, 4], [0, 4]])

        with_center = Triangle.poly2triangles(points, center=[2, 2])
        assert len(with_center) == 4
        assert np.array_equal(with_center[0].points, [[2, 2], [0, 0], [4, 0]])
        assert np.array_equal(with_center[-1].points, [[2, 2], [0, 4], [0, 0]])

    def test_poly2triangles_requires_three_points(self) -> None:
        """Для разбиения нужно минимум три точки."""
        with pytest.raises(AssertionError):
            Triangle.poly2triangles(np.array([[0, 0], [1, 1]]))

    def test_poly_area_and_center(self) -> None:
        """Площадь и центр масс многоугольника, включая вырожденный случай."""
        points = np.array([[0, 0], [4, 0], [4, 4], [0, 4]])

        assert Triangle.poly_area(points) == pytest.approx(-16.0)
        assert np.allclose(Triangle.poly_center(points), [2, 2])

        area, center = Triangle.poly_area_center(points)
        assert area == pytest.approx(-16.0)
        assert np.allclose(center, [2, 2])

        collinear = np.array([[0, 0], [2, 0], [4, 0]])
        assert Triangle.poly_area(collinear) == 0
        assert np.allclose(Triangle.poly_center(collinear), [2, 0])

        area, center = Triangle.poly_area_center(collinear)
        assert area == 0
        assert np.allclose(center, [2, 0])


class TestCVATPointsInit:
    """Тесты инициализации CVATPoints."""

    def test_vector_input_and_defaults(self) -> None:
        """Вектор точек превращается в матрицу, значения по умолчанию сохраняются."""
        points = CVATPoints([1, 2, 3, 4])

        assert points.points.shape == (2, 2)
        assert np.array_equal(points.points, [[1, 2], [3, 4]])
        assert points.type == 'polygon'
        assert points.rotation == 0
        assert points.imsize is None
        assert points.attribs == {}

    def test_matrix_input_variants(self) -> None:
        """Матрица numpy сохраняется по ссылке, список списков преобразуется."""
        array = np.array([[1, 2], [3, 4]])
        from_array = CVATPoints(array)

        assert from_array.points is array
        assert from_array.points.shape == (2, 2)

        from_list = CVATPoints([[5, 6], [7, 8]])
        assert isinstance(from_list.points, np.ndarray)
        assert np.array_equal(from_list.points, [[5, 6], [7, 8]])

    @pytest.mark.parametrize(
        ('points', 'pattern'),
        [
            (np.zeros((2, 3)), r'points\.shape\[1\] != 2'),
            (np.zeros((2, 2, 2)), 'должен быть либо вектором'),
            (np.array(5), 'должен быть либо вектором'),
        ],
    )
    def test_invalid_shape_raises(self, points: np.ndarray, pattern: str) -> None:
        """Некорректная размерность или число столбцов дают ValueError."""
        with pytest.raises(ValueError, match=pattern):
            CVATPoints(points)

    def test_odd_vector_length_raises(self) -> None:
        """Нечётная длина плоского вектора не раскладывается в пары координат."""
        with pytest.raises(ValueError, match='reshape array of size 3'):
            CVATPoints([1, 2, 3])

    def test_rotation_applied_immediately(self) -> None:
        """Ненулевой угол при rotate_immediately=True сразу поворачивает точки."""
        points = CVATPoints(
            [[-1, -1], [1, -1], [1, 1], [-1, 1]],
            'polygon',
            rotation=90,
            imsize=(10, 10),
            attribs={'a': 1},
        )

        assert points.type == 'polygon'
        assert points.rotation == 0
        assert points.imsize == (10, 10)
        assert points.attribs == {'a': 1}
        assert np.allclose(points.points, [[1, -1], [1, 1], [-1, 1], [-1, -1]])

    def test_rotation_deferred(self) -> None:
        """При rotate_immediately=False поворот и тип сохраняются без изменений."""
        points = CVATPoints(
            [1, 2, 3, 4],
            'rectangle',
            rotation=90,
            imsize=(10, 20),
            rotate_immediately=False,
            attribs={'a': 1},
        )

        assert points.type == 'rectangle'
        assert points.rotation == 90
        assert points.imsize == (10, 20)
        assert points.attribs == {'a': 1}
        assert np.array_equal(points.points, [[1, 2], [3, 4]])

    def test_full_turn_immediate_rotation_raises_keyword_error(self) -> None:
        """Полный оборот при немедленном повороте падает из-за ключа type."""
        with pytest.raises(TypeError, match="unexpected keyword argument 'type'"):
            CVATPoints(
                [[0, 0], [1, 0], [1, 1]],
                'polygon',
                rotation=360,
            )


class TestCVATPointsCenter:
    """Тесты метода center."""

    def test_center_all_supported_types(self) -> None:
        """Центр считается усреднением точек, для эллипса берётся первая точка."""
        polygon = CVATPoints([[0, 0], [4, 0], [4, 4], [0, 4]], 'polygon')
        rectangle = CVATPoints([1, 2, 3, 4], 'rectangle')
        polyline = CVATPoints([[0, 0], [2, 0], [4, 2]], 'polyline')
        points = CVATPoints([[0, 0], [2, 4]], 'points')
        ellipse = CVATPoints([10, 20, 5, 8], 'ellipse')

        assert np.allclose(polygon.center(), [2, 2])
        assert np.allclose(rectangle.center(), [2, 3])
        assert np.allclose(polyline.center(), [2, 2 / 3])
        assert np.allclose(points.center(), [1, 2])
        assert np.allclose(ellipse.center(), [10, 20])

    def test_center_tag_returns_none(self) -> None:
        """Для тега центр не определён."""
        assert CVATPoints([], 'tag').center() is None

    def test_center_polygon_with_duplicate_points(self) -> None:
        """Повторяющиеся точки не исключаются из среднего при вызове fuse_multipoly."""
        polygon = CVATPoints(
            [[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]],
            'polygon',
        )

        assert np.allclose(polygon.center(), [1.6, 1.6])

    def test_center_degenerate_polygon(self) -> None:
        """Все совпадающие точки полигона дают их координаты как центр."""
        polygon = CVATPoints([[3, 7], [3, 7], [3, 7]], 'polygon')

        assert np.allclose(polygon.center(), [3, 7])

    def test_center_empty_polygon_warns_and_returns_nan(self) -> None:
        """Пустой полигон даёт предупреждение при усреднении и NaN-центр."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            center = CVATPoints([], 'polygon').center()
        assert any('Mean of empty slice' in str(item.message) for item in caught)
        assert np.isnan(center).all()


class TestCVATPointsApplyRot:
    """Тесты метода apply_rot."""

    @pytest.mark.parametrize('rotation', [0, 360])
    def test_apply_rot_multiple_of_360_raises(self, rotation: int) -> None:
        """При угле, кратном 360, apply_rot падает из-за ключа type."""
        points = CVATPoints(
            [[0, 0], [1, 0], [0, 1]],
            'polygon',
            rotation=rotation,
            rotate_immediately=False,
        )

        with pytest.raises(TypeError, match="unexpected keyword argument 'type'"):
            points.apply_rot()

    def test_apply_rot_polygon_nonzero(self) -> None:
        """Поворот полигона на 90 градусов против часовой стрелки."""
        points = CVATPoints(
            [[-1, -1], [1, -1], [1, 1], [-1, 1]],
            'polygon',
            rotation=90,
            rotate_immediately=False,
            imsize=(10, 10),
            attribs={'a': 1},
        )

        rotated = points.apply_rot()

        assert rotated.type == 'polygon'
        assert rotated.rotation == 0
        assert rotated.imsize == (10, 10)
        assert rotated.attribs == {'a': 1}
        assert np.allclose(rotated.points, [[1, -1], [1, 1], [-1, 1], [-1, -1]])

    def test_apply_rot_rectangle_nonzero(self) -> None:
        """Прямоугольник перед поворотом превращается в четырёхугольник."""
        points = CVATPoints(
            [-2, -1, 2, 1],
            'rectangle',
            rotation=90,
            rotate_immediately=False,
            imsize=(10, 20),
            attribs={'a': 1},
        )

        rotated = points.apply_rot()

        assert rotated.type == 'polygon'
        assert rotated.rotation == 0
        assert rotated.imsize == (10, 20)
        assert rotated.attribs == {'a': 1}
        assert np.allclose(rotated.points, [[1, -2], [1, 2], [-1, 2], [-1, -2]])

    def test_apply_rot_ellipse_nonzero(self) -> None:
        """Эллипс дискретизируется в 64 точки и поворачивается вокруг центра."""
        points = CVATPoints(
            [0, 0, 2, 1],
            'ellipse',
            rotation=90,
            rotate_immediately=False,
        )

        rotated = points.apply_rot()

        assert rotated.type == 'polygon'
        assert rotated.rotation == 0
        assert len(rotated) == 64
        assert np.allclose(rotated.points[0], [0, 2], atol=1e-12)


class TestCVATPointsYolo2Cvat:
    """Тесты метода yolo2cvat."""

    def test_rectangle_with_imsize(self) -> None:
        """Относительный прямоугольник переводится в абсолютные координаты."""
        points = CVATPoints(
            [0.5, 0.5, 0.2, 0.4],
            'rectangle',
            imsize=(100, 200),
            attribs={'a': 1},
        )

        result = points.yolo2cvat()

        assert result.type == 'rectangle'
        assert result.rotation == 0
        assert result.imsize == (100, 200)
        assert result.attribs == {'a': 1}
        assert np.allclose(result.flatten(), [80, 30, 120, 70])

    def test_polygon_with_explicit_size(self) -> None:
        """Полигон масштабируется по явно заданным height и width."""
        points = CVATPoints(
            [[0.1, 0.2], [0.5, 0.5], [0.9, 0.8]],
            'polygon',
            attribs={'a': 1},
        )

        result = points.yolo2cvat(height=100, width=200)

        assert result.type == 'polygon'
        assert result.rotation == 0
        assert result.imsize == (100, 200)
        assert result.attribs == {'a': 1}
        assert np.allclose(result.points, [[20, 20], [100, 50], [180, 80]])

    def test_missing_size_raises(self) -> None:
        """Без imsize и явных размеров возникает ValueError."""
        points = CVATPoints([0.5, 0.5, 0.2, 0.4], 'rectangle')

        with pytest.raises(
            ValueError,
            match=r'Должен быть задан imsize либо \(height, width\)!',
        ):
            points.yolo2cvat()

    @pytest.mark.parametrize('type_', ['polyline', 'points', 'ellipse', 'tag'])
    def test_unsupported_type_raises(self, type_: str) -> None:
        """Для типов, кроме rectangle и polygon, конвертация не определена."""
        points = CVATPoints([[0.1, 0.2], [0.3, 0.4]], type_)

        with pytest.raises(
            ValueError,
            match=f'Способ конвертации объекта типа "{type_}" неизвестен!',
        ):
            points.yolo2cvat(height=100, width=200)

    def test_rotation_converts_rectangle_to_polygon(self) -> None:
        """Ненулевой rotation у прямоугольника немедленно превращает его в полигон."""
        points = CVATPoints(
            [0.5, 0.5, 0.2, 0.2],
            'rectangle',
            rotation=90,
            rotate_immediately=False,
            imsize=(100, 100),
        )

        result = points.yolo2cvat()

        assert result.type == 'polygon'
        assert result.rotation == 0
        assert len(result) == 4


class TestCVATPointsCopyAndBasics:
    """Тесты copy, len, flatten и поэлементных преобразований."""

    def test_copy_plain(self) -> None:
        """Копия без поворота теряет атрибуты из-за позиционного аргумента."""
        points = CVATPoints(
            [[0, 0], [2, 0], [2, 2]],
            'polygon',
            imsize=(10, 10),
            attribs={'a': 1},
        )

        copied = points.copy()

        assert copied.type == 'polygon'
        assert copied.rotation == 0
        assert copied.imsize == (10, 10)
        assert copied.attribs == {}
        assert copied.points is points.points

    def test_copy_rotated(self) -> None:
        """Копия повёрнутого прямоугольника поворачивается и становится полигоном."""
        points = CVATPoints(
            [-2, -1, 2, 1],
            'rectangle',
            rotation=90,
            rotate_immediately=False,
            imsize=(10, 20),
            attribs={'a': 1},
        )

        copied = points.copy()

        assert copied.type == 'polygon'
        assert copied.rotation == 0
        assert copied.imsize == (10, 20)
        assert copied.attribs == {}
        assert np.allclose(copied.points, [[1, -2], [1, 2], [-1, 2], [-1, -2]])

    def test_len(self) -> None:
        """Длина равна числу строк матрицы точек."""
        assert len(CVATPoints([], 'polygon')) == 0
        assert len(CVATPoints([1, 2, 3, 4], 'rectangle')) == 2
        assert len(CVATPoints([1, 2, 3, 4], 'ellipse')) == 2
        assert len(CVATPoints([[0, 0], [1, 1], [2, 2]], 'points')) == 3

    def test_flatten(self) -> None:
        """Flatten возвращает одномерный массив координат."""
        points = CVATPoints([[1, 2], [3, 4]])

        assert np.array_equal(points.flatten(), [1, 2, 3, 4])
        assert CVATPoints([], 'polygon').flatten().shape == (0,)
        assert np.array_equal(
            CVATPoints([1, 2, 3, 4], 'rectangle').flatten(),
            [1, 2, 3, 4],
        )

    def test_shift_list(self, square_polygon: CVATPoints) -> None:
        """Roll циклически сдвигает строки точек."""
        shifted_default = square_polygon.shift_list()
        shifted_custom = square_polygon.shift_list(-1)

        assert np.array_equal(shifted_default, [[0, 4], [0, 0], [4, 0], [4, 4]])
        assert np.array_equal(shifted_custom, [[4, 0], [4, 4], [0, 4], [0, 0]])
        assert np.array_equal(
            square_polygon.points,
            [[0, 0], [4, 0], [4, 4], [0, 4]],
        )

    def test_shift(self) -> None:
        """Сдвиг сохраняет тип, rotation, imsize и attribs."""
        points = CVATPoints(
            [[0, 0], [4, 0], [4, 4], [0, 4]],
            'polygon',
            imsize=(10, 20),
            attribs={'a': 1},
        )

        shifted = points.shift((1, -2))

        assert shifted.type == 'polygon'
        assert shifted.rotation == 0
        assert shifted.imsize == (10, 20)
        assert shifted.attribs == {'a': 1}
        assert np.array_equal(
            shifted.points,
            [[1, -2], [5, -2], [5, 2], [1, 2]],
        )

        rectangle = CVATPoints([1, 2, 3, 4], 'rectangle').shift([10, 20])
        assert rectangle.type == 'rectangle'
        assert np.array_equal(rectangle.flatten(), [11, 22, 13, 24])

    def test_scale(self) -> None:
        """Масштаб меняет координаты и размеры изображения с перестановкой осей."""
        points = CVATPoints(
            [[1, 2], [3, 4]],
            'rectangle',
            imsize=(100, 200),
            attribs={'a': 1},
        )

        scaled = points.scale((2, 3))

        assert scaled.type == 'rectangle'
        assert scaled.rotation == 0
        assert scaled.imsize == (300, 400)
        assert scaled.attribs == {'a': 1}
        assert np.allclose(scaled.points, [[2, 6], [6, 12]])

        without_size = CVATPoints([[1, 2], [3, 4]], 'polyline').scale((0.5, 2))
        assert without_size.type == 'polyline'
        assert without_size.imsize is None
        assert np.allclose(without_size.points, [[0.5, 4], [1.5, 8]])

    def test_segments_vectors_and_lengths(self) -> None:
        """Векторы и длины сегментов замыкаются на первую точку."""
        points = CVATPoints([[0, 0], [3, 0], [3, 4], [0, 4]], 'polygon')

        assert np.array_equal(
            points.segments_vectors(),
            [[3, 0], [0, 4], [-3, 0], [0, -4]],
        )
        assert np.allclose(points.segments_len(), [3, 4, 3, 4])

    def test_reverse_and_switch_orientation(self) -> None:
        """Reverse переворачивает порядок, switch_orientation ещё и сдвигает его."""
        points = CVATPoints([[0, 0], [1, 0], [1, 1], [0, 1]], 'polygon')

        assert np.array_equal(
            points.reverse(),
            [[0, 1], [1, 1], [1, 0], [0, 0]],
        )
        assert np.array_equal(
            points.switch_orientation(),
            [[0, 0], [0, 1], [1, 1], [1, 0]],
        )

    def test_x_and_y(self) -> None:
        """Методы x и y возвращают столбцы координат."""
        points = CVATPoints([[1, 2], [3, 4]])

        assert np.array_equal(points.x(), [1, 3])
        assert np.array_equal(points.y(), [2, 4])
        assert CVATPoints([], 'polygon').x().shape == (0,)
        assert CVATPoints([], 'polygon').y().shape == (0,)

    def test_add(self) -> None:
        """Сложение покоординатное, метаданные берутся из левого операнда."""
        left = CVATPoints(
            [[0, 0], [2, 2]],
            'polygon',
            imsize=(10, 10),
            attribs={'a': 1},
        )
        right = CVATPoints([[1, 1], [3, 3]], 'polygon')

        result = left + right

        assert result.type == 'polygon'
        assert result.rotation == 0
        assert result.imsize == (10, 10)
        assert result.attribs == {'a': 1}
        assert np.array_equal(result.points, [[1, 1], [5, 5]])

        rectangle = CVATPoints([1, 2, 3, 4], 'rectangle') + CVATPoints(
            [10, 20, 30, 40],
            'rectangle',
        )
        assert rectangle.type == 'rectangle'
        assert np.array_equal(rectangle.flatten(), [11, 22, 33, 44])

    def test_mul_and_rmul(self) -> None:
        """Умножение на скаляр масштабирует точки и imsize с обеих сторон."""
        points = CVATPoints(
            [[1, 2], [3, 4]],
            'polygon',
            imsize=(10, 20),
            attribs={'a': 1},
        )

        multiplied = points * 2

        assert multiplied.type == 'polygon'
        assert multiplied.rotation == 0
        assert multiplied.imsize == (20, 40)
        assert multiplied.attribs == {'a': 1}
        assert np.allclose(multiplied.points, [[2, 4], [6, 8]])

        reverse = 2 * points
        assert reverse.type == 'polygon'
        assert reverse.imsize == (20, 40)
        assert reverse.attribs == {'a': 1}
        assert np.allclose(reverse.points, multiplied.points)

        without_size = CVATPoints([1, 2, 3, 4], 'rectangle', attribs={'a': 1})
        scaled = without_size * 0.5
        assert scaled.type == 'rectangle'
        assert scaled.imsize is None
        assert scaled.attribs == {'a': 1}
        assert np.allclose(scaled.points, [[0.5, 1], [1.5, 2]])


class TestCVATPointsBooleanOps:
    """Тесты пересечения, объединения и обрезки."""

    def test_and_overlap_and_metadata(self) -> None:
        """Пересечение прямоугольников сохраняет imsize и attribs левого операнда."""
        left = CVATPoints(
            [0, 0, 10, 10],
            'rectangle',
            imsize=(100, 100),
            attribs={'a': 1},
        )
        right = CVATPoints(
            [5, 5, 15, 15],
            'rectangle',
            imsize=(50, 50),
            attribs={'b': 2},
        )

        result = left & right

        assert result.type == 'rectangle'
        assert result.rotation == 0
        assert result.imsize == (100, 100)
        assert result.attribs == {'a': 1}
        assert np.array_equal(result.flatten(), [5, 5, 10, 10])

    def test_and_normalizes_inverted_coordinates(self) -> None:
        """Порядок координат прямоугольников перед пересечением нормализуется."""
        left = CVATPoints([10, 10, 0, 0], 'rectangle')
        right = CVATPoints([15, 15, 5, 5], 'rectangle')

        result = left & right

        assert result is not None
        assert np.array_equal(result.flatten(), [5, 5, 10, 10])

    def test_and_touching_boundary_is_not_none(self) -> None:
        """Касание на границе даёт вырожденный прямоугольник, а не None."""
        left = CVATPoints([0, 0, 2, 2], 'rectangle')
        right = CVATPoints([2, 2, 4, 4], 'rectangle')

        result = left & right

        assert result is not None
        assert np.array_equal(result.flatten(), [2, 2, 2, 2])

    def test_and_disjoint_returns_none(self) -> None:
        """Непересечение по x или по y возвращает None."""
        left = CVATPoints([0, 0, 2, 2], 'rectangle')

        assert left & CVATPoints([3, 3, 5, 5], 'rectangle') is None
        assert left & CVATPoints([1, 3, 4, 5], 'rectangle') is None

    def test_and_requires_rectangles(self) -> None:
        """Пересечение поддерживается только для пары прямоугольников."""
        polygon = CVATPoints([[0, 0], [2, 0], [0, 2]], 'polygon')
        rectangle = CVATPoints([0, 0, 2, 2], 'rectangle')

        with pytest.raises(AssertionError):
            _ = polygon & rectangle
        with pytest.raises(AssertionError):
            _ = rectangle & polygon

    def test_or_union_and_metadata(self) -> None:
        """Объединение прямоугольников сохраняет imsize и attribs левого операнда."""
        left = CVATPoints(
            [0, 0, 10, 10],
            'rectangle',
            imsize=(100, 100),
            attribs={'a': 1},
        )
        right = CVATPoints(
            [5, 5, 15, 15],
            'rectangle',
            imsize=(50, 50),
            attribs={'b': 2},
        )

        result = left | right

        assert result.type == 'rectangle'
        assert result.rotation == 0
        assert result.imsize == (100, 100)
        assert result.attribs == {'a': 1}
        assert np.array_equal(result.flatten(), [0, 0, 15, 15])

    def test_or_inverted_coordinates_normalized(self) -> None:
        """Объединение нормализует перевёрнутые координаты через asrectangle."""
        left = CVATPoints([10, 10, 0, 0], 'rectangle')
        right = CVATPoints([8, 8, 2, 2], 'rectangle')

        result = left | right

        assert np.array_equal(result.flatten(), [0, 0, 10, 10])

    def test_or_requires_rectangles(self) -> None:
        """Объединение поддерживается только для пары прямоугольников."""
        polygon = CVATPoints([[0, 0], [2, 0], [0, 2]], 'polygon')
        rectangle = CVATPoints([0, 0, 2, 2], 'rectangle')

        with pytest.raises(AssertionError):
            _ = polygon | rectangle
        with pytest.raises(AssertionError):
            _ = rectangle | polygon

    def test_crop_overlap_and_metadata(self) -> None:
        """Пересечение с кропом переводится в локальные координаты."""
        points = CVATPoints(
            [1, 1, 9, 9],
            'rectangle',
            imsize=(100, 100),
            attribs={'a': 1},
        )

        result = points.crop([2, 3, 8, 7])

        assert result is not None
        assert result.type == 'rectangle'
        assert result.rotation == 0
        assert result.imsize == (7, 8)
        assert result.attribs == {'a': 1}
        assert np.array_equal(result.flatten(), [0, 0, 6, 4])

    def test_crop_inside_and_touching_boundary(self) -> None:
        """Объект внутри кропа сдвигается, касание даёт нулевой прямоугольник."""
        points = CVATPoints([3, 3, 5, 5], 'rectangle')

        inside = points.crop([2, 2, 10, 10])
        assert inside is not None
        assert np.array_equal(inside.flatten(), [1, 1, 3, 3])

        touching = points.crop([5, 5, 10, 10])
        assert touching is not None
        assert np.array_equal(touching.flatten(), [0, 0, 0, 0])

    def test_crop_no_intersection_returns_none(self) -> None:
        """При отсутствии пересечения crop возвращает None."""
        points = CVATPoints([0, 0, 2, 2], 'rectangle')

        assert points.crop([20, 20, 30, 30]) is None

    def test_crop_polygon_raises_assertion(self) -> None:
        """Crop с полигоном падает на assertion внутри пересечения прямоугольников."""
        polygon = CVATPoints([[0, 0], [4, 0], [4, 4], [0, 4]], 'polygon')

        with pytest.raises(AssertionError):
            polygon.crop([0, 0, 2, 2])


class TestCVATPointsSizeAndRescale:
    """Тесты size, rescale и _distance_sqr."""

    def test_size_rectangle_and_unsupported(self) -> None:
        """Площадь прямоугольника может быть отрицательной, тег не поддерживается."""
        assert CVATPoints([0, 0, 2, 3], 'rectangle').size() == pytest.approx(6)
        assert CVATPoints([2, 0, 0, 3], 'rectangle').size() == pytest.approx(-6)

        with pytest.raises(ValueError, match='Неподдерживаемый тип: tag!'):
            CVATPoints([], 'tag').size()
        with pytest.raises(ValueError, match='Неподдерживаемый тип: foo!'):
            CVATPoints([], 'foo').size()

    def test_size_other_supported_types(self, square_polygon: CVATPoints) -> None:
        """Points, polyline, ellipse и polygon имеют свои формулы размера."""
        points = CVATPoints([[0, 0], [1, 1], [2, 2]], 'points')
        assert points.size() == 3
        assert CVATPoints([], 'points').size() == 0

        polyline = CVATPoints([[0, 0], [3, 4], [3, 8]], 'polyline')
        assert polyline.size() == pytest.approx(9)
        assert CVATPoints([[1, 1]], 'polyline').size() == 0

        ellipse = CVATPoints([10, 20, 2, 3], 'ellipse')
        assert ellipse.size() == pytest.approx(6 * np.pi)
        negative_ellipse = CVATPoints([10, 20, -2, 3], 'ellipse')
        assert negative_ellipse.size() == pytest.approx(-6 * np.pi)

        assert square_polygon.size() == pytest.approx(-16)

    def test_size_polygon_too_short_returns_zero(self) -> None:
        """Площадь вырожденного полигона из менее чем трёх точек равна нулю."""
        assert CVATPoints([[0, 0], [1, 1]], 'polygon').size() == 0
        assert CVATPoints([[0, 0]], 'polygon').size() == 0
        assert CVATPoints([], 'polygon').size() == 0

    def test_rescale_with_imsize_resets_type_rotation_and_imsize(self) -> None:
        """Rescale с truthy imsize обнуляет imsize и возвращает polygon с rotation=0."""
        points = CVATPoints(
            [1, 2, 3, 4],
            'rectangle',
            rotation=30,
            rotate_immediately=False,
            imsize=(10, 20),
            attribs={'a': 1},
        )

        result = points.rescale(k_height=2, k_width=3)

        assert result.type == 'polygon'
        assert result.rotation == 0
        assert result.imsize is None
        assert result.attribs == {'a': 1}
        assert np.allclose(result.points, [[3, 4], [9, 8]])

    def test_rescale_without_imsize_raises(self) -> None:
        """При imsize=None ветка вычисления нового размера падает с TypeError."""
        points = CVATPoints([[1, 2], [3, 4]], 'polygon')

        with pytest.raises(TypeError, match=r'NoneType.*not subscriptable'):
            points.rescale(k_height=0.5, k_width=2)

    def test_distance_sqr_static(self) -> None:
        """Квадрат расстояния считается по теореме Пифагора."""
        assert CVATPoints._distance_sqr((1, 2), (4, 6)) == 25  # noqa: SLF001
        assert CVATPoints._distance_sqr([0, 0], [0, 0]) == 0  # noqa: SLF001


class TestCVATPointsMorph:
    """Тесты интерполяции _morph и morph."""

    def test_morph_scalar_equal_lengths(self) -> None:
        """Скалярный вес возвращает один контур с линейной интерполяцией."""
        points1 = CVATPoints(
            [[0, 0], [2, 0], [2, 2], [0, 2]],
            'polygon',
            attribs={'a': 1},
        )
        points2 = CVATPoints([[2, 2], [4, 2], [4, 4], [2, 4]], 'polygon')

        result = points1._morph(points2, 0.25)  # noqa: SLF001

        assert isinstance(result, CVATPoints)
        assert result.type == 'polygon'
        assert result.attribs == {'a': 1}
        assert np.allclose(
            result.points,
            [[0.5, 0.5], [2.5, 0.5], [2.5, 2.5], [0.5, 2.5]],
        )
        assert np.allclose(
            points1._morph(points2, 0).points,  # noqa: SLF001
            points1.points,
        )
        assert np.allclose(
            points1._morph(points2, 1).points,  # noqa: SLF001
            points2.points,
        )

    def test_morph_vector_returns_list(self) -> None:
        """Векторный вес возвращает список промежуточных контуров."""
        points1 = CVATPoints([[0, 0], [2, 0], [2, 2], [0, 2]], 'polygon')
        points2 = CVATPoints([[2, 2], [4, 2], [4, 4], [2, 4]], 'polygon')

        results = points1._morph(points2, [0.0, 0.5, 1.0])  # noqa: SLF001

        assert isinstance(results, list)
        assert len(results) == 3
        assert all(isinstance(item, CVATPoints) for item in results)
        assert np.allclose(results[0].points, points1.points)
        assert np.allclose(
            results[1].points,
            [[1, 1], [3, 1], [3, 3], [1, 3]],
        )
        assert np.allclose(results[2].points, points2.points)
        assert points1._morph(points2, []) == []  # noqa: SLF001

    def test_morph_unequal_lengths_self_longer(self) -> None:
        """Более длинный первый контур схлопывает кратчайший сегмент второго."""
        points1 = CVATPoints([[0, 0], [4, 0], [4, 4], [0, 4]], 'polygon')
        points2 = CVATPoints([[10, 10], [20, 10], [20, 20]], 'polygon')

        result = points1._morph(points2, 0.5)  # noqa: SLF001

        assert np.allclose(
            result.points,
            [[5, 5], [7, 5], [12, 7], [10, 12]],
        )

    def test_morph_unequal_lengths_swaps_contours(self) -> None:
        """При более длинном втором контуре операнды меняются местами."""
        points1 = CVATPoints([[10, 10], [20, 10], [20, 20]], 'polygon')
        points2 = CVATPoints([[0, 0], [4, 0], [4, 4], [0, 4]], 'polygon')

        result = points1._morph(points2, 0.25)  # noqa: SLF001

        assert isinstance(result, CVATPoints)
        assert np.allclose(
            result.points,
            [[7.5, 7.5], [8.5, 7.5], [16, 8.5], [15, 16]],
        )

    def test_morph_delegates_to_private_morph(self) -> None:
        """Публичный morph возвращает результат _morph."""
        points1 = CVATPoints([[0, 0], [2, 0], [2, 2], [0, 2]], 'polygon')
        points2 = CVATPoints([[4, 0], [6, 0], [6, 2], [4, 2]], 'polygon')

        result = points1.morph(points2, 0.5)

        assert isinstance(result, CVATPoints)
        assert np.allclose(
            result.points,
            [[2, 0], [4, 0], [4, 2], [2, 2]],
        )


class TestCVATPointsRectConversions:
    """Тесты asrectangle, asbbox, yolobbox, aspolygon и astype."""

    def test_asrectangle_rectangle_and_normalization(self) -> None:
        """Прямоугольник нормализует перевёрнутые координаты."""
        points = CVATPoints(
            [3, 4, 1, 2],
            'rectangle',
            imsize=(10, 20),
            attribs={'a': 1},
        )

        result = points.asrectangle()

        assert result.type == 'rectangle'
        assert result.rotation == 0
        assert result.imsize == (10, 20)
        assert result.attribs == {'a': 1}
        assert np.array_equal(result.flatten(), [1, 2, 3, 4])

    def test_asrectangle_ellipse_polygon_polyline(self) -> None:
        """Для эллипса и ломаных вычисляются обрамляющие прямоугольники."""
        ellipse = CVATPoints([10, 20, 5, 8], 'ellipse')
        ellipse_rect = ellipse.asrectangle()
        assert np.array_equal(ellipse_rect.flatten(), [5, 8, 15, 32])

        for type_ in ['polygon', 'polyline']:
            points = CVATPoints([[1, 5], [4, 2], [2, 6]], type_)
            rect = points.asrectangle()
            assert rect.type == 'rectangle'
            assert np.array_equal(rect.flatten(), [1, 2, 4, 6])

    def test_asrectangle_tag(self) -> None:
        """Тег превращается в прямоугольник размером с изображение."""
        tag = CVATPoints(
            [],
            'tag',
            imsize=(100, 200),
            attribs={'a': 1},
        )

        result = tag.asrectangle()

        assert result.type == 'rectangle'
        assert result.imsize == (100, 200)
        assert result.attribs == {'a': 1}
        assert np.array_equal(result.flatten(), [0, 0, 200, 100])

    def test_asrectangle_tag_without_imsize_raises(self) -> None:
        """Без imsize тег нельзя превратить в прямоугольник."""
        with pytest.raises(
            ValueError,
            match='Для конвертации тега в прямоугольник',
        ):
            CVATPoints([], 'tag').asrectangle()

    @pytest.mark.parametrize('type_', ['points', 'unknown'])
    def test_asrectangle_unsupported_type_raises(self, type_: str) -> None:
        """Неподдерживаемые типы дают ValueError."""
        points = CVATPoints([[0, 0], [1, 1]], type_)

        with pytest.raises(
            ValueError,
            match=f'Неизвестный тип сегмента: {type_}',
        ):
            points.asrectangle()

    def test_asrectangle_rotation_applied_and_disabled(self) -> None:
        """apply_rot управляет применением поворота перед построением рамки."""
        points = CVATPoints(
            [-2, -1, 2, 1],
            'rectangle',
            rotation=90,
            rotate_immediately=False,
            imsize=(10, 20),
            attribs={'a': 1},
        )

        rotated = points.asrectangle()
        assert rotated.type == 'rectangle'
        assert rotated.rotation == 0
        assert rotated.imsize == (10, 20)
        assert rotated.attribs == {'a': 1}
        assert np.allclose(rotated.flatten(), [-1, -2, 1, 2])

        unrotated = points.asrectangle(apply_rot=False)
        assert unrotated.type == 'rectangle'
        assert unrotated.rotation == 0
        assert np.array_equal(unrotated.flatten(), [-2, -1, 2, 1])

    def test_asrectangle_rotation_360_raises(self) -> None:
        """Поворот на 360 градусов приводит к ошибке в конструкторе рамки."""
        points = CVATPoints(
            [1, 2, 3, 4],
            'rectangle',
            rotation=360,
            rotate_immediately=False,
        )

        with pytest.raises(TypeError, match="unexpected keyword argument 'type'"):
            points.asrectangle()

    def test_asbbox(self) -> None:
        """Метод asbbox возвращает xmin, ymin, ширину и высоту."""
        polygon = CVATPoints([[1, 5], [4, 2], [2, 6]], 'polygon')
        assert polygon.asbbox() == (1, 2, 3, 4)

        ellipse = CVATPoints([10, 20, 5, 8], 'ellipse')
        assert ellipse.asbbox() == (5, 8, 10, 24)

        rotated = CVATPoints(
            [-2, -1, 2, 1],
            'rectangle',
            rotation=90,
            rotate_immediately=False,
        )
        assert np.allclose(rotated.asbbox(), (-1, -2, 2, 4))

    def test_yolobbox_with_imsize(self) -> None:
        """YOLO-рамка считается из обрамляющего прямоугольника и imsize."""
        points = CVATPoints([20, 30, 80, 90], 'rectangle', imsize=(100, 200))

        result = points.yolobbox()

        assert np.allclose(result, (0.25, 0.6, 0.3, 0.6))

    def test_yolobbox_with_explicit_size(self) -> None:
        """Размеры можно передать явно вместо imsize."""
        points = CVATPoints(
            [[0, 0], [100, 50], [50, 100]],
            'polygon',
        )

        result = points.yolobbox(height=100, width=200)

        assert np.allclose(result, (0.25, 0.5, 0.5, 1.0))

    def test_yolobbox_missing_size_raises(self) -> None:
        """Без размеров изображения yolobbox падает с ValueError."""
        with pytest.raises(
            ValueError,
            match=r'Должен быть задан imsize либо \(height, width\)!',
        ):
            CVATPoints([0, 0, 2, 2], 'rectangle').yolobbox()

    def test_aspolygon_ellipse(self) -> None:
        """Эллипс аппроксимируется 64 точками по углам от 0 до 2pi."""
        points = CVATPoints(
            [10, 20, 5, 8],
            'ellipse',
            imsize=(100, 200),
            attribs={'a': 1},
        )

        result = points.aspolygon()

        assert result.type == 'polygon'
        assert result.rotation == 0
        assert result.imsize == (100, 200)
        assert result.attribs == {'a': 1}
        assert len(result) == 64
        assert np.allclose(result.points[0], [15, 20])
        assert np.allclose(result.points[16], [10, 32], atol=1e-12)
        assert np.allclose(result.points[32], [5, 20], atol=1e-12)

    def test_aspolygon_ellipse_apply_rot_false(self) -> None:
        """При apply_rot=False поворот эллипса не применяется и обнуляется."""
        points = CVATPoints(
            [0, 0, 2, 1],
            'ellipse',
            rotation=90,
            rotate_immediately=False,
        )

        result = points.aspolygon(apply_rot=False)

        assert result.type == 'polygon'
        assert result.rotation == 0
        assert len(result) == 64
        assert np.allclose(result.points[0], [2, 0])

    def test_aspolygon_rectangle(self) -> None:
        """Прямоугольник превращается в полигон из четырёх углов."""
        points = CVATPoints(
            [1, 2, 3, 4],
            'rectangle',
            imsize=(10, 20),
            attribs={'a': 1},
        )

        result = points.aspolygon()

        assert result.type == 'polygon'
        assert result.rotation == 0
        assert result.imsize == (10, 20)
        assert result.attribs == {'a': 1}
        assert np.array_equal(
            result.points,
            [[1, 2], [3, 2], [3, 4], [1, 4]],
        )

    def test_aspolygon_polygon_rotation(self) -> None:
        """Полигон без immediate-поворота сохраняет точки, apply_rot управляет углом."""
        points = CVATPoints(
            [[0, 0], [2, 0], [2, 2], [0, 2]],
            'polygon',
            rotation=90,
            rotate_immediately=False,
        )

        disabled = points.aspolygon(apply_rot=False)
        assert disabled.type == 'polygon'
        assert disabled.rotation == 0
        assert np.array_equal(disabled.points, points.points)

        applied = points.aspolygon()
        assert applied.type == 'polygon'
        assert applied.rotation == 0
        assert np.allclose(
            applied.points,
            [[2, 0], [2, 2], [0, 2], [0, 0]],
            atol=1e-12,
        )

    def test_aspolygon_tag(self) -> None:
        """Тег превращается в полигон размером с изображение."""
        tag = CVATPoints(
            [],
            'tag',
            imsize=(100, 200),
            attribs={'a': 1},
        )

        result = tag.aspolygon()

        assert result.type == 'polygon'
        assert result.imsize == (100, 200)
        assert result.attribs == {'a': 1}
        assert np.array_equal(
            result.points,
            [[0, 0], [200, 0], [200, 100], [0, 100]],
        )

    def test_aspolygon_tag_without_imsize_raises(self) -> None:
        """Без imsize тег нельзя превратить в полигон."""
        with pytest.raises(
            ValueError,
            match='Для конвертации тега в многоугольник',
        ):
            CVATPoints([], 'tag').aspolygon()

    @pytest.mark.parametrize('type_', ['polyline', 'points'])
    def test_aspolygon_unsupported_type_raises(self, type_: str) -> None:
        """Ломаная и облако точек в полигон не конвертируются."""
        points = CVATPoints([[0, 0], [1, 1]], type_)

        with pytest.raises(
            ValueError,
            match=f'Неизвестный тип сегмента: {type_}',
        ):
            points.aspolygon()

    def test_astype_default_rectangle(self) -> None:
        """Astype по умолчанию превращает полигон в обрамляющий прямоугольник."""
        points = CVATPoints(
            [[0, 0], [2, 0], [2, 2]],
            'polygon',
            imsize=(10, 10),
            attribs={'a': 1},
        )

        result = points.astype()

        assert result.type == 'rectangle'
        assert result.rotation == 0
        assert result.imsize == (10, 10)
        assert result.attribs == {'a': 1}
        assert np.array_equal(result.flatten(), [0, 0, 2, 2])

    def test_astype_rectangle_apply_rot_false(self) -> None:
        """apply_rot=False обнуляет rotation, но asrectangle всё равно поворачивает."""
        points = CVATPoints(
            [1, 2, 5, 4],
            'rectangle',
            rotation=90,
            rotate_immediately=False,
            imsize=(10, 20),
            attribs={'a': 1},
        )

        result = points.astype('rectangle', apply_rot=False)

        assert result.type == 'rectangle'
        assert result.rotation == 0
        assert result.imsize == (10, 20)
        assert result.attribs == {'a': 1}
        assert np.allclose(result.flatten(), [2, 1, 4, 5])

    def test_astype_polygon(self) -> None:
        """astype('polygon') конвертирует прямоугольник в многоугольник."""
        points = CVATPoints(
            [1, 2, 5, 6],
            'rectangle',
            imsize=(10, 20),
            attribs={'a': 1},
        )

        result = points.astype('polygon')

        assert result.type == 'polygon'
        assert result.imsize == (10, 20)
        assert result.attribs == {'a': 1}
        assert result.points.tolist() == [[1, 2], [5, 2], [5, 6], [1, 6]]

    def test_astype_unknown_type_raises(self) -> None:
        """Неожиданный целевой тип даёт ValueError."""
        points = CVATPoints([1, 2, 3, 4], 'rectangle')

        with pytest.raises(ValueError, match='Неожиданный тип: ellipse'):
            points.astype('ellipse')


class TestCVATPointsOutputs:
    """Тесты to_Mask_kwargs, to_BBox_kwargs, to_dfrow и xmlparams."""

    def test_to_mask_kwargs(self) -> None:
        """Маска строится через draw, rect через asrectangle, attribs копируются."""
        points = CVATPoints(
            [[0, 0], [4, 0], [4, 4], [0, 4]],
            'polygon',
            imsize=(10, 10),
            attribs={'a': 1},
        )

        result = points.to_Mask_kwargs()

        assert set(result) == {'array', 'rect', 'attribs'}
        assert result['array'].shape == (10, 10)
        assert result['array'].dtype == bool
        assert result['array'].sum() == 25
        assert np.array_equal(result['rect'], [0, 0, 4, 4])
        assert result['attribs'] == {'a': 1}
        assert result['attribs'] is not points.attribs

    def test_to_mask_kwargs_polyline_and_points(self) -> None:
        """Для polyline маска пустая, а для points asrectangle падает."""
        polyline = CVATPoints([[0, 0], [4, 4]], 'polyline', imsize=(10, 10))
        result = polyline.to_Mask_kwargs()
        assert not result['array'].any()
        assert np.array_equal(result['rect'], [0, 0, 4, 4])

        points = CVATPoints([[0, 0], [4, 4]], 'points', imsize=(10, 10))
        with pytest.raises(ValueError, match='Неизвестный тип сегмента: points'):
            points.to_Mask_kwargs()

    def test_to_bbox_kwargs(self) -> None:
        """Словарь BBox содержит xyxy, imsize и исходный словарь attribs."""
        points = CVATPoints(
            [[1, 5], [4, 2], [2, 6]],
            'polygon',
            imsize=(10, 20),
            attribs={'a': 1},
        )

        result = points.to_BBox_kwargs()

        assert set(result) == {'xyxy', 'imsize', 'attribs'}
        assert np.array_equal(result['xyxy'], [1, 2, 4, 6])
        assert result['imsize'] == (10, 20)
        assert result['attribs'] == {'a': 1}
        assert result['attribs'] is points.attribs

    def test_to_dfrow_new_row(self) -> None:
        """Без dfrow создаётся новая строка, неизвестные ключи попадают в attribs."""
        points = CVATPoints(
            [[0, 0], [1, 0], [1, 1]],
            'polygon',
            attribs={'custom': 'val', 'label': 'from_attribs'},
        )

        result = points.to_dfrow(
            label='from_kwargs',
            frame=5,
            extra=42,
        )

        assert isinstance(result, pd.DataFrame)
        assert result.shape == (1, 16)
        row = result.iloc[0]
        assert row['label'] == 'from_attribs'
        assert row['frame'] == 5
        assert row['type'] == 'polygon'
        assert np.array_equal(row['points'], [0, 0, 1, 0, 1, 1])
        assert row['rotation'] == 0
        assert row['attribs'] == {'extra': 42, 'custom': 'val'}

    def test_to_dfrow_existing_row(self) -> None:
        """При наличии dfrow возвращается изменённая копия без мутации оригинала."""
        points = CVATPoints(
            [[0, 0], [1, 0], [1, 1]],
            'polygon',
            rotation=15,
            rotate_immediately=False,
            attribs={'custom': 'new'},
        )
        base = pd.DataFrame(
            [
                {
                    'label': 'old',
                    'frame': 1,
                    'type': 'rectangle',
                    'points': np.array([9, 9]),
                    'rotation': 3.0,
                    'attribs': {'old': 'keep'},
                },
            ],
        )
        old_row = base.iloc[0]

        updated = points.to_dfrow(dfrow=old_row, frame=10, label='new')

        assert updated['label'] == 'new'
        assert updated['frame'] == 10
        assert updated['type'] == 'polygon'
        assert np.array_equal(updated['points'], [0, 0, 1, 0, 1, 1])
        assert updated['rotation'] == 15
        assert updated['attribs'] == {'custom': 'new'}

        assert old_row['label'] == 'old'
        assert old_row['frame'] == 1
        assert old_row['type'] == 'rectangle'
        assert old_row['rotation'] == 3.0
        assert old_row['attribs'] == {'old': 'keep'}

    def test_xmlparams_ellipse(self) -> None:
        """Параметры эллипса содержат rotation и cx, cy, rx, ry строками."""
        points = CVATPoints(
            [1, 2, 3, 4],
            'ellipse',
            rotation=12.5,
            rotate_immediately=False,
        )

        args, kwargs = points.xmlparams()

        assert args == ['ellipse']
        assert kwargs == {
            'rotation': '12.5',
            'cx': '1',
            'cy': '2',
            'rx': '3',
            'ry': '4',
        }

    def test_xmlparams_rectangle(self) -> None:
        """Прямоугольник нормализует координаты, но сохраняет rotation строкой."""
        points = CVATPoints(
            [3, 4, 1, 2],
            'rectangle',
            rotation=45,
            rotate_immediately=False,
        )

        args, kwargs = points.xmlparams()

        assert args == ['box']
        assert kwargs == {
            'rotation': '45',
            'xtl': '1',
            'ytl': '2',
            'xbr': '3',
            'ybr': '4',
        }

    @pytest.mark.parametrize('type_', ['polygon', 'polyline', 'points'])
    def test_xmlparams_open_and_point_shapes(self, type_: str) -> None:
        """У polygon/polyline/points rotation теряется, точки форматируются %f."""
        points = CVATPoints(
            [[0, 0], [1, 2.3456789], [10, 20]],
            type_,
            rotation=30,
            rotate_immediately=False,
        )

        args, kwargs = points.xmlparams()

        assert args == [type_]
        assert kwargs == {
            'points': ('0.000000,0.000000;1.000000,2.345679;10.000000,20.000000'),
        }

    @pytest.mark.parametrize('type_', ['polygon', 'polyline', 'points'])
    def test_xmlparams_empty_points_raises(self, type_: str) -> None:
        """Пустой контур нельзя экспортировать: пустой атрибут points запрещён."""
        with pytest.raises(ValueError, match='пустой контур'):
            CVATPoints([], type_).xmlparams()

    @pytest.mark.parametrize(
        ('type_', 'points', 'expected'),
        [
            (
                'polygon',
                [[5, 6]],
                '5.000000,6.000000;5.000000,6.000000;5.000000,6.000000',
            ),
            (
                'polygon',
                [[1, 2], [3, 4]],
                '1.000000,2.000000;3.000000,4.000000;3.000000,4.000000',
            ),
            (
                'polyline',
                [[5, 6]],
                '5.000000,6.000000;5.000000,6.000000',
            ),
            (
                'points',
                [[5, 6]],
                '5.000000,6.000000',
            ),
        ],
    )
    def test_xmlparams_degenerate_open_shapes_padded_for_cvat(
        self,
        type_: str,
        points: list[list[int]],
        expected: str,
    ) -> None:
        """Вырожденные полигон и ломаная дополняются до допустимой длины CVAT."""
        args, kwargs = CVATPoints(points, type_).xmlparams()

        assert args == [type_]
        assert kwargs == {'points': expected}

    def test_xmlparams_tag(self) -> None:
        """Тег передаёт только тип и rotation."""
        points = CVATPoints([], 'tag', rotation=12.5, rotate_immediately=False)

        args, kwargs = points.xmlparams()

        assert args == ['tag']
        assert kwargs == {'rotation': '12.5'}

    def test_xmlparams_unknown_type_raises(self) -> None:
        """Неизвестный тип сегмента даёт ValueError."""
        with pytest.raises(ValueError, match='Неизвестный тип сегмента: foo'):
            CVATPoints([], 'foo').xmlparams()


class TestCVATPointsFlipAxisValidation:
    """Тесты граничных строк начала flip (валидация axis)."""

    def test_flip_single_axis(self) -> None:
        """Одиночная ось превращается в множество и отражает координаты."""
        points = CVATPoints([[0, 0], [1, 1]], 'polyline')

        result = points.flip(axis=0, height=10, width=20)

        assert result.type == 'polyline'
        assert result.imsize == (10, 20)
        assert np.array_equal(result.points, [[0, 10], [1, 9]])

    def test_flip_axis_collection(self) -> None:
        """Коллекция осей принимается без дополнительной проверки типа."""
        points = CVATPoints([[0, 0], [1, 1]], 'polyline')

        result = points.flip(axis={0, 1}, height=10, width=20)

        assert result.type == 'polyline'
        assert np.array_equal(result.points, [[20, 10], [19, 9]])

    @pytest.mark.parametrize('axis', [2, {2}])
    def test_flip_invalid_axis_raises(self, axis: int | set[int]) -> None:
        """Ось вне {0, 1} падает на assertion."""
        points = CVATPoints([[0, 0], [1, 1]], 'polyline')

        with pytest.raises(AssertionError):
            points.flip(axis=axis, height=10, width=20)


# points_multipoly:
class TestFlipRot90:
    """Тесты отражений и поворотов."""

    def test_fliplr_and_flipud_polygon(self) -> None:
        """Fliplr и flipud отражают многоугольник и меняют знак поворота."""
        points = [[1, 2], [6, 8], [3, 4]]
        poly = CVATPoints(
            points,
            'polygon',
            rotation=30,
            imsize=(12, 20),
            rotate_immediately=False,
            attribs={'a': 1},
        )

        flipped_lr = poly.fliplr()
        assert flipped_lr.points.tolist() == [[19, 2], [14, 8], [17, 4]]
        assert flipped_lr.rotation == -30
        assert flipped_lr.imsize == (12, 20)
        assert flipped_lr.attribs == {'a': 1}

        flipped_ud = poly.flipud()
        assert flipped_ud.points.tolist() == [[1, 10], [6, 4], [3, 8]]
        assert flipped_ud.rotation == -30
        assert flipped_ud.imsize == (12, 20)
        assert flipped_ud.attribs == {'a': 1}

        assert poly.points.tolist() == points

    def test_flip_all_types_and_axes(self) -> None:
        """Flip корректно отражает эллипс, прямоугольник, полилинию и полигон."""
        ellipse = CVATPoints(
            [5, 4, 2, 1],
            'ellipse',
            rotation=30,
            imsize=(12, 20),
            rotate_immediately=False,
        )
        assert ellipse.flip(0).points.tolist() == [[5, 8], [2, 11]]
        assert ellipse.flip(1).points.tolist() == [[15, 4], [18, 1]]
        both = ellipse.flip()
        assert both.points.tolist() == [[15, 8], [18, 11]]
        assert both.rotation == 30
        assert ellipse.flip(0).rotation == -30

        rect = CVATPoints(
            [1, 2, 6, 8],
            'rectangle',
            imsize=(12, 20),
            rotate_immediately=False,
        )
        assert rect.flip(0).points.tolist() == [[1, 4], [6, 10]]
        assert rect.flip(1).points.tolist() == [[14, 2], [19, 8]]
        assert rect.flip({0, 1}).points.tolist() == [[14, 4], [19, 10]]

        line = CVATPoints(
            [[1, 2], [6, 8]],
            'polyline',
            imsize=(12, 20),
            rotate_immediately=False,
        )
        assert line.flip(0).points.tolist() == [[1, 10], [6, 4]]
        assert line.flip(1).points.tolist() == [[19, 2], [14, 8]]

    def test_flip_axis_encodings_and_partial_size(self) -> None:
        """Flip принимает скаляр/множество осей; вторая размерность может быть None."""
        poly = CVATPoints(
            [[1, 2], [3, 4]],
            'polygon',
            imsize=(12, 20),
            rotate_immediately=False,
        )
        assert poly.flip(0).points.tolist() == [[1, 10], [3, 8]]
        assert poly.flip({0}).points.tolist() == [[1, 10], [3, 8]]
        assert poly.flip(1).points.tolist() == [[19, 2], [17, 4]]
        assert poly.flip({1}).points.tolist() == [[19, 2], [17, 4]]

        only_height = poly.flip(0, height=12)
        assert only_height.points.tolist() == [[1, 10], [3, 8]]
        assert only_height.imsize == (12, None)

        only_width = poly.flip(1, width=20)
        assert only_width.points.tolist() == [[19, 2], [17, 4]]
        assert only_width.imsize == (None, 20)

    def test_flip_tag_unknown_and_errors(self) -> None:
        """Flip тега возвращает None, а некорректные входы дают ошибки."""
        tag = CVATPoints([0, 0], 'tag', imsize=(12, 20))
        assert tag.flip(0) is None
        assert tag.flip() is None

        points = CVATPoints([[1, 2], [3, 4]], 'points', imsize=(12, 20))
        with pytest.raises(ValueError, match='Неизвестный тип сегмента: points'):
            points.flip(0)

        weird = CVATPoints([[1, 2], [3, 4]], 'weird', imsize=(12, 20))
        with pytest.raises(ValueError, match='Неизвестный тип сегмента: weird'):
            weird.flip()

        with pytest.raises(AssertionError):
            points.flip(2)
        with pytest.raises(TypeError, match='not supported between instances'):
            points.flip([0, 1])
        with pytest.raises(TypeError, match='not supported between instances'):
            points.flip((0, 1))

        no_size = CVATPoints([[1, 2], [3, 4]], 'polygon')
        with pytest.raises(ValueError, match='Должен быть задан imsize'):
            no_size.flip(0)

    def test_rot90_polygon_all_k_and_rotation(self) -> None:
        """rot90 поворачивает полигон для k=0..3, нормализует k и сохраняет rotation."""
        poly = CVATPoints(
            [[1, 2], [6, 8], [3, 4]],
            'polygon',
            rotation=30,
            imsize=(12, 20),
            rotate_immediately=False,
        )

        r0 = poly.rot90(0)
        assert r0.points.tolist() == [[1, 2], [6, 8], [3, 4]]
        assert r0.imsize == (12, 20)
        assert r0.rotation == 30

        r1 = poly.rot90(1)
        assert r1.points.tolist() == [[2, 19], [8, 14], [4, 17]]
        assert r1.imsize == (20, 12)
        assert r1.rotation == 30

        r2 = poly.rot90(2)
        assert r2.points.tolist() == [[19, 10], [14, 4], [17, 8]]
        assert r2.imsize == (12, 20)
        assert r2.rotation == 30

        r3 = poly.rot90(3)
        assert r3.points.tolist() == [[10, 1], [4, 6], [8, 3]]
        assert r3.imsize == (20, 12)
        assert r3.rotation == 30

        assert poly.rot90(4).points.tolist() == r0.points.tolist()
        assert poly.rot90(-1).points.tolist() == r3.points.tolist()

    def test_rot90_ellipse_rectangle_polyline_tag_points_weird(self) -> None:
        """Rot90 обрабатывает эллипс/прямоугольник/полигон, прочие дают None/ошибку."""
        ellipse = CVATPoints(
            [5, 4, 2, 1],
            'ellipse',
            imsize=(12, 20),
            rotate_immediately=False,
        )
        assert ellipse.rot90(1).points.tolist() == [[4, 15], [1, 18]]
        assert ellipse.rot90(1).imsize == (20, 12)
        assert ellipse.rot90(3).points.tolist() == [[8, 5], [11, 2]]

        rect = CVATPoints(
            [1, 2, 6, 8],
            'rectangle',
            imsize=(12, 20),
            rotate_immediately=False,
        )
        assert rect.rot90(1).points.tolist() == [[8, 19], [2, 14]]
        assert rect.rot90(3).points.tolist() == [[4, 1], [10, 6]]

        polyline = CVATPoints(
            [[1, 2], [6, 8]],
            'polyline',
            imsize=(12, 20),
            rotate_immediately=False,
        )
        assert polyline.rot90(1) is None
        assert polyline.rot90(3) is None
        assert polyline.rot90(0).type == 'polyline'
        assert polyline.rot90(2).points.tolist() == [[19, 10], [14, 4]]

        tag = CVATPoints([0, 0], 'tag', imsize=(12, 20))
        assert tag.rot90(0).type == 'tag'
        assert tag.rot90(1) is None
        assert tag.rot90(2) is None
        assert tag.rot90(3) is None

        points = CVATPoints([[1, 2], [6, 8]], 'points', imsize=(12, 20))
        assert points.rot90(0).type == 'points'
        assert points.rot90(1) is None
        with pytest.raises(ValueError, match='Неизвестный тип сегмента: points'):
            points.rot90(2)
        assert points.rot90(3) is None

        weird = CVATPoints([[1, 2], [6, 8]], 'weird', imsize=(12, 20))
        assert weird.rot90(0).type == 'weird'
        assert weird.rot90(1) is None
        with pytest.raises(ValueError, match='Неизвестный тип сегмента: weird'):
            weird.rot90(2)

    def test_rot90_explicit_height_width_without_imsize(self) -> None:
        """Rot90 использует явно переданные height/width при отсутствии imsize."""
        poly = CVATPoints([[1, 2], [6, 8], [3, 4]], 'polygon')
        result = poly.rot90(1, height=12, width=20)
        assert result.points.tolist() == [[2, 19], [8, 14], [4, 17]]
        assert result.imsize == (20, 12)

    def test_rot90_without_imsize_raises(self) -> None:
        """rot90 без imsize и размеров изображения выбрасывает ValueError."""
        poly = CVATPoints([[1, 2], [3, 4]], 'polygon')
        with pytest.raises(ValueError, match='Должен быть задан imsize'):
            poly.rot90()


class TestSplitMultipoly:
    """Тесты разбиения и объединения мультиконтуров."""

    def test_get_split_inds_empty_for_nonpolygon_and_short_polygon(self) -> None:
        """Get_split_inds даёт [] для не-полигонов и контуров не длиннее 3 точек."""
        for type_ in ('rectangle', 'polyline', 'ellipse', 'points', 'tag'):
            poly = CVATPoints([[0, 0], [1, 0], [2, 2]], type_)
            assert poly.get_split_inds() == []

        assert CVATPoints([], 'polygon').get_split_inds() == []
        assert CVATPoints([[0, 0]], 'polygon').get_split_inds() == []
        assert CVATPoints([[0, 0], [0, 0], [1, 1]], 'polygon').get_split_inds() == []
        assert CVATPoints([[0, 0], [1, 0], [1, 1]], 'polygon').get_split_inds() == []

    def test_get_split_inds_pairs_triples_and_longer_runs(self) -> None:
        """get_split_inds находит пары/тройки и метки в длинных рядах повторов."""
        two = CVATPoints(
            [
                [0, 0],
                [1, 0],
                [1, 1],
                [0, 1],
                [0, 1],
                [2, 2],
                [3, 2],
                [3, 3],
                [2, 3],
                [2, 3],
            ],
            'polygon',
        )
        inds = two.get_split_inds()
        assert isinstance(inds, np.ndarray)
        assert np.array_equal(inds, np.array([4, 9]))

        triple = CVATPoints(
            [
                [0, 0],
                [1, 0],
                [1, 1],
                [0, 1],
                [0, 1],
                [0, 1],
                [2, 2],
                [3, 2],
            ],
            'polygon',
        )
        assert np.array_equal(triple.get_split_inds(), np.array([4]))

        wrap_triple = CVATPoints([[0, 0], [0, 0], [0, 0], [1, 1], [2, 2]], 'polygon')
        assert np.array_equal(wrap_triple.get_split_inds(), np.array([1]))

        quad = CVATPoints(
            [
                [0, 0],
                [1, 0],
                [1, 1],
                [0, 1],
                [0, 1],
                [0, 1],
                [0, 1],
                [2, 2],
            ],
            'polygon',
        )
        assert np.array_equal(quad.get_split_inds(), np.array([4, 6]))

        wrap_quad = CVATPoints(
            [[0, 0], [0, 0], [0, 0], [0, 0], [1, 1], [2, 2]],
            'polygon',
        )
        assert np.array_equal(wrap_quad.get_split_inds(), np.array([1, 3]))

        all_same = CVATPoints([[5, 5]] * 4, 'polygon')
        assert np.array_equal(all_same.get_split_inds(), np.array([1, 3]))

    def test_split_multipoly_non_polygon(self) -> None:
        """split_multipoly для не-полигона возвращает список с копией объекта."""
        for type_ in ('rectangle', 'polyline', 'ellipse', 'points', 'tag'):
            poly = CVATPoints(
                [[1, 2], [3, 4]],
                type_,
                rotation=15,
                imsize=(10, 12),
                rotate_immediately=False,
            )
            result = poly.split_multipoly()
            assert len(result) == 1
            assert result[0] is not poly
            assert result[0].type == type_
            assert result[0].points.tolist() == [[1, 2], [3, 4]]
            assert result[0].rotation == 15
            assert result[0].imsize == (10, 12)

    def test_split_multipoly_duplicates_and_rotation(self) -> None:
        """split_multipoly режет контур по дублям и применяет rotation к копии."""
        multi = CVATPoints(
            [
                [0, 0],
                [1, 0],
                [1, 1],
                [0, 1],
                [0, 1],
                [2, 2],
                [3, 2],
                [3, 3],
                [2, 3],
                [2, 3],
            ],
            'polygon',
            imsize=(10, 10),
            rotate_immediately=False,
        )
        parts = multi.split_multipoly()
        assert len(parts) == 2
        assert [part.points.tolist() for part in parts] == [
            [[0, 0], [1, 0], [1, 1], [0, 1]],
            [[2, 2], [3, 2], [3, 3], [2, 3]],
        ]
        assert all(part.type == 'polygon' for part in parts)
        assert all(part.rotation == 0 for part in parts)
        assert all(part.imsize == (10, 10) for part in parts)
        assert all(part.attribs == {} for part in parts)

        rotated = CVATPoints(
            [[0, 0], [1, 0], [1, 1], [0, 1]],
            'polygon',
            rotation=90,
            imsize=(10, 10),
            rotate_immediately=False,
        )
        rotated_parts = rotated.split_multipoly()
        assert len(rotated_parts) == 1
        assert rotated_parts[0].rotation == 0
        assert np.allclose(rotated_parts[0].points, rotated.apply_rot().points)

        plain = CVATPoints(
            [[0, 0], [1, 0], [1, 1], [0, 1]],
            'polygon',
            imsize=(10, 10),
            rotate_immediately=False,
        )
        plain_parts = plain.split_multipoly()
        assert len(plain_parts) == 1
        assert plain_parts[0].points.tolist() == plain.points.tolist()
        assert plain_parts[0] is not plain

    def test_unite_multipoly_empty_single_and_normal(self) -> None:
        """Unite_multipoly обрабатывает 0/1/2 контура и восстанавливается split."""
        assert CVATPoints.unite_multipoly([]) is None

        single_contour = [[0, 0], [2, 0], [2, 2], [0, 2]]
        single = CVATPoints.unite_multipoly(
            [single_contour],
            rotation=0,
            imsize=(10, 12),
            attribs={'a': 1},
        )
        assert single is not None
        assert single.type == 'polygon'
        assert single.points.tolist() == single_contour
        assert single.rotation == 0
        assert single.imsize == (10, 12)
        assert single.attribs == {'a': 1}

        c0 = [[0, 0], [2, 0], [2, 2], [0, 2]]
        c1 = [[6, 2], [8, 2], [8, 4], [6, 4]]
        united = CVATPoints.unite_multipoly(
            [c0, c1],
            rotation=0,
            imsize=(10, 10),
            attribs={'b': 2},
        )
        assert united is not None
        assert united.points.tolist() == [*c0, c0[-1], *c1, c1[-1]]
        assert united.type == 'polygon'
        assert united.imsize == (10, 10)
        assert united.attribs == {'b': 2}
        assert [part.points.tolist() for part in united.split_multipoly()] == [
            c0,
            c1,
        ]

    def test_unite_multipoly_degenerate_single_points(self) -> None:
        """unite_multipoly сохраняет одноточечные контуры и разделяется обратно."""
        both_single = CVATPoints.unite_multipoly([[[5, 5]], [[7, 7]]], imsize=(10, 10))
        assert both_single is not None
        assert both_single.type == 'polygon'
        assert both_single.points.tolist() == [
            [5, 5],
            [5, 5],
            [7, 7],
            [7, 7],
        ]
        assert [part.points.tolist() for part in both_single.split_multipoly()] == [
            [[5, 5]],
            [[7, 7]],
        ]

        single_first = CVATPoints.unite_multipoly(
            [[[5, 5]], [[7, 7], [8, 8]]],
            imsize=(10, 10),
        )
        assert single_first is not None
        assert single_first.points.tolist() == [
            [5, 5],
            [5, 5],
            [7, 7],
            [8, 8],
            [8, 8],
        ]
        assert [part.points.tolist() for part in single_first.split_multipoly()] == [
            [[5, 5]],
            [[7, 7], [8, 8]],
        ]

        single_last = CVATPoints.unite_multipoly(
            [[[5, 5], [6, 6]], [[7, 7]]],
            imsize=(10, 10),
        )
        assert single_last is not None
        assert single_last.points.tolist() == [
            [5, 5],
            [6, 6],
            [6, 6],
            [7, 7],
            [7, 7],
        ]
        assert [part.points.tolist() for part in single_last.split_multipoly()] == [
            [[5, 5], [6, 6]],
            [[7, 7]],
        ]

    def test_split_multipoly_long_runs_preserve_single_points(self) -> None:
        """Длинные ряды дублей не мешают восстановить одноточечные контуры."""
        united = CVATPoints.unite_multipoly(
            [[[1, 0], [2, 2]], [[2, 2]]],
            imsize=(4, 4),
        )
        assert united is not None
        assert united.points.tolist() == [
            [1, 0],
            [2, 2],
            [2, 2],
            [2, 2],
            [2, 2],
        ]
        assert [part.points.tolist() for part in united.split_multipoly()] == [
            [[1, 0], [2, 2]],
            [[2, 2]],
        ]

        same_points = CVATPoints.unite_multipoly(
            [[[5, 5]], [[5, 5]]],
            imsize=(8, 8),
        )
        assert same_points is not None
        assert same_points.points.tolist() == [[5, 5]] * 4
        assert [part.points.tolist() for part in same_points.split_multipoly()] == [
            [[5, 5]],
            [[5, 5]],
        ]


class TestFuseMultipoly:
    """Тесты fuse_multipoly."""

    def test_fuse_multipoly_removes_duplicates(self) -> None:
        """fuse_multipoly удаляет подряд идущие и замыкающие дубли точек."""
        poly = CVATPoints(
            [[0, 0], [0, 0], [1, 0], [1, 1], [0, 1], [0, 1], [0, 0]],
            'polygon',
            rotation=15,
            imsize=(10, 12),
            rotate_immediately=False,
            attribs={'a': 1},
        )
        result = poly.fuse_multipoly()
        assert result.type == 'polygon'
        assert result.points.tolist() == [[0, 0], [1, 0], [1, 1], [0, 1]]
        assert result.rotation == 15
        assert result.imsize == (10, 12)
        assert result.attribs == {'a': 1}

    def test_fuse_multipoly_non_polygon_returns_copy(self) -> None:
        """fuse_multipoly возвращает копию для не-полигонов."""
        for type_ in ('rectangle', 'polyline', 'ellipse', 'points', 'tag'):
            poly = CVATPoints(
                [[1, 2], [3, 4]],
                type_,
                rotation=5,
                imsize=(10, 10),
                rotate_immediately=False,
            )
            result = poly.fuse_multipoly()
            assert result is not poly
            assert result.type == type_
            assert result.points.tolist() == [[1, 2], [3, 4]]
            assert result.rotation == 5
            assert result.imsize == (10, 10)

    def test_fuse_multipoly_single_point_and_pair_preserved(self) -> None:
        """fuse_multipoly сохраняет одноточечный контур и пару совпадающих точек."""
        one = CVATPoints(
            [[5, 5]],
            'polygon',
            imsize=(10, 10),
            rotate_immediately=False,
            attribs={'k': 1},
        )
        result_one = one.fuse_multipoly()
        assert result_one.type == 'polygon'
        assert result_one.points.tolist() == [[5, 5]]
        assert result_one.imsize == (10, 10)
        assert result_one.attribs == {'k': 1}

        pair = CVATPoints([[5, 5], [5, 5]]).fuse_multipoly()
        assert pair.type == 'polygon'
        assert pair.points.tolist() == [[5, 5]]

    def test_fuse_multipoly_empty_returns_empty(self) -> None:
        """fuse_multipoly на пустом списке точек возвращает пустой контур."""
        empty = CVATPoints([], 'polygon')
        result = empty.fuse_multipoly()
        assert result.type == 'polygon'
        assert result.points.shape == (0, 2)


class TestFromMask:
    """Тесты векторизации масок from_mask."""

    def test_from_mask_uint8_and_mask_instances(self) -> None:
        """from_mask принимает uint8-массив и Mask, сохраняя attribs Mask."""
        mask: np.ndarray = np.zeros((8, 8), np.uint8)
        mask[2:5, 2:5] = 255
        expected = [[2, 2], [2, 4], [4, 4], [4, 2]]

        result = CVATPoints.from_mask(mask)
        assert result is not None
        assert result.type == 'polygon'
        assert result.points.tolist() == expected
        assert result.imsize == (8, 8)
        assert result.attribs == {}

        bool_mask = Mask(mask.astype(bool), attribs={'a': 1})
        result_bool = CVATPoints.from_mask(bool_mask)
        assert result_bool is not None
        assert result_bool.points.tolist() == expected
        assert result_bool.attribs == {'a': 1}

        uint8_mask = Mask(mask, attribs={'b': 2})
        result_uint8 = CVATPoints.from_mask(uint8_mask)
        assert result_uint8 is not None
        assert result_uint8.points.tolist() == expected
        assert result_uint8.attribs == {'b': 2}

    def test_from_mask_empty_bool_and_invalid(self) -> None:
        """from_mask: None для пустой маски, bool поддержан, список падает."""
        assert CVATPoints.from_mask(np.zeros((5, 5), np.uint8)) is None

        bool_array: np.ndarray = np.zeros((10, 10), bool)
        bool_array[2:5, 2:5] = True
        result = CVATPoints.from_mask(bool_array)
        assert result is not None
        assert result.type == 'polygon'
        assert result.points.tolist() == [[2, 2], [2, 4], [4, 4], [4, 2]]

        with pytest.raises(cv2.error, match='not a numpy array'):
            CVATPoints.from_mask([[0, 0], [0, 0]])

    def test_from_mask_single_isolated_pixel_all_modes(self) -> None:
        """From_mask на одном пикселе даёт одноточечный контур для всех режимов."""
        mask: np.ndarray = np.zeros((12, 12), np.uint8)
        mask[3, 3] = 255
        modes = (
            cv2.CHAIN_APPROX_NONE,
            cv2.CHAIN_APPROX_SIMPLE,
            cv2.CHAIN_APPROX_TC89_L1,
            cv2.CHAIN_APPROX_TC89_KCOS,
        )
        for mode in modes:
            result = CVATPoints.from_mask(mask, mode)
            assert result is not None
            assert result.type == 'polygon'
            assert result.points.tolist() == [[3, 3]]
            assert result.imsize == (12, 12)

    def test_from_mask_two_isolated_pixels_form_multipoly(self) -> None:
        """From_mask на двух одноточечных компонентах сохраняет оба контура."""
        mask: np.ndarray = np.zeros((12, 12), np.uint8)
        mask[2, 2] = 255
        mask[8, 8] = 255
        for mode in (cv2.CHAIN_APPROX_SIMPLE, cv2.CHAIN_APPROX_TC89_KCOS):
            result = CVATPoints.from_mask(mask, mode)
            assert result is not None
            assert result.type == 'polygon'
            assert result.imsize == (12, 12)
            parts = result.split_multipoly()
            assert sorted(part.points.tolist() for part in parts) == [
                [[2, 2]],
                [[8, 8]],
            ]

    def test_from_mask_single_point_plus_square(self) -> None:
        """Одиночная точка рядом с квадратом сохраняется отдельным контуром."""
        mask: np.ndarray = np.zeros((16, 16), np.uint8)
        mask[2, 2] = 255
        mask[8:12, 8:12] = 255
        expected = [
            [8, 8],
            [8, 11],
            [11, 11],
            [11, 8],
            [11, 8],
            [2, 2],
            [2, 2],
        ]
        for mode in (cv2.CHAIN_APPROX_SIMPLE, cv2.CHAIN_APPROX_TC89_KCOS):
            result = CVATPoints.from_mask(mask, mode)
            assert result is not None
            assert result.points.tolist() == expected
            assert result.imsize == (16, 16)
            assert [part.points.tolist() for part in result.split_multipoly()] == [
                [[8, 8], [8, 11], [11, 11], [11, 8]],
                [[2, 2]],
            ]

    def test_from_mask_tc89_collapses_diagonal(self) -> None:
        """TC89 и SIMPLE по-разному упрощают диагональные пиксели."""
        mask: np.ndarray = np.zeros((12, 12), np.uint8)
        mask[2, 2] = 255
        mask[3, 3] = 255

        simple = CVATPoints.from_mask(mask, cv2.CHAIN_APPROX_SIMPLE)
        assert simple is not None
        assert simple.points.tolist() == [[2, 2], [3, 3]]

        tc89 = CVATPoints.from_mask(mask, cv2.CHAIN_APPROX_TC89_KCOS)
        assert tc89 is not None
        assert tc89.points.tolist() == [[3, 3]]

    def test_from_mask_single_point_on_contour_long_run(self) -> None:
        """From_mask сохраняет одноточечный контур в длинном ряду дублей."""
        mask: np.ndarray = np.zeros((4, 4), np.uint8)
        mask[0, 1] = mask[1, 1] = mask[1, 2] = mask[2, 0] = mask[2, 2] = 255
        mask[3, 1] = 255

        result = CVATPoints.from_mask(mask, cv2.CHAIN_APPROX_TC89_KCOS)
        assert result is not None
        assert result.points.tolist() == [
            [1, 0],
            [1, 3],
            [1, 3],
            [1, 3],
            [1, 3],
        ]
        assert [part.points.tolist() for part in result.split_multipoly()] == [
            [[1, 0], [1, 3]],
            [[1, 3]],
        ]
        assert result.draw().shape == (4, 4)

    def test_from_mask_single_point_coincident_smart_fuse(self) -> None:
        """Smart fuse маски с совпадающей точкой разбивается и рисуется."""
        mask: np.ndarray = np.zeros((4, 4), np.uint8)
        mask[0, 1] = mask[0, 2] = mask[1, 0] = 255
        mask[1, 2] = mask[2, 1] = 255

        result = CVATPoints.from_mask(mask, cv2.CHAIN_APPROX_TC89_KCOS)
        assert result is not None
        assert result.points.tolist() == [
            [1, 2],
            [2, 0],
            [2, 0],
            [1, 2],
            [1, 2],
        ]

        fused = result.smart_fuse_multipoly()
        assert fused is not None
        assert fused.points.tolist() == [
            [1, 2],
            [2, 0],
            [1, 2],
            [1, 2],
            [1, 2],
        ]
        assert [part.points.tolist() for part in fused.split_multipoly()] == [
            [[1, 2]],
            [[2, 0], [1, 2]],
        ]
        assert fused.draw().shape == (4, 4)


class TestConstructors:
    """Тесты from_bbox, from_yolobbox, from_yoloseg и from_dfrow."""

    def test_from_bbox_formats_and_bbox_object(self) -> None:
        """from_bbox поддерживает xywh/xyxy и BBox с сохранением attribs."""
        xywh = CVATPoints.from_bbox([1, 2, 3, 4], imsize=(10, 20), format='xywh')
        assert xywh.type == 'rectangle'
        assert xywh.points.tolist() == [[1, 2], [4, 6]]
        assert xywh.imsize == (10, 20)

        xyxy = CVATPoints.from_bbox([1, 2, 3, 4], format='xyxy')
        assert xyxy.points.tolist() == [[1, 2], [3, 4]]
        assert xyxy.imsize is None

        with pytest.raises(ValueError, match='Неподдерживаемый формат: bad!'):
            CVATPoints.from_bbox([1, 2, 3, 4], format='bad')

        bbox = BBox([1, 2, 5, 6], imsize=(99, 88), attribs={'a': 1})
        from_object = CVATPoints.from_bbox(bbox)
        assert from_object.points.tolist() == [[1, 2], [5, 6]]
        assert from_object.attribs == {'a': 1}
        assert from_object.imsize is None

        override = CVATPoints.from_bbox(bbox, imsize=(10, 20), format='ignored')
        assert override.imsize == (10, 20)
        assert override.attribs == {'a': 1}

    def test_from_yolobbox(self) -> None:
        """from_yolobbox переводит относительные cx/cy/w/h в абсолютные xyxy."""
        result = CVATPoints.from_yolobbox(0.5, 0.5, 0.2, 0.4, (10, 20))
        assert result.type == 'rectangle'
        assert result.points.tolist() == [[8.0, 3.0], [12.0, 7.0]]
        assert result.imsize == (10, 20)

    def test_from_yoloseg_variants(self) -> None:
        """from_yoloseg принимает плоский/вложенный список, масштабирует при imsize."""
        flat = CVATPoints.from_yoloseg([0.1, 0.2, 0.3, 0.4], imsize=(10, 20))
        assert flat.type == 'polygon'
        assert flat.points.tolist() == [[2.0, 2.0], [6.0, 4.0]]
        assert flat.imsize == (10, 20)
        assert flat.points.dtype == np.float64

        nested = CVATPoints.from_yoloseg([[0.1, 0.2], [0.3, 0.4]], (10, 20))
        assert nested.points.tolist() == flat.points.tolist()

        relative = CVATPoints.from_yoloseg([0.1, 0.2, 0.3, 0.4])
        assert relative.imsize is None
        assert relative.points.tolist() == [[0.1, 0.2], [0.3, 0.4]]

        empty = CVATPoints.from_yoloseg([], (10, 20))
        assert empty.points.shape == (0, 2)

    def test_from_dfrow_dict_series_and_rotation(self) -> None:
        """from_dfrow читает points/type/rotation/attribs и опцию rotate_immediately."""
        raw = {
            'points': [1, 2, 3, 4],
            'type': 'rectangle',
            'rotation': 0.0,
            'label': 'cat',
            'group': 2,
            'occluded': True,
            'extra': 'ignored',
        }
        result = CVATPoints.from_dfrow(raw, imsize=(10, 20))
        assert result.type == 'rectangle'
        assert result.points.tolist() == [[1, 2], [3, 4]]
        assert result.rotation == 0.0
        assert result.imsize == (10, 20)
        assert result.attribs == {'label': 'cat', 'group': 2, 'occluded': True}

        from_series = CVATPoints.from_dfrow(pd.Series(raw), imsize=(10, 20))
        assert from_series.attribs == {'label': 'cat', 'group': 2, 'occluded': True}

        rotated_raw = {
            'points': [2, 2, 6, 6],
            'type': 'rectangle',
            'rotation': 90.0,
            'label': 'a',
        }
        rotated = CVATPoints.from_dfrow(rotated_raw, imsize=(10, 10))
        assert rotated.type == 'polygon'
        assert rotated.rotation == 0
        assert rotated.points.tolist() == [[6, 2], [6, 6], [2, 6], [2, 2]]

        kept = CVATPoints.from_dfrow(
            rotated_raw,
            imsize=(10, 10),
            rotate_immediately=False,
        )
        assert kept.type == 'rectangle'
        assert kept.rotation == 90.0
        assert kept.points.tolist() == [[2, 2], [6, 6]]


class TestReducepolyYoloseg:
    """Тесты reducepoly и yoloseg."""

    def test_reducepoly_requires_polygon(self) -> None:
        """Reducepoly падает на assert для не-полигона."""
        for type_ in ('rectangle', 'polyline'):
            poly = CVATPoints([[0, 0], [1, 0], [1, 1]], type_)
            with pytest.raises(AssertionError):
                poly.reducepoly()

    def test_reducepoly_empty_and_too_short_return_copy(self) -> None:
        """Reducepoly на пустом/коротком контуре возвращает копию."""
        empty = CVATPoints(
            [],
            'polygon',
            rotation=15,
            imsize=(10, 20),
            rotate_immediately=False,
        )
        empty_result = empty.reducepoly()
        assert empty_result is not empty
        assert empty_result.points.shape == (0, 2)
        assert empty_result.rotation == 15
        assert empty_result.imsize == (10, 20)

        short = CVATPoints(
            [[0, 0], [5, 5]],
            'polygon',
            rotation=15,
            imsize=(10, 20),
            rotate_immediately=False,
        )
        short_result = short.reducepoly(1.5)
        assert short_result is not short
        assert short_result.points.tolist() == [[0, 0], [5, 5]]
        assert short_result.rotation == 15
        assert short_result.imsize == (10, 20)

    def test_reducepoly_single_and_multipoly(self) -> None:
        """Reducepoly упрощает одиночный контур и обрабатывает мультиконтур."""
        poly = CVATPoints(
            [[0, 0], [5, 0], [10, 0], [10, 10], [0, 10]],
            'polygon',
            rotation=30,
            imsize=(20, 20),
            rotate_immediately=False,
            attribs={'r': 1},
        )
        reduced = poly.reducepoly(1.5)
        assert reduced.type == 'polygon'
        assert reduced.points.tolist() == [[0, 0], [10, 0], [10, 10], [0, 10]]
        assert reduced.rotation == 30
        assert reduced.imsize == (20, 20)
        assert reduced.attribs == {'r': 1}

        c0 = [[0, 0], [2, 0], [2, 2], [0, 2]]
        c1 = [[6, 2], [8, 2], [8, 4], [6, 4]]
        multi = CVATPoints.unite_multipoly(
            [c0, c1],
            rotation=0,
            imsize=(10, 10),
            attribs={'a': 1},
        )
        assert multi is not None
        reduced_multi = multi.reducepoly(0.5)
        assert reduced_multi.type == 'polygon'
        assert reduced_multi.points.tolist() == multi.points.tolist()
        assert reduced_multi.imsize == (10, 10)
        assert reduced_multi.attribs == {}

    def test_yoloseg_polygon_and_other_types(self) -> None:
        """Yoloseg переводит полигон, прямоугольник, эллипс, тег в относительные."""
        poly = CVATPoints(
            [[2, 4], [6, 8]],
            'polygon',
            imsize=(10, 20),
            rotate_immediately=False,
        )
        assert np.allclose(poly.yoloseg(), [0.1, 0.4, 0.3, 0.8])
        assert np.allclose(poly.yoloseg(10, 20), [0.1, 0.4, 0.3, 0.8])

        rect = CVATPoints(
            [1, 2, 7, 8],
            'rectangle',
            imsize=(10, 20),
            rotate_immediately=False,
        )
        assert np.allclose(rect.yoloseg(), [0.05, 0.2, 0.35, 0.2, 0.35, 0.8, 0.05, 0.8])

        tag = CVATPoints([0, 0], 'tag', imsize=(10, 20), rotate_immediately=False)
        assert np.allclose(tag.yoloseg(), [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])

        ellipse = CVATPoints(
            [5, 5, 2, 3],
            'ellipse',
            imsize=(10, 20),
            rotate_immediately=False,
        )
        ellipse_result = ellipse.yoloseg()
        assert ellipse_result.shape == (128,)
        assert np.isclose(ellipse_result[0], 0.4)
        assert np.isclose(ellipse_result[1], 0.5)

    def test_yoloseg_errors(self) -> None:
        """Yoloseg без imsize или для неподдерживаемых типов выбрасывает ошибки."""
        with pytest.raises(ValueError, match='Должен быть задан imsize'):
            CVATPoints([[2, 4]], 'polygon').yoloseg()
        with pytest.raises(ValueError, match='Должен быть задан imsize'):
            CVATPoints([1, 2, 3, 4], 'rectangle').yoloseg()

        polyline = CVATPoints(
            [[1, 2], [3, 4]],
            'polyline',
            imsize=(10, 20),
            rotate_immediately=False,
        )
        with pytest.raises(ValueError, match='Неизвестный тип сегмента: polyline'):
            polyline.yoloseg()

        weird = CVATPoints(
            [[1, 2], [3, 4]],
            'weird',
            imsize=(10, 20),
            rotate_immediately=False,
        )
        with pytest.raises(ValueError, match='Неизвестный тип сегмента: weird'):
            weird.yoloseg()

        polygon = CVATPoints(
            [[2, 4]],
            'polygon',
            imsize=(10, 20),
            rotate_immediately=False,
        )
        with pytest.raises(TypeError, match='unsupported operand type'):
            polygon.yoloseg(height=10)


class TestDistanceAndSmartFuse:
    """Тесты расстояний и smart_fuse_multipoly."""

    def test_distance_sqr_matrix_and_nearest_cross(self) -> None:
        """_distance_sqr_matrix и _nearest_points работают для двух наборов точек."""
        p1 = np.array([[0, 0], [3, 4], [10, 0]])
        p2 = np.array([[1, 0], [0, 5]])

        same = CVATPoints._distance_sqr_matrix(p1)  # noqa: SLF001
        assert same.shape == (3, 3)
        assert same.tolist() == [[0, 25, 100], [25, 0, 65], [100, 65, 0]]

        cross = CVATPoints._distance_sqr_matrix(p1, p2)  # noqa: SLF001
        assert cross.shape == (3, 2)
        assert cross.tolist() == [[1, 25], [20, 10], [81, 125]]

        assert CVATPoints._nearest_points(p1, p2) == (0, 0, 1)  # noqa: SLF001

    def test_nearest_points_same_contour_bugs(self) -> None:
        """_nearest_points одного контура возвращает диагональ/падает на коротких."""
        p1 = np.array([[0, 0], [3, 4], [10, 0]])
        assert CVATPoints._nearest_points(p1) == (1, 1, 0)  # noqa: SLF001

        duplicate = np.array([[0, 0], [0, 0], [5, 5]])
        assert CVATPoints._nearest_points(duplicate) == (0, 1, 0)  # noqa: SLF001

        with pytest.raises(AssertionError):
            CVATPoints._nearest_points(np.array([[0, 0], [3, 4]]))  # noqa: SLF001
        with pytest.raises(AssertionError):
            CVATPoints._nearest_points(np.array([[0, 0]]))  # noqa: SLF001
        with pytest.raises(ValueError, match='zero-size array'):
            CVATPoints._nearest_points(np.zeros((0, 2)))  # noqa: SLF001

    def test_smart_fuse_non_polygon_returns_copy(self) -> None:
        """smart_fuse_multipoly возвращает копию для не-полигона."""
        for type_ in ('rectangle', 'polyline', 'ellipse', 'points', 'tag'):
            poly = CVATPoints(
                [[1, 2], [4, 5]],
                type_,
                imsize=(10, 10),
                rotate_immediately=False,
            )
            result = poly.smart_fuse_multipoly()
            assert result is not None
            assert result is not poly
            assert result.type == type_
            assert result.points.tolist() == [[1, 2], [4, 5]]
            assert result.imsize == (10, 10)

    def test_smart_fuse_single_polygon(self) -> None:
        """smart_fuse_multipoly для одиночного полигона возвращает разбитую копию."""
        poly = CVATPoints(
            [[0, 0], [2, 0], [2, 2], [0, 2]],
            'polygon',
            imsize=(10, 10),
            rotate_immediately=False,
            attribs={'a': 1},
        )
        result = poly.smart_fuse_multipoly()
        assert result is not None
        assert result is not poly
        assert result.type == 'polygon'
        assert result.points.tolist() == poly.points.tolist()
        assert result.imsize == (10, 10)

    def test_smart_fuse_two_contours_with_bridge(self) -> None:
        """smart_fuse_multipoly соединяет два контура перемычкой."""
        c0 = [[0, 0], [2, 0], [2, 2], [0, 2]]
        c1 = [[6, 2], [8, 2], [8, 4], [6, 4]]
        united = CVATPoints.unite_multipoly(
            [c0, c1],
            rotation=0,
            imsize=(10, 10),
            attribs={'a': 1},
        )
        assert united is not None
        result = united.smart_fuse_multipoly()
        assert result is not None
        assert result.type == 'polygon'
        assert result.points.tolist() == [
            [0, 0],
            [2, 0],
            [2, 2],
            [6, 2],
            [8, 2],
            [8, 4],
            [6, 4],
            [6, 2],
            [2, 2],
            [0, 2],
        ]
        assert result.imsize == (10, 10)
        assert result.attribs == {'a': 1}

    def test_smart_fuse_three_contours_while_loop(self) -> None:
        """smart_fuse_multipoly строит дерево перемычек для трёх контуров."""
        c0 = [[0, 0], [2, 0], [2, 2], [0, 2]]
        c1 = [[6, 2], [8, 2], [8, 4], [6, 4]]
        c2 = [[20, 0], [22, 0], [22, 2], [20, 2]]
        united = CVATPoints.unite_multipoly(
            [c0, c1, c2],
            rotation=0,
            imsize=(30, 30),
            attribs={'b': 2},
        )
        assert united is not None
        result = united.smart_fuse_multipoly()
        assert result is not None
        assert len(result) == 16
        assert result.points.tolist() == [
            [0, 0],
            [2, 0],
            [2, 2],
            [6, 2],
            [8, 2],
            [20, 2],
            [20, 0],
            [22, 0],
            [22, 2],
            [20, 2],
            [8, 2],
            [8, 4],
            [6, 4],
            [6, 2],
            [2, 2],
            [0, 2],
        ]
        assert result.imsize == (30, 30)
        assert result.attribs == {'b': 2}

    def test_smart_fuse_single_point_on_contour_vertex(self) -> None:
        """smart_fuse сохраняет одноточечный контур на вершине и не ломает draw."""
        united = CVATPoints.unite_multipoly(
            [
                [[0, 0], [10, 0], [10, 10], [0, 10]],
                [[0, 0]],
            ],
            imsize=(20, 20),
        )
        assert united is not None
        result = united.smart_fuse_multipoly()
        assert result is not None
        assert result.points.tolist() == [
            [0, 0],
            [10, 0],
            [10, 10],
            [0, 10],
            [0, 0],
            [0, 0],
            [0, 0],
        ]
        assert [part.points.tolist() for part in result.split_multipoly()] == [
            [[0, 0]],
            [[10, 0], [10, 10], [0, 10], [0, 0]],
        ]
        assert result.draw().shape == (20, 20)

    def test_smart_fuse_split_none_returns_none(self) -> None:
        """smart_fuse_multipoly возвращает None, если split_multipoly вернул None."""
        poly = CVATPoints([[0, 0], [1, 0], [1, 1]], 'polygon')
        with patch.object(CVATPoints, 'split_multipoly', return_value=None):
            assert poly.smart_fuse_multipoly() is None


class TestDrawShow:
    """Тесты отрисовки draw и показа show."""

    def test_draw_polygon_auto_image_and_shift(self) -> None:
        """Draw без изображения создаёт холст по imsize или по габаритам контура."""
        poly = CVATPoints([[2, 3], [8, 4], [5, 9]], 'polygon')
        auto = poly.draw()
        assert auto.shape == (7, 7)
        assert auto.dtype == np.uint8
        assert np.count_nonzero(auto) > 0

        negative = CVATPoints([[-3, -2], [2, 1]], 'polygon')
        shifted = negative.draw()
        assert shifted.shape == (4, 6)
        assert np.count_nonzero(shifted) > 0

        with_size = CVATPoints([[1, 1], [4, 1], [4, 4]], 'polygon', imsize=(6, 8))
        imsized = with_size.draw()
        assert imsized.shape == (6, 8)
        assert np.count_nonzero(imsized) > 0

    def test_draw_empty_contours(self) -> None:
        """Draw на пустом контуре: ошибка без размера, копия холста с размером."""
        with pytest.raises(ValueError, match='zero-size array'):
            CVATPoints([], 'polygon').draw()

        with_size = CVATPoints([], 'polygon', imsize=(6, 8)).draw()
        assert with_size.shape == (6, 8)
        assert np.count_nonzero(with_size) == 0

        source: np.ndarray = np.zeros((4, 5), np.uint8)
        result = CVATPoints([], 'polygon').draw(img=source)
        assert result is not source
        assert np.array_equal(result, source)

    def test_draw_polygon_thickness_color_alpha(self) -> None:
        """Draw полигона: толщина/заливка/цвет/полупрозрачность и копирование img."""
        img: np.ndarray = np.zeros((60, 60, 3), np.uint8)
        poly = CVATPoints(
            [[20, 20], [30, 20], [30, 30], [20, 30]],
            'polygon',
            imsize=(60, 60),
        )
        outline = poly.draw(img=img, color=(10, 20, 30), thickness=1)
        assert np.count_nonzero(img) == 0
        assert np.any(np.all(outline == np.array([10, 20, 30]), axis=-1))

        thicker = poly.draw(img=img, color=(10, 20, 30), thickness=2)
        assert np.count_nonzero(thicker) > np.count_nonzero(outline)

        zero = poly.draw(img=img, color=(10, 20, 30), thickness=0)
        assert np.count_nonzero(zero) == 0

        filled = poly.draw(img=img, color=(10, 20, 30), thickness=-1)
        assert np.count_nonzero(filled) > np.count_nonzero(outline)
        assert np.any(np.all(filled == np.array([10, 20, 30]), axis=-1))

        blended = poly.draw(img=img, color=(200, 100, 50), alpha=0.5)
        assert np.any(np.all(blended == np.array([100, 50, 25]), axis=-1))

    def test_draw_polyline_thickness_and_start_point(self) -> None:
        """Draw полилинии: толщины и обводка стартовой точки у мультиконтура."""
        img: np.ndarray = np.zeros((60, 60), np.uint8)
        line = CVATPoints(
            [[10, 10], [25, 10], [25, 25]],
            'polyline',
            imsize=(60, 60),
        )
        outline = line.draw(img=img, color=255, thickness=1)
        start = line.draw(img=img, color=255, thickness=1, show_start_point=True)
        assert np.count_nonzero(start) > np.count_nonzero(outline)
        assert np.count_nonzero(line.draw(img=img, color=255, thickness=0)) == 0
        assert np.count_nonzero(line.draw(img=img, color=255, thickness=-1)) == 0

        multi = CVATPoints.unite_multipoly(
            [
                [[10, 10], [20, 10], [20, 20], [10, 20]],
                [[35, 35], [45, 35], [45, 45], [35, 45]],
            ],
            rotation=0,
            imsize=(60, 60),
        )
        assert multi is not None
        no_start = multi.draw(img=img, color=255, thickness=1)
        with_start = multi.draw(img=img, color=255, thickness=1, show_start_point=True)
        assert np.count_nonzero(with_start) > np.count_nonzero(no_start)

    def test_draw_rectangle_ellipse_rotation_points(self) -> None:
        """Draw рисует прямоугольник, эллипс (с rotation) и точки с разной толщиной."""
        img: np.ndarray = np.zeros((60, 60), np.uint8)
        rect = CVATPoints([10, 10, 25, 20], 'rectangle', imsize=(60, 60))
        assert np.count_nonzero(rect.draw(img=img, color=255, thickness=0)) == 0
        rect_outline = rect.draw(img=img, color=255, thickness=1)
        rect_filled = rect.draw(img=img, color=255, thickness=-1)
        assert np.count_nonzero(rect_outline) > 0
        assert np.count_nonzero(rect_filled) > np.count_nonzero(rect_outline)
        rect_start = rect.draw(img=img, color=255, thickness=1, show_start_point=True)
        assert np.array_equal(rect_start, rect_outline)

        ellipse = CVATPoints(
            [30, 30, 10, 5],
            'ellipse',
            imsize=(60, 60),
            rotate_immediately=False,
        )
        ellipse_rot = CVATPoints(
            [30, 30, 10, 5],
            'ellipse',
            rotation=45,
            imsize=(60, 60),
            rotate_immediately=False,
        )
        assert np.count_nonzero(ellipse.draw(img=img, color=255, thickness=0)) == 0
        ellipse_plain = ellipse.draw(img=img, color=255, thickness=1)
        ellipse_rotated = ellipse_rot.draw(img=img, color=255, thickness=2)
        assert np.count_nonzero(ellipse_plain) > 0
        assert np.count_nonzero(ellipse_rotated) > 0
        assert not np.array_equal(ellipse_plain, ellipse_rotated)

        points = CVATPoints([[10, 10], [30, 30]], 'points', imsize=(60, 60))
        assert np.count_nonzero(points.draw(img=img, color=255, thickness=0)) == 0
        assert np.count_nonzero(points.draw(img=img, color=255, thickness=-1)) == 0
        points_drawn = points.draw(img=img, color=255, thickness=3)
        assert np.count_nonzero(points_drawn) > 0

        rotated_rect = CVATPoints(
            [20, 20, 30, 40],
            'rectangle',
            rotation=30,
            imsize=(60, 60),
            rotate_immediately=False,
        )
        rotated_rect_img = rotated_rect.draw(
            img=np.zeros((60, 60), np.uint8),
            color=255,
            thickness=1,
        )
        assert rotated_rect_img.shape == (60, 60)
        assert np.count_nonzero(rotated_rect_img) > 0

    def test_draw_caption_all_types(self) -> None:
        """Draw с caption размещает надпись для всех поддерживаемых типов."""
        img: np.ndarray = np.zeros((60, 60, 3), np.uint8)
        shapes = [
            CVATPoints(
                [[15, 15], [45, 15], [30, 45]],
                'polygon',
                imsize=(60, 60),
            ),
            CVATPoints(
                [[15, 15], [45, 15], [30, 45]],
                'polyline',
                imsize=(60, 60),
            ),
            CVATPoints([15, 15, 45, 45], 'rectangle', imsize=(60, 60)),
            CVATPoints(
                [30, 30, 10, 5],
                'ellipse',
                imsize=(60, 60),
                rotate_immediately=False,
            ),
            CVATPoints([[20, 20], [40, 40]], 'points', imsize=(60, 60)),
        ]
        for shape in shapes:
            plain = shape.draw(img=img, color=(255, 255, 255))
            captioned = shape.draw(img=img, color=(255, 255, 255), caption='hi')
            assert np.count_nonzero(captioned) > np.count_nonzero(plain)

    def test_draw_caption_on_grayscale_raises(self) -> None:
        """Draw с caption и tuple-цветом на grayscale падает из-за каналов."""
        poly = CVATPoints([[10, 10], [30, 10], [30, 30]], 'polygon', imsize=(60, 60))
        img: np.ndarray = np.zeros((60, 60), np.uint8)
        with pytest.raises(ValueError, match='could not broadcast'):
            poly.draw(img=img, color=(255, 255, 255), caption='hi')

    def test_draw_unknown_type_raises(self) -> None:
        """Draw выбрасывает ValueError с типом контура для неизвестного типа."""
        for type_ in ('tag', 'weird'):
            poly = CVATPoints([[1, 1], [2, 2]], type_, imsize=(10, 10))
            with pytest.raises(ValueError, match=f'Неизвестный тип контура "{type_}"!'):
                poly.draw()

    def test_draw_fillpoly_error_prints_and_reraises(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """При ошибке cv2.fillPoly draw печатает параметры и пробрасывает исключение."""
        poly = CVATPoints([[1, 1], [3, 1], [3, 3]], 'polygon', imsize=(5, 5))
        img: np.ndarray = np.zeros((5, 5), np.uint8)
        with (
            patch.object(cvat.cv2, 'fillPoly', side_effect=RuntimeError('boom')),
            pytest.raises(RuntimeError, match='boom'),
        ):
            poly.draw(img=img, color=7, thickness=-1)
        captured = capsys.readouterr()
        assert '(5, 5)' in captured.out
        assert '7' in captured.out

    def test_show_mocks_plt(self) -> None:
        """Show вызывает plt.imshow с нарисованным изображением и отключает оси."""
        poly = CVATPoints([[10, 10], [20, 10], [20, 20]], 'polygon', imsize=(30, 30))
        img: np.ndarray = np.zeros((30, 30), np.uint8)
        expected = poly.draw(img=img, color=255, thickness=1)

        with (
            patch('cvat.plt.imshow') as mock_imshow,
            patch('cvat.plt.axis') as mock_axis,
        ):
            result = poly.show(img=img, color=255, thickness=1)

        assert result is None
        mock_imshow.assert_called_once()
        assert np.array_equal(mock_imshow.call_args.args[0], expected)
        mock_axis.assert_called_once()
        assert mock_axis.call_args.args == (False,)


class TestObj2DfrowHelper:
    """Тесты вспомогательной функции obj2dfrow из диапазона строк."""

    def test_obj2dfrow_bbox_mask_and_invalid(self) -> None:
        """Obj2dfrow конвертирует BBox/Mask в строку датафрейма и отклоняет прочее."""
        bbox = BBox([1, 2, 5, 6], attribs={'label': 'cat'})
        bbox_row = cvat.obj2dfrow(bbox)
        assert bbox_row['type'].iloc[0] == 'rectangle'
        assert np.array_equal(bbox_row['points'].iloc[0], [1, 2, 5, 6])
        assert bbox_row['label'].iloc[0] == 'cat'

        mask_array: np.ndarray = np.zeros((6, 6), np.uint8)
        mask_array[1:4, 1:4] = 255
        mask = Mask(mask_array, attribs={'label': 'dog'})
        mask_row = cvat.obj2dfrow(mask)
        assert mask_row['type'].iloc[0] == 'polygon'
        assert np.array_equal(mask_row['points'].iloc[0], [1, 1, 1, 3, 3, 3, 3, 1])
        assert mask_row['label'].iloc[0] == 'dog'

        with pytest.raises(TypeError, match='Неподдерживаемый тип'):
            cvat.obj2dfrow('bad')


# labels_interpolation:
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


def _sync_mpmap(
    func: Callable[..., list[object]],
    *args: Iterable[object],
    desc: str | None = None,
    **_kwargs: object,
) -> list[object]:
    """Синхронно применяет func к аргументам, игнорируя статусбар."""
    del desc
    return [func(*item) for item in zip(*args, strict=True)]


@pytest.fixture(autouse=True)
def _replace_mpmap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Заменяет параллельный mpmap из utils на синхронный аналог."""
    monkeypatch.setattr(cvat, 'mpmap', _sync_mpmap)


@pytest.fixture
def task_file(tmp_path: Path) -> Path:
    """Создаёт временную задачу CVAT и возвращает путь к файлу в data."""
    task_root = tmp_path / 'myproj' / 'task'
    data_dir = task_root / 'data'
    data_dir.mkdir(parents=True)
    task_desc = {'name': 'Task X', 'subset': 'train', 'status': 'done'}
    (task_root / 'task.json').write_text(
        json.dumps(task_desc),
        encoding='utf-8',
    )
    return data_dir / 'img.jpg'


def make_labels_df(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Создаёт датафрейм CVAT из списка словарей строк."""
    df = cvat.new_df()
    for row in rows:
        df = cvat.add_row2df(df, **row)
    return df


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
    """Формирует словарь строки трека или шейпа для add_row2df."""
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
    """Формирует словарь строки тега для add_row2df."""
    return {
        'label': label,
        'frame': frame,
        'true_frame': true_frame,
        'type': 'tag',
        'outside': outside,
    }


class _SdkLabel:
    """Имитация объекта SDK с методом to_dict."""

    def to_dict(self) -> dict[str, object]:
        """Возвращает описание метки как словарь."""
        return {
            'name': 'sdk',
            'color': '#123456',
            'type': 'rectangle',
            'id': 5,
            'has_parent': True,
        }


class _CVATLabelsWithEmptySublabels(cvat.CVATLabels):
    """Набор меток, у копий которого подметки сброшены в пустой список."""

    def copy(self) -> cvat.CVATLabels:
        """Копирует метки, заменяя подметки на пустой список."""
        copied = super().copy()
        for label in copied:
            label.sublabels = []
        return copied


class TestObj2Dfrow:
    """Тесты для obj2dfrow."""

    def test_bbox_to_dfrow(self) -> None:
        """BBox превращается в строку типа rectangle с его точками и attribs."""
        bbox = BBox([1, 2, 11, 22], imsize=(30, 40), attribs={'k': 'v'})
        row = cvat.obj2dfrow(bbox)
        assert row['type'].tolist() == ['rectangle']
        assert row['points'].iloc[0].tolist() == [1, 2, 11, 22]
        assert row['attribs'].iloc[0] == {'k': 'v'}
        assert row['rotation'].iloc[0] == 0.0

    def test_mask_to_dfrow(self) -> None:
        """Mask превращается в строку polygon с контуром и attribs."""
        mask_array: np.ndarray = np.zeros((10, 12), dtype=bool)
        mask_array[2:5, 3:7] = True
        mask = Mask(mask_array, attribs={'foo': 'bar'})
        row = cvat.obj2dfrow(mask)
        assert row['type'].tolist() == ['polygon']
        assert row['points'].iloc[0].tolist() == [3, 2, 3, 4, 6, 4, 6, 2]
        assert row['attribs'].iloc[0] == {'foo': 'bar'}

    def test_unsupported_type_raises_type_error(self) -> None:
        """Неподдерживаемый объект вызывает TypeError с типом объекта."""
        with pytest.raises(TypeError, match='Неподдерживаемый тип') as exc_info:
            cvat.obj2dfrow('bad')
        assert str(exc_info.value) == "Неподдерживаемый тип: <class 'str'>!"


class TestCVATLabelSVGElement:
    """Тесты для CVATLabelSVGElement."""

    def test_parses_all_numeric_attribute_sets(self) -> None:
        """Целочисленные и вещественные ключи преобразуются, прочие остаются."""
        xml = (
            '<node data-element-id="1" data-label-id="2" data-node-id="3" '
            'data-node-from="4" data-node-to="5" cx="1.5" cy="2.5" r="3.5" '
            'x1="4.5" x2="5.5" y1="6.5" y2="7.5" fill="red"/>'
        )
        elem = cvat.CVATLabelSVGElement(xml)
        assert elem.name == 'node'
        assert elem.dict == {
            'data-element-id': 1,
            'data-label-id': 2,
            'data-node-id': 3,
            'data-node-from': 4,
            'data-node-to': 5,
            'cx': 1.5,
            'cy': 2.5,
            'r': 3.5,
            'x1': 4.5,
            'x2': 5.5,
            'y1': 6.5,
            'y2': 7.5,
            'fill': 'red',
        }

    def test_to_str_serializes_element(self) -> None:
        """to_str возвращает XML-строку с строковыми значениями атрибутов."""
        elem = cvat.CVATLabelSVGElement(
            '<rect data-element-id="7" cx="1.5" fill="red"/>',
        )
        assert elem.to_str() == ('<rect data-element-id="7" cx="1.5" fill="red" />')

    def test_element_without_attributes(self) -> None:
        """Элемент без атрибутов даёт пустой словарь и самозакрывающийся тег."""
        elem = cvat.CVATLabelSVGElement('<g/>')
        assert elem.name == 'g'
        assert elem.dict == {}
        assert elem.to_str() == '<g />'


class TestCVATLabelSVG:
    """Тесты для CVATLabelSVG."""

    def test_splits_lines_and_skips_empty_lines(self) -> None:
        """Многострочный SVG разбирается по непустым строкам."""
        svg = cvat.CVATLabelSVG(
            '<rect data-element-id="1" cx="1.5"/>\n\n<circle cy="2"/>',
        )
        assert [elem.name for elem in svg.elems] == ['rect', 'circle']
        assert svg.to_str() == (
            '<rect data-element-id="1" cx="1.5" />\n<circle cy="2.0" />'
        )

    def test_empty_svg(self) -> None:
        """Пустая строка даёт пустой список элементов и пустую строку."""
        svg = cvat.CVATLabelSVG('')
        assert svg.elems == []
        assert svg.to_str() == ''


class TestCVATLabel:
    """Тесты для CVATLabel."""

    def test_init_from_string_defaults(self) -> None:
        """Строковая метка получает значения по умолчанию."""
        label = cvat.CVATLabel('cat')
        assert label.name == 'cat'
        assert label.color == '#ff0000'
        assert label.type == 'any'
        assert label.attributes == []
        assert label.sublabels.names() == []
        assert label.svg.to_str() == ''
        assert label.id is None
        assert label.parent_id is None
        assert label.has_parent is None
        assert str(label) == 'cat'

    def test_init_from_sdk_like_object(self) -> None:
        """Объект с to_dict конвертируется в словарь перед разбором."""
        label = cvat.CVATLabel(_SdkLabel())
        assert label.name == 'sdk'
        assert label.color == '#123456'
        assert label.type == 'rectangle'
        assert label.id == 5
        assert label.has_parent is True
        assert label.parent_id is None

    def test_init_from_dict_with_all_known_fields(self) -> None:
        """Словарь со всеми известными полями сохраняет их в атрибутах."""
        label = cvat.CVATLabel(
            {
                'name': 'root',
                'color': '#010203',
                'type': 'rectangle',
                'attributes': [{'name': 'attr'}],
                'svg': '<rect data-element-id="1"/>',
                'sublabels': [
                    {'name': 'child', 'color': '#0a0b0c', 'type': 'any'},
                ],
                'id': 10,
                'parent_id': 2,
                'has_parent': True,
                'task_id': 1,
                'project_id': 3,
            },
        )
        assert label.name == 'root'
        assert label.color == '#010203'
        assert label.type == 'rectangle'
        assert label.attributes == [{'name': 'attr'}]
        assert label.sublabels.names() == ['child']
        assert label.svg.to_str() == '<rect data-element-id="1" />'
        assert label.id == 10
        assert label.parent_id == 2
        assert label.has_parent is True

    def test_unknown_key_raises_value_error(self) -> None:
        """Незнакомое поле метки вызывает ValueError со списком полей."""
        with pytest.raises(ValueError, match='неожиданные поля') as exc_info:
            cvat.CVATLabel(
                {
                    'name': 'x',
                    'color': '#ffffff',
                    'type': 'any',
                    'surprise': 42,
                },
            )
        assert str(exc_info.value) == (
            'В метке обнаружены неожиданные поля:\nsurprise: 42!'
        )

    def test_rgb_getter_returns_imagecolor_tuple(self) -> None:
        """Свойство rgb возвращает кортеж RGB из цвета метки."""
        label = cvat.CVATLabel('cat')
        assert label.rgb == (255, 0, 0)

    def test_rgb_setter_accepts_list_with_float_and_int(self) -> None:
        """Вещественные каналы списка переводятся в 0..255, целые сохраняются."""
        label = cvat.CVATLabel('cat')
        label.rgb = [0.5, 1.0, 128]
        assert label.color == '#7fff80'
        assert label.rgb == (127, 255, 128)

    def test_rgb_setter_accepts_tuple(self) -> None:
        """Кортеж каналов также преобразуется в HEX-цвет списком."""
        label = cvat.CVATLabel('cat')
        label.rgb = (0.0, 0, 1.0)
        assert label.color == '#0000ff'

    def test_rgb_setter_accepts_scalar_int_and_float(self) -> None:
        """Скаляр разворачивается в три серых канала, float масштабируется."""
        label = cvat.CVATLabel('cat')
        label.rgb = 85
        assert label.color == '#555555'
        label.rgb = 0.5
        assert label.color == '#7f7f7f'

    @pytest.mark.parametrize('channel', [1.5, -0.1])
    def test_rgb_setter_rejects_out_of_range_float(self, channel: float) -> None:
        """Вещественный канал вне диапазона 0..1 нарушает assert."""
        label = cvat.CVATLabel('cat')
        with pytest.raises(AssertionError):
            label.rgb = channel

    def test_to_dict_omits_empty_optional_fields(self) -> None:
        """to_dict не включает пустые attributes, svg и sublabels."""
        label = cvat.CVATLabel('cat')
        assert label.to_dict() == {
            'name': 'cat',
            'color': '#ff0000',
            'type': 'any',
        }

    def test_to_dict_includes_non_empty_fields(self) -> None:
        """to_dict включает заполненные поля и конвертирует sublabels/svg."""
        label = cvat.CVATLabel(
            {
                'name': 'root',
                'color': '#010203',
                'type': 'rectangle',
                'attributes': [{'name': 'attr'}],
                'svg': '<rect data-element-id="1"/>',
                'sublabels': [
                    {'name': 'child', 'color': '#0a0b0c', 'type': 'any'},
                ],
            },
        )
        expected = {
            'name': 'root',
            'color': '#010203',
            'type': 'rectangle',
            'attributes': [{'name': 'attr'}],
            'svg': '<rect data-element-id="1" />',
            'sublabels': [
                {'name': 'child', 'color': '#0a0b0c', 'type': 'any'},
            ],
        }
        assert label.to_dict() == expected
        assert label.to_dict('ignored', extra='value') == expected


class TestCVATLabels:
    """Тесты для CVATLabels."""

    def test_init_from_json_file(self, tmp_path: Path) -> None:
        """Строка с .json читается через json2obj как список меток."""
        path = tmp_path / 'labels.json'
        payload = [{'name': 'a', 'color': '#010203', 'type': 'any'}]
        path.write_text(json.dumps(payload), encoding='utf-8')
        labels = cvat.CVATLabels(str(path))
        assert labels.names() == ['a']
        assert labels.to_dicts() == payload

    def test_init_from_jsonl_file(self, tmp_path: Path) -> None:
        """Строка с .jsonl читается построчно."""
        path = tmp_path / 'labels.jsonl'
        lines = [
            {'name': 'b', 'color': '#111111', 'type': 'any'},
            {'name': 'a', 'color': '#222222', 'type': 'rectangle'},
        ]
        path.write_text(
            '\n'.join(json.dumps(line) for line in lines),
            encoding='utf-8',
        )
        labels = cvat.CVATLabels(str(path))
        assert labels.names() == ['b', 'a']
        assert labels.to_dicts() == lines

    def test_init_unsupported_file_suffix_raises_assertion(self) -> None:
        """Путь с расширением не .json/.jsonl нарушает assert."""
        with pytest.raises(AssertionError):
            cvat.CVATLabels('labels.txt')

    def test_init_all_strings_assigns_varied_colors(self) -> None:
        """Для списка строк цвета заменяются на разнообразные из get_n_colors."""
        labels = cvat.CVATLabels(['b', 'a'])
        assert labels.names() == ['b', 'a']
        assert labels.to_dicts() == [
            {'name': 'b', 'color': '#ff0000', 'type': 'any'},
            {'name': 'a', 'color': '#00ffff', 'type': 'any'},
        ]

    def test_init_tuple_of_dicts_preserves_colors(self) -> None:
        """Кортеж словарей разбирается без перекрашивания."""
        labels = cvat.CVATLabels(
            ({'name': 'a', 'color': '#010203', 'type': 'any'},),
        )
        assert labels.to_dicts() == [
            {'name': 'a', 'color': '#010203', 'type': 'any'},
        ]

    def test_init_set_of_strings_assigns_both_colors(self) -> None:
        """Множество строк также перекрашивается через get_n_colors."""
        labels = cvat.CVATLabels({'b', 'a'})
        assert sorted(labels.names()) == ['a', 'b']
        assert {item['color'] for item in labels.to_dicts()} == {
            '#ff0000',
            '#00ffff',
        }

    def test_init_mixed_strings_and_dicts_stops_recoloring(self) -> None:
        """При наличии словаря перекрашивание не выполняется для всех меток."""
        labels = cvat.CVATLabels(
            [
                'plain',
                {'name': 'dict', 'color': '#010203', 'type': 'rectangle'},
            ],
        )
        assert labels.names() == ['plain', 'dict']
        assert labels.to_dicts()[0]['color'] == '#ff0000'
        assert labels.to_dicts()[1]['color'] == '#010203'

    def test_init_empty_list(self) -> None:
        """Пустой список даёт набор без меток."""
        labels = cvat.CVATLabels([])
        assert labels.labels == []
        assert labels.names() == []
        assert labels.to_dicts() == []

    def test_copy_is_deep_and_drops_excess_fields(self) -> None:
        """Метод copy создаёт новые объекты и теряет поля id/parent_id/has_parent."""
        labels = cvat.CVATLabels(
            [
                {
                    'name': 'a',
                    'color': '#010203',
                    'type': 'any',
                    'sublabels': [
                        {'name': 'child', 'color': '#040506', 'type': 'any'},
                    ],
                    'id': 77,
                    'parent_id': 3,
                    'has_parent': True,
                },
            ],
        )
        copied = labels.copy()
        assert copied is not labels
        assert copied.labels is not labels.labels
        assert copied.labels[0] is not labels.labels[0]
        assert copied.labels[0].sublabels is not labels.labels[0].sublabels
        assert copied.to_dicts() == labels.to_dicts()
        assert copied.labels[0].id is None
        assert copied.labels[0].parent_id is None
        assert copied.labels[0].has_parent is None
        copied.labels[0].color = '#ffffff'
        assert labels.labels[0].color == '#010203'

    def test_sort_sorts_labels_and_sublabels_without_mutating_original(
        self,
    ) -> None:
        """Метод sort возвращает копию с упорядоченными метками и подметками."""
        labels = cvat.CVATLabels(
            [
                {'name': 'z', 'color': '#000001', 'type': 'any'},
                {
                    'name': 'a',
                    'color': '#000002',
                    'type': 'any',
                    'sublabels': [
                        {'name': 'sub_z', 'color': '#000003', 'type': 'any'},
                        {'name': 'sub_a', 'color': '#000004', 'type': 'any'},
                    ],
                },
            ],
        )
        sorted_labels = labels.sort()
        assert labels.names() == ['z', 'a']
        assert labels.labels[1].sublabels.names() == ['sub_z', 'sub_a']
        assert sorted_labels.names() == ['a', 'z']
        assert sorted_labels.labels[0].sublabels.names() == ['sub_a', 'sub_z']

    def test_sort_handles_falsy_sublabels(self) -> None:
        """Ветка с ложным label.sublabels не вызывает sort у подметок."""
        labels = _CVATLabelsWithEmptySublabels(['b', 'a'])
        sorted_labels = labels.sort()
        assert sorted_labels.names() == ['a', 'b']

    def test_iter_returns_labels_in_order(self) -> None:
        """__iter__ перебирает вложенный список меток по порядку."""
        labels = cvat.CVATLabels(['b', 'a'])
        assert [label.name for label in labels] == ['b', 'a']

    def test_next_raises_type_error_for_list(self) -> None:
        """__next__ пытается вызвать next у списка и получает TypeError."""
        labels = cvat.CVATLabels(['b', 'a'])
        with pytest.raises(TypeError, match='not an iterator'):
            next(labels)

    def test_getattr_proxies_attributes_to_inner_list(self) -> None:
        """__getattr__ пробрасывает атрибуты к вложенному списку меток."""
        labels = cvat.CVATLabels(['b', 'a'])
        assert labels.index(labels.labels[0]) == 0
        assert labels.count(labels.labels[0]) == 1
        with pytest.raises(AttributeError):
            _ = labels.missing_attribute

    def test_names_returns_label_names(self) -> None:
        """Метод names возвращает имена всех меток."""
        labels = cvat.CVATLabels(['b', 'a'])
        assert labels.names() == ['b', 'a']

    def test_get_ipy_radio_buttons_kwargs(self) -> None:
        """Метод возвращает опции и описание радиокнопок Jupyter."""
        labels = cvat.CVATLabels(['b', 'a'])
        assert labels.get_ipy_radio_buttons_kwargs() == {
            'options': ['b', 'a'],
            'description': 'Класс:',
        }
        assert labels.get_ipy_radio_buttons_kwargs('Метка:') == {
            'options': ['b', 'a'],
            'description': 'Метка:',
        }


class TestInterpolateDf:
    """Тесты для interpolate_df."""

    def test_empty_df_returns_same_object(self) -> None:
        """Пустой датафрейм возвращается как есть; interpolated_only даёт None."""
        empty = make_labels_df([])
        result = cvat.interpolate_df(empty, {0: 0})
        assert result is empty
        assert cvat.interpolate_df(empty, {0: 0}, interpolated_only=True) is None

    def test_empty_true_frames_raises_value_error(self) -> None:
        """Пустой словарь true_frames приводит к ошибке max()."""
        with pytest.raises(ValueError, match='max'):
            cvat.interpolate_df(make_labels_df([]), {})

    def test_missing_frame_in_true_frames_raises_key_error(self) -> None:
        """Кадр датафрейма, отсутствующий в true_frames, даёт KeyError."""
        df = make_labels_df(
            [
                track_row(frame=0, true_frame=0, points=PTS_A),
                track_row(frame=2, true_frame=5, points=PTS_B),
            ],
        )
        with pytest.raises(KeyError) as exc_info:
            cvat.interpolate_df(df, {0: 0, 1: 1})
        assert exc_info.value.args[0] == 2

    def test_nan_track_id_raises_unbound_local_error(self) -> None:
        """NaN в track_id порождает пустой track_df и UnboundLocalError."""
        df = make_labels_df([track_row(frame=0, true_frame=0, points=PTS_A)])
        df.loc[0, 'track_id'] = np.nan
        with pytest.raises(UnboundLocalError, match='cur_row'):
            cvat.interpolate_df(df, {0: 0})

    def test_gap_of_two_frames_uses_single_point_branch(self) -> None:
        """Пропуск одного кадра: morph возвращает один CVATPoints."""
        df = make_labels_df(
            [
                track_row(frame=0, true_frame=0, points=PTS_A),
                track_row(frame=2, true_frame=10, points=PTS_B),
            ],
        )
        result = cvat.interpolate_df(df, {0: 0, 1: 5, 2: 10})
        assert result['frame'].tolist() == [0, 2, 1]
        assert result['true_frame'].tolist() == [0, 10, 5]
        assert result['type'].tolist() == ['polygon', 'polygon', 'polygon']
        np.testing.assert_allclose(
            result['points'].iloc[2],
            [1.0, 1.0, 11.0, 1.0, 11.0, 11.0, 1.0, 11.0],
        )
        assert df['frame'].tolist() == [0, 2]

    def test_gap_of_three_frames_uses_points_list_branch(self) -> None:
        """Пропуск двух кадров: morph возвращает список CVATPoints."""
        df = make_labels_df(
            [
                track_row(frame=0, true_frame=0, points=PTS_A),
                track_row(frame=3, true_frame=13, points=PTS_B),
            ],
        )
        result = cvat.interpolate_df(
            df,
            {0: 0, 1: 11, 2: 12, 3: 13},
        )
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

    def test_adjacent_frames_skip_interpolation(self) -> None:
        """Соседние кадры не порождают дополнительных строк."""
        df = make_labels_df(
            [
                track_row(frame=0, true_frame=0, points=PTS_A),
                track_row(frame=1, true_frame=1, points=PTS_B),
            ],
        )
        result = cvat.interpolate_df(df, {0: 0, 1: 1})
        assert result['frame'].tolist() == [0, 1]

    def test_prev_outside_skips_interpolation(self) -> None:
        """Если предыдущий ключ скрыт (outside=True), интерполяция пропускается."""
        df = make_labels_df(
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
        result = cvat.interpolate_df(df, {0: 0, 1: 5, 2: 10})
        assert result['frame'].tolist() == [0, 2]

    def test_tail_is_filled_up_to_last_frame(self) -> None:
        """После последнего ключа кадры до last_frame копируют последнюю строку."""
        df = make_labels_df([track_row(frame=0, true_frame=10, points=PTS_A)])
        result = cvat.interpolate_df(df, {0: 10, 1: 20, 2: 30})
        assert result['frame'].tolist() == [0, 1, 2]
        assert result['true_frame'].tolist() == [10, 20, 30]
        for points in result['points']:
            np.testing.assert_allclose(points, PTS_A)

    def test_tail_skipped_when_last_row_outside(self) -> None:
        """Скрытая последняя строка не достраивает хвост."""
        df = make_labels_df(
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
        result = cvat.interpolate_df(df, {0: 0, 1: 1, 2: 2})
        assert result['frame'].tolist() == [0, 1]

    def test_tail_skipped_when_last_row_is_on_last_frame(self) -> None:
        """Строка на последнем кадре не требует достройки хвоста."""
        df = make_labels_df([track_row(frame=2, true_frame=20, points=PTS_A)])
        result = cvat.interpolate_df(df, {0: 0, 1: 10, 2: 20})
        assert result['frame'].tolist() == [2]

    def test_interpolated_only_excludes_original_rows(self) -> None:
        """interpolated_only=True возвращает только добавленные кадры."""
        df = make_labels_df(
            [
                track_row(frame=0, true_frame=0, points=PTS_A),
                track_row(frame=2, true_frame=10, points=PTS_B),
            ],
        )
        result = cvat.interpolate_df(
            df,
            {0: 0, 1: 5, 2: 10},
            interpolated_only=True,
        )
        assert result['frame'].tolist() == [1]
        assert result['true_frame'].tolist() == [5]
        np.testing.assert_allclose(
            result['points'].iloc[0],
            [1.0, 1.0, 11.0, 1.0, 11.0, 11.0, 1.0, 11.0],
        )

    def test_multiple_tracks_groups_labels_and_types(self) -> None:
        """Несколько треков разных меток, групп и типов интерполируются отдельно."""
        df = make_labels_df(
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

    def test_ellipse_type_is_preserved_during_interpolation(self) -> None:
        """Эллипс интерполируется с сохранением типа."""
        df = make_labels_df(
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
        result = cvat.interpolate_df(df, {0: 0, 1: 1, 2: 2})
        assert result['type'].tolist() == ['ellipse', 'ellipse', 'ellipse']
        np.testing.assert_allclose(
            result['points'].iloc[2],
            [5.5, 5.5, 2.5, 2.5],
        )

    def test_tags_and_shapes_are_ignored_during_interpolation(self) -> None:
        """Теги и шейпы остаются в исходном датафрейме без интерполяции."""
        df = make_labels_df(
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

    def test_dataframe_without_tracks_returns_same_object(self) -> None:
        """Датафрейм только из тегов и шейпов возвращается без изменений."""
        df = make_labels_df(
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
        result = cvat.interpolate_df(df, {0: 0})
        assert result is df


class TestInterpolateTaskAndTasks:
    """Тесты для interpolate_task и interpolate_tasks_df."""

    def test_interpolate_task_processes_each_subtask(self) -> None:
        """interpolate_task интерполирует каждый датафрейм задачи."""
        df1 = make_labels_df(
            [
                track_row(frame=0, true_frame=0, points=PTS_A),
                track_row(frame=2, true_frame=10, points=PTS_B),
            ],
        )
        df2 = make_labels_df([tag_row(frame=0, true_frame=0)])
        true_frames1 = {0: 0, 1: 5, 2: 10}
        true_frames2 = {0: 0}
        task = [
            (df1, 'f1', true_frames1),
            (df2, ['f2a', 'f2b'], true_frames2),
        ]
        result = cvat.interpolate_task(task)
        assert len(result) == 2
        assert result[0][0]['frame'].tolist() == [0, 2, 1]
        assert result[0][1] == 'f1'
        assert result[0][2] is true_frames1
        assert result[1][0] is df2
        assert result[1][1] == ['f2a', 'f2b']
        assert result[1][2] is true_frames2
        assert cvat.interpolate_task([]) == []

    def test_interpolate_tasks_df_maps_tasks(self) -> None:
        """interpolate_tasks_df применяет interpolate_task ко всем задачам."""
        df = make_labels_df(
            [
                track_row(frame=0, true_frame=0, points=PTS_A),
                track_row(frame=2, true_frame=10, points=PTS_B),
            ],
        )
        tasks = [[(df, 'f', {0: 0, 1: 5, 2: 10})], []]
        result = cvat.interpolate_tasks_df(tasks, desc='Интерполяция')
        assert len(result) == 2
        assert result[0][0][0]['frame'].tolist() == [0, 2, 1]
        assert result[1] == []
        assert cvat.interpolate_tasks_df([]) == []


class TestSplitSubtaskByLabels:
    """Тесты для split_subtask_by_labels."""

    def test_valid_multiple_intervals(
        self,
        task_file: Path,
    ) -> None:
        """Несколько интервалов режутся по scene-start/scene-finish включительно."""
        file_path = str(task_file)
        df = make_labels_df(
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

    def test_no_active_scene_labels_returns_subtask_unchanged(
        self,
        task_file: Path,
    ) -> None:
        """Без активных scene-start/scene-finish подзадача не дробится."""
        file_path = str(task_file)
        hidden_scene = make_labels_df(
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
        empty = make_labels_df([])
        empty_subtask = (empty, file_path, {0: 0})
        empty_result = cvat.split_subtask_by_labels(empty_subtask)
        assert len(empty_result) == 1
        assert empty_result[0] is empty_subtask

    def test_none_df_debug_true_prints_and_returns_subtask(
        self,
        task_file: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """None-датафрейм при debug_mode=True печатает сообщение и не падает."""
        subtask = (None, str(task_file), {0: 0})
        result = cvat.split_subtask_by_labels(subtask, debug_mode=True)
        assert len(result) == 1
        assert result[0] is subtask
        assert capsys.readouterr().out == (f'Не заполнен "{task_file}"\n\n')

    def test_none_df_debug_false_raises_value_error(
        self,
        task_file: Path,
    ) -> None:
        """None-датафрейм при debug_mode=False вызывает ValueError."""
        subtask = (None, str(task_file), {0: 0})
        with pytest.raises(ValueError, match='Не заполнен') as exc_info:
            cvat.split_subtask_by_labels(subtask, debug_mode=False)
        assert str(exc_info.value) == f'Не заполнен "{task_file}"\n'

    def test_list_file_path(self, task_file: Path) -> None:
        """Список файлов сохраняется в результате и используется для task_dir."""
        file_paths = [
            str(task_file.parent / 'a.jpg'),
            str(task_file.parent / 'b.jpg'),
        ]
        df = make_labels_df(
            [
                tag_row(frame=0, true_frame=0, label='scene-start'),
                track_row(frame=1, true_frame=1, points=PTS_A),
                tag_row(frame=2, true_frame=2, label='scene-finish'),
            ],
        )
        subtask = (df, file_paths, {0: 0, 1: 1, 2: 2})
        result = cvat.split_subtask_by_labels(subtask)
        assert len(result) == 1
        assert result[0][0]['frame'].tolist() == [1]
        assert result[0][1] is file_paths
        assert result[0][2] == {0: 0, 1: 1, 2: 2}

    def test_none_df_with_list_path_prints_joined_paths(
        self,
        task_file: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Для списка файлов отладочное сообщение склеивает пути через |."""
        file_paths = [
            str(task_file.parent / 'a.jpg'),
            str(task_file.parent / 'b.jpg'),
        ]
        subtask = (None, file_paths, {0: 0})
        result = cvat.split_subtask_by_labels(subtask, debug_mode=True)
        assert result[0] is subtask
        assert capsys.readouterr().out == (f'Не заполнен "{"|".join(file_paths)}"\n\n')

    def test_double_start_debug_true_and_false(
        self,
        task_file: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Два scene-start подряд: debug печатает и прерывается, иначе ValueError."""
        df = make_labels_df(
            [
                tag_row(frame=0, true_frame=0, label='scene-start'),
                tag_row(frame=1, true_frame=10, label='scene-start'),
            ],
        )
        subtask = (df, str(task_file), {0: 0, 1: 10})
        message = (
            f'{task_file}:\n(0 (1  <- Два начала последовательности '
            'в метках подряд в кадре №1(10) датасета "myproj" '
            'задачи "Task X"!\n'
        )
        result = cvat.split_subtask_by_labels(subtask, debug_mode=True)
        assert result == []
        assert capsys.readouterr().out == message + '\n'
        with pytest.raises(ValueError, match='Два начала') as exc_info:
            cvat.split_subtask_by_labels(subtask, debug_mode=False)
        assert str(exc_info.value) == message

    def test_finish_without_start_debug_true_and_false(
        self,
        task_file: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """scene-finish без начала: debug печатает и прерывается, иначе ValueError."""
        df = make_labels_df(
            [tag_row(frame=0, true_frame=0, label='scene-finish')],
        )
        subtask = (df, str(task_file), {0: 0})
        message = (
            f'{task_file}:\n)0  <- Конец последовательности в метках без '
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

    def test_unclosed_sequence_debug_true_and_false(
        self,
        task_file: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Незакрытый интервал: debug печатает и возвращает готовые части."""
        df = make_labels_df(
            [
                tag_row(frame=0, true_frame=0, label='scene-start'),
                track_row(frame=1, true_frame=10, points=PTS_A),
                tag_row(frame=2, true_frame=20, label='scene-finish'),
                tag_row(frame=3, true_frame=30, label='scene-start'),
            ],
        )
        subtask = (df, str(task_file), {0: 0, 1: 10, 2: 20, 3: 30})
        message = (
            f'{task_file}:\n(0 )2 (3  <- Ненайден конец последовательности '
            'датасета "myproj" задачи "Task X"!\n'
        )
        result = cvat.split_subtask_by_labels(subtask, debug_mode=True)
        assert len(result) == 1
        assert result[0][0]['frame'].tolist() == [1]
        assert result[0][2] == {0: 0, 1: 10, 2: 20}
        assert capsys.readouterr().out == message + '\n'
        with pytest.raises(
            ValueError,
            match='Ненайден конец',
        ) as exc_info:
            cvat.split_subtask_by_labels(subtask, debug_mode=False)
        assert str(exc_info.value) == message


class TestSplitTaskByLabels:
    """Тесты для split_task_by_labels."""

    def test_splits_all_subtasks_and_keeps_unchanged(
        self,
        task_file: Path,
    ) -> None:
        """Задача дробится по всем подзадачам, подзадачи без меток сохраняются."""
        file_path = str(task_file)
        df_split = make_labels_df(
            [
                tag_row(frame=0, true_frame=0, label='scene-start'),
                track_row(frame=1, true_frame=1, points=PTS_A),
                tag_row(frame=2, true_frame=2, label='scene-finish'),
            ],
        )
        df_plain = make_labels_df(
            [track_row(frame=0, true_frame=0, points=PTS_A)],
        )
        split_subtask = (df_split, file_path, {0: 0, 1: 1, 2: 2})
        plain_subtask = (df_plain, file_path, {0: 0})
        result = cvat.split_task_by_labels([split_subtask, plain_subtask])
        assert len(result) == 2
        assert result[0][0]['frame'].tolist() == [1]
        assert result[0][2] == {0: 0, 1: 1, 2: 2}
        assert result[1] is plain_subtask
        assert cvat.split_task_by_labels([]) == []


class TestSplitTrueFramesInTasks:
    """Тесты для split_true_frames_in_tasks."""

    def test_filters_empty_tasks_and_splits_others(
        self,
        task_file: Path,
    ) -> None:
        """Пустые задачи и задачи без резов отбрасываются из результата."""
        file_path = str(task_file)
        df_valid = make_labels_df(
            [
                tag_row(frame=0, true_frame=0, label='scene-start'),
                track_row(frame=1, true_frame=1, points=PTS_A),
                tag_row(frame=2, true_frame=2, label='scene-finish'),
            ],
        )
        valid_task = [(df_valid, file_path, {0: 0, 1: 1, 2: 2})]
        empty_task: list[object] = []
        df_bad = make_labels_df(
            [
                tag_row(frame=0, true_frame=0, label='scene-start'),
                tag_row(frame=1, true_frame=1, label='scene-start'),
            ],
        )
        invalid_task = [(df_bad, file_path, {0: 0, 1: 1})]
        result = cvat.split_true_frames_in_tasks(
            [valid_task, empty_task, invalid_task],
            desc='Расщепление',
        )
        assert len(result) == 1
        assert len(result[0]) == 1
        assert result[0][0][0]['frame'].tolist() == [1]
        assert cvat.split_true_frames_in_tasks([]) == []

    def test_debug_false_is_propagated_to_subtasks(
        self,
        task_file: Path,
    ) -> None:
        """debug_mode=False передаётся в split_task_by_labels и пробрасывает ошибку."""
        df_bad = make_labels_df(
            [
                tag_row(frame=0, true_frame=0, label='scene-start'),
                tag_row(frame=1, true_frame=1, label='scene-start'),
            ],
        )
        task = [(df_bad, str(task_file), {0: 0, 1: 1})]
        with pytest.raises(ValueError, match='Два начала'):
            cvat.split_true_frames_in_tasks([task], debug_mode=False)


class TestFuseMultipolyInDf:
    """Тесты для fuse_multipoly_in_df и smart_fuse_multipoly_in_df."""

    def test_fuse_multipoly_removes_duplicates(self) -> None:
        """Грубое объединение убирает подряд идущие и циклические дубли."""
        result = cvat.fuse_multipoly_in_df(
            [0, 0, 0, 0, 10, 0, 10, 10, 0, 10, 0, 10],
        )
        assert result.tolist() == [0, 0, 10, 0, 10, 10, 0, 10]

    def test_fuse_multipoly_multipoly(self) -> None:
        """Грубое объединение убирает дубли-перемычки многоконтурного контура."""
        result = cvat.fuse_multipoly_in_df(MULTIPOLY)
        assert result.tolist() == ROUGH_FUSED

    def test_smart_fuse_multipoly_simple_polygon(self) -> None:
        """Умное объединение не меняет простой многоугольник."""
        result = cvat.smart_fuse_multipoly_in_df(PTS_A)
        assert result.tolist() == PTS_A

    def test_smart_fuse_multipoly_multipoly(self) -> None:
        """Умное объединение строит перемычки между частями контура."""
        result = cvat.smart_fuse_multipoly_in_df(MULTIPOLY)
        assert result.tolist() == SMART_FUSED


class TestDropUnlabeledFramesAndTotal:
    """Тесты для drop_unlabeled_frames и get_total_frames."""

    def test_drop_unlabeled_frames_filters_true_frames(self) -> None:
        """Оставляет только ключи true_frames, найденные в столбце true_frame."""
        df1 = make_labels_df(
            [
                track_row(frame=0, true_frame=0, points=PTS_A),
                track_row(frame=2, true_frame=2, points=PTS_B),
            ],
        )
        df2 = make_labels_df([])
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

    def test_drop_unlabeled_frames_compares_values_with_labels(self) -> None:
        """Значения true_frames сравниваются с разметкой по true_frame."""
        df = make_labels_df([track_row(frame=0, true_frame=100, points=PTS_A)])
        result = cvat.drop_unlabeled_frames([[(df, 'f', {0: 100, 1: 7})]])
        assert result[0][0][2] == {0: 100}

    def test_get_total_frames_sums_lengths(self) -> None:
        """Суммирует размеры словарей true_frames по всем подзадачам."""
        empty = cvat.new_df()
        tasks = [
            [(empty, 'f', {0: 0, 1: 1})],
            [],
            [(empty, 'f', {0: 0}), (empty, 'f', {0: 0, 1: 1, 2: 2})],
        ]
        assert cvat.get_total_frames(tasks) == 6
        assert cvat.get_total_frames([]) == 0


class TestTaskFuseMultipoly:
    """Тесты для task_fuse_multipoly и tasks_fuse_multipoly."""

    def test_task_fuse_multipoly_rough_mode_and_none_df(self) -> None:
        """smart=False применяет грубое объединение только к polygon-строкам."""
        df = make_labels_df(
            [
                track_row(
                    frame=0,
                    true_frame=0,
                    points=MULTIPOLY,
                    track_id=1,
                    label='poly',
                ),
                track_row(
                    frame=0,
                    true_frame=0,
                    points=PTS_A,
                    track_id=2,
                    type_='rectangle',
                    label='rect',
                ),
                tag_row(frame=0, true_frame=0, label='tag'),
            ],
        )
        true_frames = {0: 0}
        result = cvat.task_fuse_multipoly(
            [(df, 'f', true_frames), (None, 'n', {})],
            smart=False,
        )
        assert len(result) == 2
        assert isinstance(result[0], list)
        assert result[0][1] == 'f'
        assert result[0][2] is true_frames
        fused_df = result[0][0]
        assert fused_df is not df
        assert fused_df['points'].iloc[0].tolist() == ROUGH_FUSED
        assert list(fused_df['points'].iloc[1]) == PTS_A
        assert len(fused_df['points'].iloc[2]) == 0
        assert list(df['points'].iloc[0]) == MULTIPOLY
        assert result[1] == [None, 'n', {}]
        assert cvat.task_fuse_multipoly([]) == []

    def test_task_fuse_multipoly_smart_mode(self) -> None:
        """smart=True применяет умное объединение контуров."""
        df = make_labels_df(
            [
                track_row(
                    frame=0,
                    true_frame=0,
                    points=MULTIPOLY,
                    track_id=1,
                    label='poly',
                ),
            ],
        )
        result = cvat.task_fuse_multipoly([(df, 'f', {0: 0})], smart=True)
        assert result[0][0]['points'].iloc[0].tolist() == SMART_FUSED

    def test_tasks_fuse_multipoly_modes_and_empty_tasks(self) -> None:
        """Обрабатывает список задач в обоих режимах и отбрасывает пустые."""
        df = make_labels_df(
            [
                track_row(
                    frame=0,
                    true_frame=0,
                    points=MULTIPOLY,
                    track_id=1,
                ),
            ],
        )
        task = [(df, 'f', {0: 0})]
        rough = cvat.tasks_fuse_multipoly(
            [task, []],
            smart=False,
            desc='Грубое объединение',
        )
        assert len(rough) == 2
        assert rough[0][0][0]['points'].iloc[0].tolist() == ROUGH_FUSED
        assert rough[1] == []
        smart = cvat.tasks_fuse_multipoly([task], desc='Умное объединение')
        assert smart[0][0][0]['points'].iloc[0].tolist() == SMART_FUSED
        assert list(df['points'].iloc[0]) == MULTIPOLY
        assert cvat.tasks_fuse_multipoly([]) == []


# io_masks:
def _make_io_df(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Создаёт датафрейм cvat из списка словарей с дефолтными полями."""
    full_rows = [copy.deepcopy(cvat.df_default_vals) | row for row in rows]
    df = pd.DataFrame(index=range(len(full_rows)))
    for column, dtype in cvat.df_columns_type.items():
        values = [row[column] for row in full_rows]
        series_dtype = dtype if dtype is not str else object
        df[column] = pd.Series(values, dtype=series_dtype)
    return df


def _write_image(path: Path, width: int = 40, height: int = 20) -> str:
    """Создаёт небольшое цветное изображение и возвращает путь строкой."""
    img: np.ndarray = np.zeros((height, width, 3), dtype=np.uint8)
    assert cv2.imwrite(str(path), img)
    return str(path)


def _write_json(path: Path, data: object) -> None:
    """Записывает JSON-файл в UTF-8."""
    path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')


def _make_task_dir(
    parent: Path,
    name: str = 'task1',
    annotations: list[dict[str, object]] | None = None,
) -> Path:
    """Создаёт синтетическую папку CVAT-задачи с одним заданием."""
    task_dir = parent / name
    data_dir = task_dir / 'data'
    data_dir.mkdir(parents=True)
    _write_image(data_dir / 'frame.png')
    task_desc = {
        'name': name,
        'subset': '',
        'status': '',
        'jobs': [{'start_frame': 0, 'stop_frame': 1}],
        'data': {
            'start_frame': 0,
            'stop_frame': 1,
            'frame_filter': 'filter=1',
            'deleted_frames': [],
        },
    }
    if annotations is None:
        annotations = [
            {
                'tags': [],
                'shapes': [
                    {
                        'type': 'polygon',
                        'label': 'cat',
                        'frame': 0,
                        'points': [1.0, 1.0, 5.0, 1.0, 5.0, 5.0],
                        'rotation': 0.0,
                    },
                ],
                'tracks': [],
            },
        ]
    _write_json(task_dir / 'task.json', task_desc)
    _write_json(task_dir / 'annotations.json', annotations)
    return task_dir


def _serial_mpmap(
    func: Callable[..., object],
    *args: list[object],
    **_kwargs: object,
) -> list[object]:
    """Последовательный аналог utils.mpmap для тестов без multiprocessing."""
    return [func(*items) for items in zip(*args, strict=True)]


class _FakeImg2Df:
    """Поддельный предразметчик с методом reset и очередью результатов."""

    def __init__(self, outputs: list[pd.DataFrame | None]) -> None:
        """Инициализирует очередь результатов и счётчик reset."""
        self.outputs = iter(outputs)
        self.reset_count = 0
        self.received: list[np.ndarray] = []

    def reset(self) -> None:
        """Фиксирует вызов сброса состояния."""
        self.reset_count += 1

    def __call__(self, img: np.ndarray) -> pd.DataFrame | None:
        """Возвращает очередной результат и сохраняет входное изображение."""
        self.received.append(img)
        return next(self.outputs)


def _constant_detector(img: np.ndarray) -> pd.DataFrame | None:
    """Предразметчик-функция без reset, всегда возвращающий одну метку."""
    assert img.ndim == 3
    return _make_io_df(
        [
            {
                'label': None,
                'frame': 0,
                'true_frame': 0,
                'type': 'polygon',
                'points': [1.0, 1.0, 5.0, 1.0, 5.0, 5.0],
            },
        ],
    )


def _identity_masks(masks: list[Mask]) -> list[Mask]:
    """Возвращает список масок без изменений."""
    return masks


def _masks_to_uint8(masks: list[Mask]) -> list[Mask]:
    """Переводит bool-маски в uint8-изображения для векторизации."""
    return [Mask(mask.to_image(np.uint8), attribs=mask.attribs) for mask in masks]


def _clear_masks(masks: list[Mask]) -> list[Mask]:
    """Возвращает пустые uint8-маски в том же количестве."""
    return [
        Mask(np.zeros_like(mask.array, dtype=np.uint8), attribs=mask.attribs)
        for mask in masks
    ]


def _drop_one_mask(masks: list[Mask]) -> list[Mask]:
    """Удаляет последнюю маску из списка."""
    return masks[:-1]


class _UnsupportedObj:
    """Объект с attribs, но без поддержки в objs2df."""

    def __init__(self) -> None:
        """Инициализирует пустые атрибуты."""
        self.attribs: dict[str, object] = {}


class TestCvatBackups2Tasks:
    """Тесты для cvat_backups2tasks."""

    def test_filters_and_sorts_tasks(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Полный проход по бекапу с пустой разметкой возвращает задачи."""
        monkeypatch.setattr(cvat, 'mpmap', _serial_mpmap)
        backups_dir = tmp_path / 'backups'
        dataset_dir = backups_dir / 'dataset1'
        empty_annotations: list[dict[str, object]] = [
            {'tags': [], 'shapes': [], 'tracks': []},
        ]
        _make_task_dir(dataset_dir, 'task_b', empty_annotations)
        _make_task_dir(dataset_dir, 'task_a', empty_annotations)
        (dataset_dir / 'not_a_task.txt').write_text('x', encoding='utf-8')
        (backups_dir / 'root_file.txt').write_text('x', encoding='utf-8')

        tasks = cvat.cvat_backups2tasks(str(backups_dir))

        assert len(tasks) == 2
        assert all(len(task) == 1 for task in tasks)
        assert tasks[0][0][0].empty
        assert tasks[0][0][1].endswith('task_a/data/frame.png')
        assert tasks[1][0][1].endswith('task_b/data/frame.png')
        assert len(tasks[0][0][2]) == 2

    def test_non_empty_backup_raises_unhashable_dict(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Непустая разметка из бекапа падает на dict в drop_duplicates."""
        monkeypatch.setattr(cvat, 'mpmap', _serial_mpmap)
        backups_dir = tmp_path / 'backups'
        dataset_dir = backups_dir / 'dataset1'
        _make_task_dir(dataset_dir, 'task1')

        with pytest.raises(TypeError, match='unhashable type'):
            cvat.cvat_backups2tasks(str(backups_dir))


class TestYandex2Subtask:
    """Тесты для yandex2subtask."""

    def test_nested_and_flat_frames_sorted(
        self,
        tmp_path: Path,
    ) -> None:
        """Кадры сортируются по frame, поддерживаются плоские и None-данные."""
        image = _write_image(tmp_path / 'frame.png', width=40, height=20)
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
        _write_json(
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

    def test_flat_frame_without_input_values_key(
        self,
        tmp_path: Path,
    ) -> None:
        """Плоский формат без ключей input/output тоже читается."""
        image = _write_image(tmp_path / 'frame.png')
        json_file = tmp_path / 'flat.json'
        _write_json(
            json_file,
            [
                {
                    'frame': 0,
                    'polygons': [
                        {
                            'label': 'dog',
                            'shape': 'polygon',
                            'points': [
                                {'left': 0.1, 'top': 0.1},
                                {'left': 0.2, 'top': 0.1},
                                {'left': 0.2, 'top': 0.2},
                            ],
                        },
                    ],
                },
            ],
        )

        df, _, true_frames = cvat.yandex2subtask(str(json_file), image)

        assert true_frames == {0: 0}
        assert df['label'].tolist() == ['dog']

    def test_non_polygon_raises_assertion_error(
        self,
        tmp_path: Path,
    ) -> None:
        """Неподдерживаемая форма полигона приводит к AssertionError."""
        image = _write_image(tmp_path / 'frame.png')
        json_file = tmp_path / 'bad.json'
        _write_json(
            json_file,
            [
                {
                    'frame': 0,
                    'polygons': [
                        {
                            'label': 'cat',
                            'shape': 'rectangle',
                            'points': [],
                        },
                    ],
                },
            ],
        )

        with pytest.raises(AssertionError):
            cvat.yandex2subtask(str(json_file), image)


class TestGetSingleValInDf:
    """Тесты для get_single_val_in_df."""

    def test_returns_single_value(self) -> None:
        """Возвращает единственное значение столбца."""
        df = _make_io_df([{'label': 'cat'}, {'label': 'cat'}])
        assert cvat.get_single_val_in_df(df, 'label') == 'cat'

    def test_multiple_values_raise(self) -> None:
        """Разные значения столбца нарушают утверждение."""
        df = _make_io_df([{'label': 'cat'}, {'label': 'dog'}])
        with pytest.raises(AssertionError):
            cvat.get_single_val_in_df(df, 'label')

    def test_empty_df_raises(self) -> None:
        """Пустой датафрейм тоже нарушает утверждение."""
        with pytest.raises(AssertionError):
            cvat.get_single_val_in_df(cvat.new_df(), 'label')


class TestSubtask2Xml:
    """Тесты для subtask2xml."""

    def test_tracks_shapes_and_tags(self) -> None:
        """Проверяет все типы фигур, треки и теги."""
        df = _make_io_df(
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

    @pytest.mark.parametrize('track_id', [None, 7])
    def test_empty_points_raises_value_error(self, track_id: int | None) -> None:
        """Пустой контур в фигуре или треке не экспортируется в XML."""
        row: dict[str, object] = {
            'type': 'polygon',
            'label': 'empty_poly',
            'frame': 1,
            'points': [],
        }
        if track_id is not None:
            row['track_id'] = track_id
        df = _make_io_df([row])

        with pytest.raises(ValueError, match='пустой контур'):
            cvat.subtask2xml((df, 'video.mp4', {0: 10, 1: 11}))

    def test_degenerate_polygons_are_padded_to_three_points(self) -> None:
        """Одно- и двухточечные полигоны в треке и фигуре дополняются до трёх."""
        df = _make_io_df(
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

        track_polys = root.find('track').findall('polygon')
        assert [poly.attrib['points'] for poly in track_polys] == [
            '5.000000,6.000000;5.000000,6.000000;5.000000,6.000000',
            '1.000000,2.000000;3.000000,4.000000;3.000000,4.000000',
        ]
        shape_poly = root.findall('image')[0].find('polygon')
        assert shape_poly.attrib['points'] == (
            '7.000000,8.000000;7.000000,8.000000;7.000000,8.000000'
        )
        assert all(
            len(poly.attrib['points'].split(';')) >= 3 for poly in root.iter('polygon')
        )

    def test_none_df_list_files_and_xml_file(self, tmp_path: Path) -> None:
        """df=None работает, список файлов даёт имена по кадру, запись в файл."""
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

    def test_empty_df_and_empty_frames(self) -> None:
        """Пустой df без кадров даёт пустой корневой элемент."""
        root = cvat.subtask2xml((None, 'video.mp4', {}))
        assert root.tag == 'annotations'
        assert list(root) == []

    def test_unknown_type_raises(self) -> None:
        """Неизвестный тип фигуры приводит к ValueError."""
        df = _make_io_df(
            [{'type': 'unknown', 'label': 'x', 'frame': 0, 'points': []}],
        )
        with pytest.raises(ValueError, match='Неизвестный тип сегмента'):
            cvat.subtask2xml((df, 'video.mp4', {0: 0}))


class TestFile2UnlabeledSubtask:
    """Тесты для file2unlabeled_subtask."""

    def test_single_image_file_and_check_frames(self, tmp_path: Path) -> None:
        """Один файл сворачивается в строку, check_frames читает кадр."""
        image = _write_image(tmp_path / 'one.png')

        df, file, true_frames = cvat.file2unlabeled_subtask(
            image,
            check_frames=True,
        )

        assert df is None
        assert file == image
        assert true_frames == {0: 0}

    def test_list_of_images_filters_existing_and_extensions(
        self,
        tmp_path: Path,
    ) -> None:
        """Список фильтруется по существованию и расширениям."""
        img1 = _write_image(tmp_path / 'a.png')
        img2 = _write_image(tmp_path / 'b.png')
        txt = tmp_path / 'note.txt'
        txt.write_text('x', encoding='utf-8')

        df, file, true_frames = cvat.file2unlabeled_subtask(
            [img1, str(tmp_path / 'missing.png'), str(txt), img2],
        )

        assert df is None
        assert file == [img1, img2]
        assert true_frames == {0: 0, 1: 1}

    def test_directory_returns_single_file_if_one_valid(
        self,
        tmp_path: Path,
    ) -> None:
        """Из папки берутся только подходящие файлы, один сворачивается."""
        image = _write_image(tmp_path / 'one.png')
        (tmp_path / 'note.txt').write_text('x', encoding='utf-8')

        df, file, true_frames = cvat.file2unlabeled_subtask(str(tmp_path))

        assert df is None
        assert file == image
        assert true_frames == {0: 0}

    def test_directory_with_broken_image_breaks_on_none(
        self,
        tmp_path: Path,
    ) -> None:
        """Битое изображение читается как None и прерывает подсчёт кадров."""
        broken = tmp_path / 'broken.png'
        broken.write_bytes(b'not an image')

        df, file, true_frames = cvat.file2unlabeled_subtask(
            str(tmp_path),
            check_frames=True,
        )

        assert df is None
        assert file == str(broken)
        assert true_frames == {}

    def test_empty_list_after_filtering(self) -> None:
        """Если после фильтрации ничего не осталось, кадров нет."""
        df, file, true_frames = cvat.file2unlabeled_subtask(['missing.png'])
        assert df is None
        assert file == []
        assert true_frames == {}

    def test_missing_path_raises(self, tmp_path: Path) -> None:
        """Несуществующий путь приводит к FileNotFoundError."""
        missing = str(tmp_path / 'absent.mp4')
        with pytest.raises(FileNotFoundError, match='не найден'):
            cvat.file2unlabeled_subtask(missing)


class TestDir2Files:
    """Тесты для dir2files."""

    def test_groups_videos_and_images_by_directory(self, tmp_path: Path) -> None:
        """Видео идут отдельно, изображения группируются и сортируются."""
        video = tmp_path / 'video.mp4'
        video.write_bytes(b'v')
        (tmp_path / 'root.png').write_bytes(b'i')
        sub1 = tmp_path / 'sub1'
        sub1.mkdir()
        (sub1 / 'b.png').write_bytes(b'i')
        (sub1 / 'a.png').write_bytes(b'i')
        empty_sub = tmp_path / 'empty'
        empty_sub.mkdir()
        (empty_sub / 'note.txt').write_text('x', encoding='utf-8')

        files = cvat.dir2files(str(tmp_path))

        assert str(video) in files
        assert [str(tmp_path / 'root.png')] in files
        assert [str(sub1 / 'a.png'), str(sub1 / 'b.png')] in files
        assert len(files) == 3

    def test_not_a_directory_raises(self, tmp_path: Path) -> None:
        """Несуществующая папка нарушает assert."""
        with pytest.raises(AssertionError):
            cvat.dir2files(str(tmp_path / 'missing'))


class TestDir2UnlabeledTasks:
    """Тесты для dir2unlabeled_tasks."""

    def test_directory_creates_task_per_file_group(self, tmp_path: Path) -> None:
        """Папка разбивается на задачи по каталогам изображений."""
        img1 = _write_image(tmp_path / 'a.png')
        img2 = _write_image(tmp_path / 'b.png')
        sub_dir = tmp_path / 'sub'
        sub_dir.mkdir()
        img3 = _write_image(sub_dir / 'c.png')

        tasks = cvat.dir2unlabeled_tasks(str(tmp_path))

        assert len(tasks) == 2
        subtasks = [task[0] for task in tasks]
        files = [subtask[1] for subtask in subtasks]
        assert [img1, img2] in files
        assert img3 in files
        assert all(subtask[0] is None for subtask in subtasks)
        assert all(len(subtask[2]) >= 1 for subtask in subtasks)

    def test_single_file_and_mpmap_kwargs(self, tmp_path: Path) -> None:
        """Один файл даёт одну задачу, num_procs можно передать явно."""
        image = _write_image(tmp_path / 'one.png')

        tasks = cvat.dir2unlabeled_tasks(
            image,
            num_procs=1,
            desc='test',
        )

        assert len(tasks) == 1
        assert tasks[0][0][1] == image
        assert tasks[0][0][2] == {0: 0}

    def test_sequence_path(self, tmp_path: Path) -> None:
        """Список путей превращается в множество и даёт задачи."""
        img1 = _write_image(tmp_path / 'a.png')
        img2 = _write_image(tmp_path / 'b.png')

        tasks = cvat.dir2unlabeled_tasks([img1, img2])

        assert len(tasks) == 2
        assert {task[0][1] for task in tasks} == {img1, img2}

    def test_missing_path_raises(self, tmp_path: Path) -> None:
        """Несуществующий путь приводит к FileNotFoundError."""
        missing = str(tmp_path / 'missing')
        with pytest.raises(FileNotFoundError, match='не найден'):
            cvat.dir2unlabeled_tasks(missing)


class TestTaskAutoAnnotation:
    """Тесты для task_auto_annottation."""

    def test_processes_frames_labels_and_filters(self, tmp_path: Path) -> None:
        """Авторазметка объединяет кадры, подставляет метку и применяет фильтры."""
        image = _write_image(tmp_path / 'frame.png')
        frame_df = _make_io_df(
            [
                {
                    'label': None,
                    'frame': 0,
                    'true_frame': 0,
                    'type': 'polygon',
                    'points': [1.0, 1.0, 4.0, 1.0, 4.0, 4.0],
                },
            ],
        )
        detector = _FakeImg2Df([None, frame_df])
        task = [(None, image, {0: 0, 1: 5})]
        markers: list[tuple[pd.DataFrame | None, object, dict[int, int]]] = []

        def mark(subtask: tuple) -> tuple:
            """Сохраняет подзадачу и добавляет маркер к списку."""
            markers.append(subtask)
            return subtask

        result = cvat.task_auto_annottation(
            task,
            detector,
            label='cat',
            store_prev_annotation=True,
            postprocess_filters=[mark],
            desc=None,
        )

        assert detector.reset_count == 1
        assert len(detector.received) == 2
        assert all(img.shape == (20, 40, 3) for img in detector.received)
        assert len(result) == 1
        assert len(markers) == 1
        df, file, true_frames = result[0]
        assert df is not None
        assert df['label'].tolist() == ['cat']
        assert df['frame'].tolist() == [1]
        assert df['true_frame'].tolist() == [5]
        assert file == image
        assert true_frames == {0: 0, 1: 5}

    def test_two_subtasks_without_prev_annotation_and_no_reset(
        self,
        tmp_path: Path,
    ) -> None:
        """Две подзадачи дают составной desc, старая разметка отбрасывается."""
        image = _write_image(tmp_path / 'frame.png')
        prev_df = _make_io_df(
            [{'label': 'old', 'frame': 0, 'points': [0.0, 0.0, 1.0, 1.0]}],
        )
        task = [
            (prev_df, image, {0: 0}),
            (prev_df, image, {0: 0}),
        ]

        result = cvat.task_auto_annottation(
            task,
            _constant_detector,
            label=None,
            store_prev_annotation=False,
            desc=None,
        )

        assert len(result) == 2
        for df, file, true_frames in result:
            assert df is not None
            assert df['label'].tolist() == [None]
            assert df['frame'].tolist() == [0]
            assert file == image
            assert true_frames == {0: 0}

    def test_all_none_frames_without_prev_gives_none_df(
        self,
        tmp_path: Path,
    ) -> None:
        """Если детектор ничего не нашёл и старая разметка отброшена, df=None."""
        image = _write_image(tmp_path / 'frame.png')
        detector = _FakeImg2Df([None])

        result = cvat.task_auto_annottation(
            [(None, image, {0: 0})],
            detector,
            store_prev_annotation=False,
        )

        assert result[0][0] is None
        assert result[0][1] == image


class TestTasksAutoAnnotation:
    """Тесты для tasks_auto_annottation."""

    def test_mpmap_and_reset(self, tmp_path: Path) -> None:
        """Обработка списка задач вызывает reset до и после mpmap."""
        image = _write_image(tmp_path / 'frame.png')
        frame_df = _make_io_df(
            [{'label': None, 'frame': 0, 'true_frame': 0, 'points': []}],
        )
        detector = _FakeImg2Df([frame_df, frame_df])
        tasks = [
            [(None, image, {0: 0})],
            [(None, image, {0: 0})],
        ]

        result = cvat.tasks_auto_annottation(
            tasks,
            detector,
            label='x',
            store_prev_annotation=False,
            num_procs=1,
            desc=None,
        )

        assert len(result) == 2
        assert detector.reset_count == 3
        assert all(
            subtask[0]['label'].tolist() == ['x'] for task in result for subtask in task
        )

    def test_without_reset_method(self, tmp_path: Path) -> None:
        """Функция без reset обрабатывается без ошибки."""
        image = _write_image(tmp_path / 'frame.png')
        tasks = [[(None, image, {0: 0})]]

        result = cvat.tasks_auto_annottation(
            tasks,
            _constant_detector,
            num_procs=1,
            desc=None,
        )

        assert len(result) == 1
        assert result[0][0][0]['label'].tolist() == [None]


class TestCvatBackupTaskDir2AutoAnnotationXml:
    """Тесты для cvat_backup_task_dir2auto_annotation_xml."""

    def test_default_xml_file_path(self, tmp_path: Path) -> None:
        """Без xml_file разметка пишется в annotation.xml папки задачи."""
        task_dir = _make_task_dir(tmp_path)

        result = cvat.cvat_backup_task_dir2auto_annotation_xml(
            str(task_dir),
            _constant_detector,
            label='cat',
            store_prev_annotation=False,
        )

        assert len(result) == 1
        xml_file = task_dir / 'annotation.xml'
        assert xml_file.is_file()
        root = ET.parse(xml_file).getroot()  # noqa: S314
        assert root.tag == 'annotations'

    def test_explicit_xml_file(self, tmp_path: Path) -> None:
        """При явном xml_file файл сохраняется по указанному пути."""
        task_dir = _make_task_dir(tmp_path)
        xml_file = tmp_path / 'out' / 'custom.xml'
        xml_file.parent.mkdir()

        result = cvat.cvat_backup_task_dir2auto_annotation_xml(
            str(task_dir),
            _constant_detector,
            label='cat',
            xml_file=str(xml_file),
            store_prev_annotation=True,
            desc='auto',
        )

        assert len(result) == 1
        assert xml_file.is_file()

    def test_multiple_jobs_assertion(self, tmp_path: Path) -> None:
        """Задача с несколькими заданиями нарушает assert len(task) == 1."""
        task_dir = _make_task_dir(tmp_path)
        task_desc_path = task_dir / 'task.json'
        task_desc = json.loads(task_desc_path.read_text(encoding='utf-8'))
        task_desc['jobs'].append({'start_frame': 0, 'stop_frame': 1})
        _write_json(task_desc_path, task_desc)
        annotations_path = task_dir / 'annotations.json'
        annotations = json.loads(annotations_path.read_text(encoding='utf-8'))
        annotations.append(annotations[0])
        _write_json(annotations_path, annotations)

        with pytest.raises(AssertionError):
            cvat.cvat_backup_task_dir2auto_annotation_xml(
                str(task_dir),
                _constant_detector,
            )


class TestCvatBackupDir2AutoAnnotationXmls:
    """Тесты для cvat_backup_dir2auto_annotation_xmls."""

    def test_default_xml_dir_and_non_dir_skipped(self, tmp_path: Path) -> None:
        """Файл в корне бекапа пропускается, xml появляется рядом с папкой."""
        backup_dir = tmp_path / 'backup'
        backup_dir.mkdir()
        _make_task_dir(backup_dir)
        (backup_dir / 'note.txt').write_text('x', encoding='utf-8')

        result = cvat.cvat_backup_dir2auto_annotation_xmls(
            str(backup_dir),
            _constant_detector,
            desc=None,
            num_procs=1,
        )

        assert len(result) == 1
        assert (backup_dir / 'task1.xml').is_file()

    def test_existing_xml_dir_and_desc(self, tmp_path: Path) -> None:
        """Существующая папка xml_dir используется для сохранения файлов."""
        backup_dir = tmp_path / 'backup'
        backup_dir.mkdir()
        _make_task_dir(backup_dir)
        xml_dir = tmp_path / 'xmls'
        xml_dir.mkdir()

        result = cvat.cvat_backup_dir2auto_annotation_xmls(
            str(backup_dir),
            _constant_detector,
            xml_dir=str(xml_dir),
            desc='auto',
            num_procs=1,
        )

        assert len(result) == 1
        assert (xml_dir / 'task1.xml').is_file()

    def test_missing_xml_dir_is_not_created(
        self,
        tmp_path: Path,
    ) -> None:
        """Несуществующая xml_dir не создаётся и запись падает."""
        backup_dir = tmp_path / 'backup'
        backup_dir.mkdir()
        _make_task_dir(backup_dir)
        missing_xml_dir = tmp_path / 'missing_xmls'

        with pytest.raises(FileNotFoundError):
            cvat.cvat_backup_dir2auto_annotation_xmls(
                str(backup_dir),
                _constant_detector,
                xml_dir=str(missing_xml_dir),
                num_procs=1,
            )


class TestDf2Masks:
    """Тесты для df2masks."""

    def test_supported_types_and_saving_memory(self) -> None:
        """Поддерживаемые типы дают маски, saving_memory даёт DelayedInit."""
        df = _make_io_df(
            [
                {
                    'type': 'polygon',
                    'points': [1.0, 1.0, 6.0, 1.0, 6.0, 6.0],
                    'rotation': 0.0,
                    'label': 'poly',
                },
                {
                    'type': 'rectangle',
                    'points': [1.0, 2.0, 5.0, 6.0],
                    'rotation': 0.0,
                    'label': 'box',
                },
                {
                    'type': 'ellipse',
                    'points': [5.0, 5.0, 7.0, 7.0],
                    'rotation': 0.0,
                    'label': 'ellipse',
                },
                {
                    'type': 'tag',
                    'points': [],
                    'rotation': 0.0,
                    'label': 'tag',
                },
            ],
        )

        masks = cvat.df2masks(df, (10, 10))
        delayed = cvat.df2masks(df, (10, 10), saving_memory=True)

        assert len(masks) == 4
        assert all(isinstance(mask, Mask) for mask in masks)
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
        assert isinstance(delayed_mask, Mask)
        assert delayed[1].array[4, 4]
        assert delayed[2].array[5, 5]
        assert not delayed[3].array.any()

    def test_empty_df(self) -> None:
        """Пустой датафрейм даёт пустой список."""
        assert cvat.df2masks(cvat.new_df(), (10, 10)) == []

    def test_unsupported_type_raises(self) -> None:
        """Тип points не поддержан asrectangle в to_Mask_kwargs."""
        df = _make_io_df(
            [{'type': 'points', 'points': [1.0, 2.0, 3.0, 4.0], 'rotation': 0.0}],
        )
        with pytest.raises(ValueError, match='Неизвестный тип сегмента: points'):
            cvat.df2masks(df, (10, 10))


class TestDf2Bboxes:
    """Тесты для df2bboxes."""

    def test_empty_df(self) -> None:
        """Пустой датафрейм возвращает пустой список."""
        assert cvat.df2bboxes(cvat.new_df(), (10, 10)) == []

    def test_non_empty_raises_name_error(self) -> None:
        """Непустой датафрейм падает из-за неопределённой глобальной mask."""
        df = _make_io_df(
            [
                {
                    'type': 'rectangle',
                    'points': [1.0, 2.0, 5.0, 6.0],
                    'rotation': 0.0,
                },
            ],
        )
        with pytest.raises(NameError, match="name 'mask' is not defined"):
            cvat.df2bboxes(df, (10, 10))


class TestDf2Objs:
    """Тесты для df2objs."""

    def test_polygon_and_rectangle(self) -> None:
        """Полигон превращается в Mask, прямоугольник — в BBox."""
        df = _make_io_df(
            [
                {
                    'type': 'polygon',
                    'points': [1.0, 1.0, 6.0, 1.0, 6.0, 6.0],
                    'rotation': 0.0,
                    'label': 'poly',
                },
                {
                    'type': 'rectangle',
                    'points': [1.0, 2.0, 5.0, 6.0],
                    'rotation': 0.0,
                    'label': 'box',
                },
            ],
        )

        objs = cvat.df2objs(df, (10, 10))

        assert len(objs) == 2
        assert isinstance(objs[0], Mask)
        assert objs[0].array[3, 3]
        assert isinstance(objs[1], BBox)
        assert objs[1].xyxy.tolist() == [1.0, 2.0, 5.0, 6.0]
        assert objs[1].imsize == (10, 10)
        assert objs[1].attribs['label'] == 'box'

    def test_empty_df(self) -> None:
        """Пустой датафрейм даёт пустой список."""
        assert cvat.df2objs(cvat.new_df(), (10, 10)) == []

    def test_unsupported_type_raises(self) -> None:
        """Неподдерживаемый тип приводит к TypeError."""
        df = _make_io_df(
            [
                {
                    'type': 'ellipse',
                    'points': [5.0, 5.0, 7.0, 7.0],
                    'rotation': 0.0,
                },
            ],
        )
        with pytest.raises(
            TypeError,
            match='Неподдерживаемый тип объекта: ellipse!',
        ):
            cvat.df2objs(df, (10, 10))


class TestObjs2Df:
    """Тесты для objs2df."""

    def test_mask_and_bbox_concat_and_list(self) -> None:
        """Mask и BBox переводятся в строки датафрейма."""
        array: np.ndarray = np.zeros((10, 10), dtype=bool)
        array[2:7, 2:7] = True
        mask = Mask(array=array, attribs={'label': 'mask_lbl', 'source': 'auto'})
        bbox = BBox(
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

    def test_kwargs_do_not_override_attribs(self) -> None:
        """Attribs объекта перекрывает одноимённые kwargs."""
        bbox = BBox(
            xyxy=[1.0, 2.0, 5.0, 6.0],
            attribs={'label': 'from_attribs'},
        )
        df = cvat.objs2df([bbox], label='from_kwargs')
        assert df['label'].tolist() == ['from_attribs']

    def test_empty_objs(self) -> None:
        """Пустой список даёт None при concat и пустой список без него."""
        assert cvat.objs2df([], concat=True) is None
        assert cvat.objs2df([], concat=False) == []

    def test_unsupported_obj_raises(self) -> None:
        """Объект с attribs, но другого типа приводит к TypeError."""
        with pytest.raises(TypeError, match='Неподдерживаемый тип объекта'):
            cvat.objs2df([_UnsupportedObj()])

    def test_object_without_attribs_raises_attribute_error(self) -> None:
        """Объект без attribs падает ещё до проверки типа."""
        with pytest.raises(AttributeError, match='attribs'):
            cvat.objs2df([object()])


class TestConcatDfs:
    """Тесты для concat_dfs."""

    def test_dataframe_series_none_and_nested(self) -> None:
        """Объединяет DataFrame, Series, None и вложенные коллекции."""
        df1 = _make_io_df([{'track_id': 1, 'frame': 0}])
        df2 = _make_io_df([{'track_id': 2, 'frame': 1}])
        series = pd.Series(df2.iloc[0])

        result = cvat.concat_dfs([None, df1, series, (df2,)])

        assert result is not None
        assert len(result) == 3
        assert result['frame'].tolist() == [0, 1, 1]
        assert list(result.index) == [0, 1, 2]

    def test_empty_and_single(self) -> None:
        """Пустой ввод даёт None, один DataFrame возвращается как есть."""
        assert cvat.concat_dfs([]) is None
        assert cvat.concat_dfs([None]) is None
        df = _make_io_df([{'track_id': 1, 'frame': 0}])
        assert cvat.concat_dfs([df]) is df
        assert cvat.concat_dfs([df], smart=True) is df

    def test_invalid_type_raises(self) -> None:
        """Неожиданный тип элемента приводит к ValueError."""
        with pytest.raises(ValueError, match='неожиданный тип данных'):
            cvat.concat_dfs(['bad'])

    def test_smart_makes_track_ids_unique(self) -> None:
        """smart-режим перенумеровывает пересекающиеся track_id."""
        df1 = _make_io_df(
            [
                {'track_id': 0, 'frame': 0, 'label': 'a'},
                {'track_id': 1, 'frame': 1, 'label': 'b'},
            ],
        )
        df2 = _make_io_df(
            [
                {'track_id': 0, 'frame': 0, 'label': 'c'},
                {'track_id': 1, 'frame': 1, 'label': 'd'},
                {'track_id': 2, 'frame': 2, 'label': 'e'},
            ],
        )
        original_tracks = df2['track_id'].tolist()

        result = cvat.concat_dfs([df1, df2], smart=True)

        assert result is not None
        first_tracks = set(result.loc[result['label'].isin(['a', 'b']), 'track_id'])
        second_tracks = set(
            result.loc[result['label'].isin(['c', 'd', 'e']), 'track_id'],
        )
        assert first_tracks == {0, 1}
        assert second_tracks == {2, 3, 4}
        assert first_tracks.isdisjoint(second_tracks)
        assert df2['track_id'].tolist() == original_tracks

    def test_smart_ignores_none_tracks_and_no_intersection(self) -> None:
        """smart-режим не трогает None и непересекающиеся треки."""
        df1 = _make_io_df(
            [
                {'track_id': None, 'frame': 0},
                {'track_id': 5, 'frame': 1},
            ],
        )
        df2 = _make_io_df([{'track_id': 6, 'frame': 2}])

        result = cvat.concat_dfs([df1, df2], smart=True)

        assert result is not None
        assert result['track_id'].tolist() == [None, 5, 6]


class TestAutofixDf:
    """Тесты для autofix_df."""

    def test_none(self) -> None:
        """None возвращается без изменений."""
        assert cvat.autofix_df(None) is None

    def test_fixes_most_common_label(self) -> None:
        """В треке выбирается самая частая метка, None-треки пропускаются."""
        df = _make_io_df(
            [
                {'track_id': 1, 'label': 'cat', 'frame': 0},
                {'track_id': 1, 'label': 'dog', 'frame': 1},
                {'track_id': 1, 'label': 'cat', 'frame': 2},
                {'track_id': 2, 'label': 'bird', 'frame': 0},
                {'track_id': None, 'label': 'a', 'frame': 0},
                {'track_id': None, 'label': 'b', 'frame': 1},
            ],
        )
        original_labels = df['label'].tolist()

        fixed = cvat.autofix_df(df)

        assert fixed is not None
        assert fixed is not df
        assert fixed['label'].tolist() == ['cat', 'cat', 'cat', 'bird', 'a', 'b']
        assert df['label'].tolist() == original_labels


class TestHideSkippedObjectsInDf:
    """Тесты для hide_skipped_objects_in_df."""

    def test_adds_hidden_rows_and_sorts(self) -> None:
        """Вставляет outside=True в кадр после пропуска и сортирует."""
        df = _make_io_df(
            [
                {'track_id': 1, 'frame': 0, 'true_frame': 10, 'outside': False},
                {'track_id': 1, 'frame': 1, 'true_frame': 11, 'outside': False},
                {'track_id': 1, 'frame': 3, 'true_frame': 13, 'outside': False},
                {'track_id': 2, 'frame': 4, 'true_frame': 14, 'outside': False},
                {'track_id': None, 'frame': 0, 'true_frame': 10, 'outside': False},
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

    def test_empty_df_and_none(self) -> None:
        """None и пустой датафрейм обрабатываются корректно."""
        assert cvat.hide_skipped_objects_in_df(None, {0: 0}) is None
        empty = cvat.new_df()
        result = cvat.hide_skipped_objects_in_df(empty, {0: 0})
        assert result is not None
        assert len(result) == 0

    def test_visible_required(self) -> None:
        """Строка с outside=True нарушает assert."""
        df = _make_io_df(
            [
                {
                    'track_id': 1,
                    'frame': 0,
                    'true_frame': 0,
                    'outside': True,
                },
            ],
        )
        with pytest.raises(AssertionError):
            cvat.hide_skipped_objects_in_df(df, {0: 0, 1: 1})


class TestSubtaskWrappers:
    """Тесты для autofix_subtask и hide_skipped_objects_in_subtask."""

    def test_autofix_subtask(self) -> None:
        """Обёртка применяет autofix_df и сохраняет file/true_frames."""
        df = _make_io_df(
            [
                {'track_id': 1, 'label': 'a', 'frame': 0},
                {'track_id': 1, 'label': 'a', 'frame': 1},
            ],
        )
        true_frames = {0: 0, 1: 1}
        subtask = (df, 'file.mp4', true_frames)

        new_df, file, frames = cvat.autofix_subtask(subtask)

        assert new_df is not None
        assert new_df['label'].tolist() == ['a', 'a']
        assert file == 'file.mp4'
        assert frames is true_frames

    def test_hide_skipped_objects_in_subtask(self) -> None:
        """Обёртка применяет hide_skipped_objects_in_df к подзадаче."""
        df = _make_io_df(
            [
                {
                    'track_id': 1,
                    'frame': 0,
                    'true_frame': 0,
                    'outside': False,
                },
                {
                    'track_id': 1,
                    'frame': 2,
                    'true_frame': 2,
                    'outside': False,
                },
            ],
        )
        true_frames = {0: 0, 1: 1, 2: 2}
        subtask = (df, 'file.mp4', true_frames)

        new_df, file, frames = cvat.hide_skipped_objects_in_subtask(subtask)

        assert new_df is not None
        assert new_df['frame'].tolist() == [0, 1, 2]
        assert new_df['outside'].tolist() == [False, True, False]
        assert file == 'file.mp4'
        assert frames is true_frames


class TestSplitDfByVisibility:
    """Тесты для split_df_by_visibility."""

    def test_splits_visible_and_invisible(self) -> None:
        """Строки делятся по outside, пустые части заменяются new_df."""
        df = _make_io_df(
            [
                {'track_id': 1, 'frame': 0, 'outside': False},
                {'track_id': 1, 'frame': 1, 'outside': True},
                {'track_id': None, 'frame': 2, 'outside': False},
                {'track_id': 1, 'frame': 3, 'outside': True},
            ],
        )

        visible, invisible = cvat.split_df_by_visibility(df)

        assert visible['frame'].tolist() == [0, 2]
        assert invisible['frame'].tolist() == [1, 3]
        assert visible['outside'].tolist() == [False, False]
        assert invisible['outside'].tolist() == [True, True]

    def test_empty_df_returns_two_empty_dfs(self) -> None:
        """Пустой датафрейм даёт два новых пустых датафрейма."""
        visible, invisible = cvat.split_df_by_visibility(cvat.new_df())
        assert visible.empty
        assert invisible.empty
        assert list(visible.columns) == list(cvat.df_columns_type)
        assert list(invisible.columns) == list(cvat.df_columns_type)

    def test_only_visible_returns_empty_invisible(self) -> None:
        """Если скрытых нет, invisible_df заменяется пустым датафреймом."""
        df = _make_io_df([{'track_id': 1, 'frame': 0, 'outside': False}])
        visible, invisible = cvat.split_df_by_visibility(df)
        assert visible['frame'].tolist() == [0]
        assert invisible.empty


class TestSplitDfToTagsShapesAndTracks:
    """Тесты для split_df_to_tags_shapes_and_tracks."""

    def test_separate_tracks(self) -> None:
        """Теги, формы и треки разделяются, треки — по отдельности."""
        df = _make_io_df(
            [
                {'type': 'tag', 'track_id': None, 'label': 'tag'},
                {'type': 'rectangle', 'track_id': None, 'label': 'shape'},
                {'type': 'polygon', 'track_id': 1, 'label': 'track1'},
                {'type': 'polygon', 'track_id': 2, 'label': 'track2'},
            ],
        )

        tags, shapes, *tracks = cvat.split_df_to_tags_shapes_and_tracks(df)

        assert tags['label'].tolist() == ['tag']
        assert shapes['label'].tolist() == ['shape']
        assert len(tracks) == 2
        assert tracks[0]['label'].tolist() == ['track1']
        assert tracks[1]['label'].tolist() == ['track2']

    def test_combined_tracks(self) -> None:
        """При separate_tracks=False все треки попадают в один датафрейм."""
        df = _make_io_df(
            [
                {'type': 'tag', 'track_id': None, 'label': 'tag'},
                {'type': 'rectangle', 'track_id': None, 'label': 'shape'},
                {'type': 'polygon', 'track_id': 1, 'label': 'track1'},
                {'type': 'polygon', 'track_id': 2, 'label': 'track2'},
            ],
        )

        tags, shapes, tracks = cvat.split_df_to_tags_shapes_and_tracks(
            df,
            separate_tracks=False,
        )

        assert tags['label'].tolist() == ['tag']
        assert shapes['label'].tolist() == ['shape']
        assert tracks['label'].tolist() == ['track1', 'track2']


class TestApplyMaskProcessing2Df:
    """Тесты для apply_mask_processing2df."""

    def test_single_frame_list_of_processors(self) -> None:
        """Один кадр обрабатывается цепочкой фильтров и векторизуется."""
        df = _make_io_df(
            [
                {
                    'frame': 0,
                    'type': 'polygon',
                    'points': [2.0, 2.0, 8.0, 2.0, 8.0, 8.0, 2.0, 8.0],
                    'rotation': 0.0,
                    'label': 'a',
                },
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

    def test_single_frame_callable_and_empty_mask(self) -> None:
        """Одиночный фильтр может обнулить маску, points становится None."""
        df = _make_io_df(
            [
                {
                    'frame': 0,
                    'type': 'polygon',
                    'points': [2.0, 2.0, 8.0, 2.0, 8.0, 8.0, 2.0, 8.0],
                    'rotation': 0.0,
                    'label': 'a',
                },
            ],
        )

        result = cvat.apply_mask_processing2df(df, (10, 10), _clear_masks)

        assert result['points'].iloc[0] is None

    def test_bool_mask_identity_is_supported(self) -> None:
        """bool-маска из df2masks обрабатывается cv2.findContours."""
        df = _make_io_df(
            [
                {
                    'frame': 0,
                    'type': 'polygon',
                    'points': [2.0, 2.0, 8.0, 2.0, 8.0, 8.0, 2.0, 8.0],
                    'rotation': 0.0,
                    'label': 'a',
                },
            ],
        )

        result = cvat.apply_mask_processing2df(df, (10, 10), _identity_masks)

        assert result is df
        points = result['points'].iloc[0]
        assert isinstance(points, np.ndarray)
        assert points.size >= 6

    def test_changed_mask_count_raises(self) -> None:
        """Фильтр, меняющий число масок, приводит к ValueError."""
        df = _make_io_df(
            [
                {
                    'frame': 0,
                    'type': 'polygon',
                    'points': [2.0, 2.0, 8.0, 2.0, 8.0, 8.0, 2.0, 8.0],
                    'rotation': 0.0,
                },
                {
                    'frame': 0,
                    'type': 'polygon',
                    'points': [1.0, 1.0, 4.0, 1.0, 4.0, 4.0],
                    'rotation': 0.0,
                },
            ],
        )

        with pytest.raises(
            ValueError,
            match='Фильтрация изменила число масок на 0-м кадре!',
        ):
            cvat.apply_mask_processing2df(df, (10, 10), _drop_one_mask)

    def test_multiple_frames_use_mpmap(self) -> None:
        """Несколько кадров обрабатываются покадрово и склеиваются."""
        df = _make_io_df(
            [
                {
                    'frame': 0,
                    'type': 'polygon',
                    'points': [2.0, 2.0, 8.0, 2.0, 8.0, 8.0, 2.0, 8.0],
                    'rotation': 0.0,
                },
                {
                    'frame': 1,
                    'type': 'rectangle',
                    'points': [1.0, 1.0, 5.0, 5.0],
                    'rotation': 0.0,
                },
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

    def test_empty_df_returns_same_object(self) -> None:
        """Пустой датафрейм возвращается без изменений."""
        df = cvat.new_df()
        assert cvat.apply_mask_processing2df(df, (10, 10), _identity_masks) is df


class TestDf2Img:
    """Тесты для df2img."""

    def test_creates_img_when_none(self) -> None:
        """Без img создаётся чёрное изображение и заливается контур."""
        df = _make_io_df(
            [
                {
                    'label': 'cat',
                    'type': 'polygon',
                    'points': [2.0, 2.0, 8.0, 2.0, 8.0, 8.0, 2.0, 8.0],
                    'rotation': 0.0,
                },
            ],
        )
        label2color = {'cat': (10, 20, 30)}

        img = cvat.df2img(df, label2color, (10, 10))

        assert img.shape == (10, 10, 3)
        assert img.dtype == np.uint8
        assert img[5, 5].tolist() == [10, 20, 30]
        assert img[0, 0].tolist() == [0, 0, 0]

    def test_uses_passed_img_and_returns_copy(self) -> None:
        """Переданный img не мутируется, результат — копия с отрисовкой."""
        df = _make_io_df(
            [
                {
                    'label': 'box',
                    'type': 'rectangle',
                    'points': [2.0, 2.0, 8.0, 8.0],
                    'rotation': 0.0,
                },
            ],
        )
        base: np.ndarray = np.zeros((10, 10, 3), dtype=np.uint8)

        result = cvat.df2img(df, {'box': (1, 2, 3)}, (10, 10), img=base)

        assert not base.any()
        assert result is not base
        assert result[2, 5].tolist() == [1, 2, 3]

    def test_empty_df_returns_img(self) -> None:
        """Для пустого df возвращается переданный или созданный img."""
        base: np.ndarray = np.ones((4, 5, 3), dtype=np.uint8)
        assert cvat.df2img(cvat.new_df(), {}, (4, 5), img=base) is base
        created = cvat.df2img(cvat.new_df(), {}, (4, 5))
        assert created.shape == (4, 5, 3)
        assert not created.any()


# shapes_tasks:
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
        _tb: TracebackType | None,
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


def _task_with_frames(frames_count: int) -> list[tuple[object, object, dict[int, int]]]:
    """Создаёт задачу из одной подзадачи с заданным числом кадров."""
    true_frames = {index: index for index in range(frames_count)}
    return [(None, None, true_frames)]


class TestSubtaskShapes2Tracks:
    """Тесты для функции subtask_shapes2tracks."""

    def test_raises_typeerror_because_get_column_ind_arity(self) -> None:
        """Исходная версия падает на вызове get_column_ind с одним аргументом."""
        df = _make_shapes_df([_row(None, 'car', 0, 10)])
        subtask = (df, 'video.mp4', {0: 10})
        with pytest.raises(TypeError, match='get_column_ind'):
            cvat.subtask_shapes2tracks(subtask)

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


class TestBidirectionalSubtaskShapes2Tracks:
    """Тесты для функции bidirectional_subtask_shapes2tracks."""

    def test_raises_without_key_frame(self) -> None:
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

    def test_raises_with_several_key_frames(self) -> None:
        """При нескольких ключевых кадрах срабатывает assert."""
        df = _make_shapes_df(
            [
                _row(None, 'car', 0, 10),
                _row(None, 'bus', 1, 11),
            ],
        )
        with pytest.raises(AssertionError):
            cvat.bidirectional_subtask_shapes2tracks(
                (df, 'video.mp4', {0: 10, 1: 11}),
            )

    def test_key_frame_first_delegates_without_filtering(self) -> None:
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

    def test_tracks_in_both_directions_from_middle_key_frame(self) -> None:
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

    def test_key_frame_last_and_nonempty_desc(self) -> None:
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


class TestTasks2TrainValTestOther:
    """Тесты для функции tasks2_train_val_test_other."""

    @staticmethod
    def _write_task_dir(base: Path, name: str, subset: str) -> Path:
        """Создаёт папку задачи с файлом task.json."""
        task_dir = base / name
        task_dir.mkdir(parents=True, exist_ok=True)
        task_desc = {'subset': subset, 'name': name}
        (task_dir / 'task.json').write_text(
            json.dumps(task_desc, ensure_ascii=False),
            encoding='utf-8',
        )
        return task_dir

    def test_splits_tasks_and_collects_other_subsets(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Раскладывает задачи по сабсетам и печатает неоднозначные."""
        train_dir = self._write_task_dir(tmp_path, 'train_task', 'Train')
        val_dir = self._write_task_dir(tmp_path, 'val_task', 'Validation')
        test_dir = self._write_task_dir(tmp_path, 'test_task', 'TEST')
        other1_dir = self._write_task_dir(tmp_path, 'other1', 'custom')
        other2_dir = self._write_task_dir(tmp_path, 'other2', 'custom')
        misc_dir = self._write_task_dir(tmp_path, 'misc', 'misc')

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

    def test_raises_when_subtasks_are_in_different_dirs(self) -> None:
        """Подзадачи из разных папок нарушают единственность task_dir."""
        task = [
            _subtask('/data/one/images/a.jpg'),
            _subtask('/data/two/images/b.jpg'),
        ]
        with pytest.raises(AssertionError):
            cvat.tasks2_train_val_test_other([task])

    def test_raises_for_path_without_string_files(self) -> None:
        """Path вместо str не попадает в task_dirs и ломает assert."""
        task = [_subtask(Path('/data/one/images/a.jpg'))]
        with pytest.raises(AssertionError):
            cvat.tasks2_train_val_test_other([task])

    def test_raises_when_task_json_missing(self, tmp_path: Path) -> None:
        """Отсутствие task.json приводит к FileNotFoundError."""
        task_dir = tmp_path / 'missing'
        task = [_subtask(str(task_dir / 'images' / 'a.jpg'))]
        with pytest.raises(FileNotFoundError):
            cvat.tasks2_train_val_test_other([task])


class TestFlatTasks:
    """Тесты для функции flat_tasks."""

    def test_groups_subtasks_by_file(self) -> None:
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

    def test_empty_tasks_and_empty_task(self) -> None:
        """Пустой список задач и пустая задача дают пустой результат."""
        assert cvat.flat_tasks([]) == []
        sub: tuple[object, str, dict[str, int]] = (object(), '/v/a.jpg', {})
        assert cvat.flat_tasks([[], [sub]]) == [[sub]]


class TestSortTasksByLen:
    """Тесты для функции sort_tasks_by_len."""

    def test_sorts_tasks_and_extra_lists_descending(self) -> None:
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

    def test_empty_tasks_with_extra_args(self) -> None:
        """На пустом списке задач возвращаются пустые списки аргументов."""
        result = cvat.sort_tasks_by_len([], ['x'], [1])
        assert result == ([], [], [], [])


class TestDropBboxLabledCvatTasks:
    """Тесты для функции drop_bbox_labled_cvat_tasks."""

    def test_filters_bbox_tasks_and_skips_empty(self) -> None:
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

    def test_empty_tasks_list(self) -> None:
        """Пустой список задач возвращает пустой список."""
        assert cvat.drop_bbox_labled_cvat_tasks([]) == []


# tiles_preview:
def _make_tiles_df(*rows: dict[str, object]) -> pd.DataFrame:
    """Создаёт датафрейм разметки из строк с параметрами по умолчанию."""
    df = cvat.new_df()
    for row in rows:
        df = cvat.add_row2df(df, **row)
    return df.reset_index(drop=True)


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

    def fake_interp(df: pd.DataFrame, true_frames: dict[int, int]) -> pd.DataFrame:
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


class TestCropDfLabels:
    """Тесты для функции crop_df_labels."""

    def test_clips_and_converts_shapes_to_rectangles(self) -> None:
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

    def test_area_part_threshold_and_boundary(self) -> None:
        """Порог отсекает долю меньше area_part_th, равенство сохраняется."""
        df = _make_tiles_df(
            {'label': 'r', 'type': 'rectangle', 'points': [0, 0, 10, 10]},
        )

        assert cvat.crop_df_labels(df, [2, 2, 8, 8], 0.5).empty
        kept = cvat.crop_df_labels(df, [0, 0, 5, 10], 0.5)
        assert len(kept) == 1
        np.testing.assert_array_equal(kept.iloc[0]['points'], [0, 0, 5, 10])
        assert cvat.crop_df_labels(df, [0, 0, 5, 10], 0.5001).empty

    def test_no_intersection_zero_area_and_empty_df(self) -> None:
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
    def test_unsupported_shape_types_raise(
        self,
        row: dict[str, object],
        match: str,
    ) -> None:
        """Типы points и tag не поддерживаются asrectangle и дают ValueError."""
        df = _make_tiles_df(row)

        with pytest.raises(ValueError, match=match):
            cvat.crop_df_labels(df, [0, 0, 5, 5], 0.0)


class TestSplitImageAndLabels2Tiles:
    """Тесты для функции split_image_and_labels2tiles."""

    def test_small_image_returns_single_cropped_tile(self) -> None:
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

    def test_large_image_both_axes_multiple_tiles(self) -> None:
        """Большое изображение режется на 4 пересекающихся тайла 6x6."""
        image: np.ndarray = np.arange(10 * 10 * 3, dtype=np.uint8).reshape((10, 10, 3))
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
        for (_, tile_image), (y0, y1, x0, x1) in zip(tiles, bounds, strict=True):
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

    def test_large_image_one_axis_smaller(self) -> None:
        """Если ось меньше max_im_size, шаг по ней равен нулю."""
        image: np.ndarray = np.arange(5 * 10 * 3, dtype=np.uint8).reshape((5, 10, 3))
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


class TestFillNaInTrackId:
    """Тесты для функции fill_na_in_track_id."""

    def test_no_missing_returns_copy_unchanged(self) -> None:
        """Без пропусков возвращается копия исходного df без изменений."""
        df = _make_tiles_df(
            {'label': 'a', 'track_id': 1},
            {'label': 'b', 'track_id': 2},
        )

        result = cvat.fill_na_in_track_id(df)

        assert result is not df
        pd.testing.assert_frame_equal(result, df)
        assert cvat.fill_na_in_track_id(cvat.new_df()).empty

    def test_all_missing_fills_sequential(self) -> None:
        """Если пропущены все track_id, они нумеруются с нуля подряд."""
        df = _make_tiles_df({'label': 'a'}, {'label': 'b'}, {'label': 'c'})

        result = cvat.fill_na_in_track_id(df)

        assert result['track_id'].tolist() == [0, 1, 2]
        assert df['track_id'].tolist() == [None, None, None]

    def test_mixed_missing_starts_from_existing_max_with_duplicate(self) -> None:
        """При смешанных значениях нумерация начинается с max, давая дубль."""
        df = _make_tiles_df(
            {'label': 'a', 'track_id': 0},
            {'label': 'b'},
            {'label': 'c', 'track_id': 2},
        )

        result = cvat.fill_na_in_track_id(df)

        assert result['track_id'].tolist() == [0, 2, 2]
        assert df['track_id'].tolist() == [0, None, 2]

    def test_mixed_float_track_id_raises_type_error(self) -> None:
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


class TestFillNaInTrackIdInAllTasks:
    """Тесты для функции fill_na_in_track_id_in_all_tasks."""

    def test_fills_all_subtasks_and_preserves_structure(self) -> None:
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


class TestSortTasks:
    """Тесты для функции sort_tasks."""

    def test_sorts_by_first_file_str_list_and_tuple(self) -> None:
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


class TestImgOrSize2ImgAndSize:
    """Тесты для функции img_or_size2img_and_size."""

    def test_size_two_returns_zero_image_and_size_array(self) -> None:
        """Размер из 2 чисел создаёт пустое 2D-изображение."""
        img, imsize = cvat.img_or_size2img_and_size((4, 5))

        assert img.shape == (4, 5)
        assert img.dtype == np.uint8
        assert not img.any()
        assert isinstance(imsize, np.ndarray)
        np.testing.assert_array_equal(imsize, [4, 5])

    def test_size_three_returns_zero_image_and_size_array(self) -> None:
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
    def test_image_array_preserved_and_imsize_is_shape(
        self,
        shape: tuple[int, ...],
        expected_imsize: tuple[int, ...],
    ) -> None:
        """Готовое изображение возвращается копией, imsize равен его форме."""
        image: np.ndarray = np.arange(int(np.prod(shape)), dtype=np.uint8).reshape(
            shape,
        )

        img, imsize = cvat.img_or_size2img_and_size(image)

        np.testing.assert_array_equal(img, image)
        assert imsize == expected_imsize
        assert isinstance(imsize, tuple)

    def test_small_2d_image_misread_as_size_raises(self) -> None:
        """Изображение формы (1, 2) трактуется как размер и падает в zeros."""
        image: np.ndarray = np.array([[10, 20]], dtype=np.uint8)

        with pytest.raises(
            TypeError,
            match='only integer scalar arrays can be converted',
        ):
            cvat.img_or_size2img_and_size(image)


class TestDrawDfFrame:
    """Тесты для функции draw_df_frame."""

    def test_draws_all_shapes_and_skips_outside(self) -> None:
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
    def test_auto_color_for_different_image_shapes(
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

    def test_empty_df_returns_image_unchanged(self) -> None:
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

    def test_default_thickness_none_raises_for_polygon(self) -> None:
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

    def test_missing_label_in_color_dict_raises_key_error(self) -> None:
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


class TestErgonomicDrawDfFrame:
    """Тесты для функции ergonomic_draw_df_frame."""

    def test_color_image_with_all_shapes_and_color_dict(self) -> None:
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
    def test_grayscale_image_with_alpha(self, alpha: float) -> None:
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

    def test_empty_df_returns_same_pixels(self) -> None:
        """Пустой датафрейм возвращает изображение с теми же пикселями."""
        img: np.ndarray = np.full((12, 12, 3), 50, dtype=np.uint8)

        result = cvat.ergonomic_draw_df_frame(cvat.new_df(), img)

        assert result.shape == img.shape
        assert result.dtype == img.dtype
        np.testing.assert_array_equal(result, img)


class TestSubtask2Preview:
    """Тесты для функции subtask2preview."""

    def test_avi_no_recompress_generates_colors_and_frames(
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

    def test_mp4_forces_recompress_and_resets_postprocessor(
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

    def test_df_none_uppercase_avi_and_plain_postprocessor(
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

    def test_path_out_file_with_recompress_raises_type_error(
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


class TestTasks2Preview:
    """Тесты для функции tasks2preview."""

    def test_combines_tasks_and_writes_concat_list(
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

    def test_empty_tasks(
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

    def test_multiple_subtasks_in_one_task_raises_index_error(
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
