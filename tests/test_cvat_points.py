"""Тесты cvat.py: датафреймы разметки, контуры и метки CVAT.

Покрывают первую половину модуля: создание и преобразование строк
разметки, классы Triangle и CVATPoints, метки CVATLabel(SVG) и
конвертацию объектов cv_utils в датафрейм и обратно.
"""

from __future__ import annotations

import json
import warnings
from collections import defaultdict
from typing import TYPE_CHECKING, Any

# Тесты намеренно обращаются к приватным методам и используют заглушки с
# динамическими аргументами.
# ruff: noqa: ANN401
import cv2
import numpy as np
import pandas as pd
import pytest

import cvat
from cv_utils import BBox, Mask
from cvat import (
    CVATLabel,
    CVATLabels,
    CVATLabelSVG,
    CVATLabelSVGElement,
    CVATPoints,
    Triangle,
    add_row2df,
    apply_func2df_columns,
    check_df,
    concat_dfs,
    df2annotations,
    df2bboxes,
    df2masks,
    df2objs,
    df_list2tuple,
    df_load,
    df_save,
    df_tuple2list,
    get_column_ind,
    list2tuple,
    new_df,
    obj2dfrow,
    objs2df,
    row2df,
    shape2df,
    split_df_by_visibility,
    tag2df,
    tuple2list,
    update_row,
)

if TYPE_CHECKING:
    from pathlib import Path

SQUARE = [1.0, 1.0, 5.0, 1.0, 5.0, 5.0, 1.0, 5.0]
IMSIZE = (10, 20)  # height, width


def make_points(
    points: Any = SQUARE,
    type_: Any = 'polygon',
    **kwargs: Any,
) -> CVATPoints:
    """Создаёт контур с заданными точками и параметрами."""
    return CVATPoints(points, type_, **kwargs)


def rectangle(xyxy: Any = (1, 2, 5, 6), **kwargs: Any) -> CVATPoints:
    """Создаёт прямоугольный контур."""
    return CVATPoints(list(xyxy), 'rectangle', **kwargs)


def filled_mask(shape: Any = (20, 20), boxes: Any = ()) -> np.ndarray:
    """Возвращает uint8-маску с залитыми прямоугольниками."""
    mask: np.ndarray = np.zeros(shape, np.uint8)
    for x0, y0, x1, y1 in boxes:
        mask[y0:y1, x0:x1] = 255
    return mask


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


# ---------------------------------------------------------------------------
# Датафреймы разметки
# ---------------------------------------------------------------------------


class TestDataFrameBasics:
    """Создание строк и датафреймов разметки."""

    def test_get_column_ind(self) -> None:
        """Номер столбца находится по имени, отсутствующий даёт IndexError."""
        df = new_df()
        assert get_column_ind(df, 'label') == list(df.columns).index('label')
        assert get_column_ind(df, 'points') == list(df.columns).index('points')
        with pytest.raises(IndexError):
            get_column_ind(df, 'missing')

    def test_new_df_columns_and_types(self) -> None:
        """Новый датафрейм пуст и содержит все типизированные столбцы."""
        df = new_df()
        assert len(df) == 0
        assert list(df.columns) == list(cvat.df_columns_type)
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
        assert {name: str(dtype) for name, dtype in df.dtypes.items()} == (
            expected_dtypes
        )

    def test_update_row_returns_copy_by_default(self) -> None:
        """Без inplace меняется копия, исходная строка остаётся старой."""
        row = add_row2df(label='a', frame=1).iloc[0]
        updated = update_row(row, label='b', frame=2)
        assert updated['label'] == 'b'
        assert updated['frame'] == 2
        assert row['label'] == 'a'
        assert row['frame'] == 1

    def test_update_row_inplace_changes_row(self) -> None:
        """С inplace=True изменяется переданная строка."""
        row = add_row2df(label='a').iloc[0]
        result = update_row(row, label='b', inplace=True)
        assert result is row
        assert row['label'] == 'b'

    def test_update_row_unknown_keys_go_to_attribs(self) -> None:
        """Неизвестные поля попадают в словарь attribs."""
        row = add_row2df(label='a').iloc[0]
        updated = update_row(row, note='x', score=2)
        assert updated['attribs'] == {'note': 'x', 'score': 2}

        custom_row = pd.Series({'label': 'old', 'custom': 1})
        custom_updated = update_row(
            custom_row,
            label='new',
            custom=2,
            new_field=3,
        )
        assert custom_updated['label'] == 'new'
        assert custom_updated['custom'] == 2
        assert custom_updated['attribs'] == {'new_field': 3}

    def test_update_row_overwrites_existing_attribs(self) -> None:
        """Старые attribs теряются при обновлении строки."""
        row = add_row2df(label='a').iloc[0]
        row['attribs'] = {'old': 1}
        updated = update_row(row, new='y')
        assert updated['attribs'] == {'new': 'y'}

        explicit_row = pd.Series(cvat.df_default_vals)
        explicit_row['attribs'] = {'old': 1}
        explicit = update_row(explicit_row, attribs={'new': 2})
        assert explicit['attribs'] == {}
        assert explicit_row['attribs'] == {'old': 1}

    def test_row2df(self) -> None:
        """Строка датафрейма превращается в однострочный типизированный датафрейм."""
        row = pd.Series(cvat.df_default_vals)
        df = row2df(row)
        assert len(df) == 1
        assert df['frame'].dtype == np.dtype('int64')
        assert df.loc[0, 'type'] == 'polygon'

        bad_row = pd.Series(cvat.df_default_vals)
        bad_row['frame'] = 'bad'
        with pytest.raises(ValueError, match='invalid literal'):
            row2df(bad_row)

    def test_add_row2df_defaults(self) -> None:
        """Незаданные поля берутся из значений по умолчанию."""
        df = add_row2df(
            label='car',
            mutable_attributes=['m'],
            extra='v',
        )
        record = df.iloc[0]
        assert record['label'] == 'car'
        assert record['type'] == 'polygon'
        assert record['frame'] == 0
        assert record['true_frame'] == 0
        assert record['z_order'] == 0
        assert record['source'] == 'manual'
        assert record['outside'] is np.False_
        assert record['points'] == []
        assert record['mutable_attributes'] == ['m']
        assert record['attribs'] == {'extra': 'v'}

    def test_add_row2df_appends_to_dataframe(self) -> None:
        """При передаче датафрейма строка добавляется в конец."""
        df = add_row2df(label='a')
        df = add_row2df(df, label='b', frame=3)
        assert len(df) == 2
        assert df['label'].tolist() == ['a', 'b']
        assert df['frame'].tolist() == [0, 3]

    def test_add_row2df_attribs_kwarg_is_lost(self) -> None:
        """Баг: явный attribs= стирается пустым словарём."""
        df = add_row2df(label='a', attribs={'note': 'x'})
        assert df.loc[0, 'attribs'] == {}

    def test_disable_setting_with_copy_warning_restores_option(self) -> None:
        """Контекст отключает предупреждение и восстанавливает его после ошибки."""
        old = pd.options.mode.chained_assignment
        try:
            pd.options.mode.chained_assignment = 'warn'
            with cvat.DisableSettingWithCopyWarning() as ctx:
                assert pd.options.mode.chained_assignment is None
                assert isinstance(ctx, cvat.DisableSettingWithCopyWarning)
            assert pd.options.mode.chained_assignment == 'warn'

            msg = 'boom'
            with (
                pytest.raises(RuntimeError, match='boom'),
                cvat.DisableSettingWithCopyWarning(),
            ):
                raise RuntimeError(msg)
            assert pd.options.mode.chained_assignment == 'warn'
        finally:
            pd.options.mode.chained_assignment = old

    def test_tag2df(self) -> None:
        """Тег превращается в строку с типом tag и переданными полями."""
        df = tag2df(
            {
                'frame': 2,
                'label': 'scene',
                'group': 3,
                'source': 'auto',
                'attributes': ['x'],
                'mutable_attributes': ['y'],
                'extra': 'v',
            },
        )
        record = df.iloc[0]
        assert record['type'] == 'tag'
        assert record['frame'] == 2
        assert record['label'] == 'scene'
        assert record['group'] == 3
        assert record['source'] == 'auto'
        assert record['attributes'] == ['x']
        assert record['mutable_attributes'] == ['y']
        assert record['attribs'] == {'extra': 'v'}
        with pytest.raises(TypeError, match='multiple values'):
            tag2df({'type': 'shape'})

    def test_shape2df_basic(self) -> None:
        """Форма без родителя получает значения по умолчанию."""
        df = shape2df({'label': 'a', 'frame': 1, 'rotation': 2.0})
        record = df.iloc[0]
        assert record['label'] == 'a'
        assert record['frame'] == 1
        assert record['rotation'] == 2.0
        assert record['track_id'] is None

    def test_shape2df_parent_fallback(self) -> None:
        """Недостающие поля берутся из родительского словаря."""
        df = shape2df(
            {'label': 'a'},
            {
                'frame': 5,
                'true_frame': 9,
                'source': 'auto',
                'group': 2,
                'elements': ['e'],
                'z_order': 5,
                'attributes': ['pa'],
                'mutable_attributes': ['pm'],
                'points': [1, 2],
            },
        )
        record = df.iloc[0]
        assert record['frame'] == 5
        assert record['source'] == 'auto'
        assert record['group'] == 2
        assert record['elements'] == ['e']
        assert record['z_order'] == 5
        assert record['attributes'] == ['pa']
        assert record['mutable_attributes'] == ['pm']
        assert record['points'] == [1, 2]
        assert not record['occluded']
        assert not record['outside']
        assert record['rotation'] == 0.0
        assert record['attribs'] == {}

        with pytest.raises(KeyError, match='parent_bad'):
            shape2df({'label': 'x'}, {'parent_bad': 1})

    def test_shape2df_track_id_and_existing_df(self) -> None:
        """track_id аргумента важнее shape/parent, true_frame игнорируется."""
        df = shape2df({'label': 'a'}, track_id=7)
        df = shape2df({'label': 'b', 'frame': 1}, df=df)
        assert df['track_id'].tolist() == [7, None]
        assert df['frame'].tolist() == [0, 1]

        existing = add_row2df(label='old', frame=0, true_frame=0)
        appended = shape2df({'label': 'new'}, df=existing)
        assert len(existing) == 1
        assert len(appended) == 2
        assert appended['label'].tolist() == ['old', 'new']
        assert appended.index.tolist() == [0, 0]
        assert appended.iloc[1]['frame'] == 0
        assert pd.isna(appended.iloc[1]['true_frame'])

        overridden = shape2df(
            {'track_id': 99, 'true_frame': 77, 'label': 'car'},
            {'track_id': 88, 'label': 'bus', 'z_order': 3},
            track_id=7,
        )
        record = overridden.iloc[0]
        assert record['track_id'] == 7
        assert record['label'] == 'car'
        assert record['z_order'] == 3
        assert 'true_frame' not in overridden.columns

        fallback = shape2df(
            {
                'label': 'car',
                'type': 'polygon',
                'frame': 4,
                'points': [1, 2, 3, 4],
                'attributes': ['a'],
                'mutable_attributes': ['m'],
            },
            {
                'label': 'bus',
                'group': 2,
                'source': 'auto',
                'elements': ['e'],
                'z_order': 5,
                'shapes': [],
            },
            track_id=5,
        )
        fallback_row = fallback.iloc[0]
        assert set(fallback.columns) == (set(cvat.df_columns_type) - {'true_frame'})
        assert fallback_row['track_id'] == 5
        assert fallback_row['label'] == 'car'
        assert fallback_row['type'] == 'polygon'
        assert fallback_row['frame'] == 4
        assert fallback_row['points'] == [1, 2, 3, 4]
        assert fallback_row['attributes'] == ['a']
        assert fallback_row['mutable_attributes'] == ['m']
        assert fallback_row['group'] == 2
        assert fallback_row['source'] == 'auto'
        assert fallback_row['elements'] == ['e']
        assert fallback_row['z_order'] == 5
        assert not fallback_row['occluded']
        assert not fallback_row['outside']
        assert fallback_row['rotation'] == 0.0
        assert fallback_row['attribs'] == {}

    def test_shape2df_unused_keys_raise(self) -> None:
        """Незнакомые поля формы вызывают KeyError."""
        with pytest.raises(KeyError, match='неиспользованные поля'):
            shape2df({'label': 'a', 'unknown_field': 1})

    def test_shape2df_shapes_key_is_allowed(self) -> None:
        """Поле shapes не считается незнакомым."""
        df = shape2df({'label': 'a', 'shapes': []})
        assert len(df) == 1

    def test_df2annotations_shapes_and_tags(self) -> None:
        """Теги и формы попадают в свои разделы annotations."""
        empty = df2annotations(new_df())
        assert empty == {
            'version': 0,
            'tags': [],
            'shapes': [],
            'tracks': [],
        }

        df = tag2df(
            {
                'frame': 2,
                'label': 'tag',
                'group': 1,
                'source': 'manual',
                'attributes': ['a'],
                'mutable_attributes': ['m'],
            },
        )
        df = shape2df(
            {
                'label': 'shape',
                'frame': 1,
                'type': 'rectangle',
                'points': [0, 0, 1, 1],
                'attributes': ['a'],
                'mutable_attributes': ['m'],
                'group': 2,
                'source': 'auto',
                'elements': ['e'],
                'occluded': True,
                'outside': False,
                'z_order': 1,
                'rotation': 0.5,
            },
            df=df,
        )
        result = df2annotations(df)
        assert result['version'] == 0
        assert result['tags'] == [
            {
                'frame': 2,
                'group': 1,
                'source': 'manual',
                'attributes': ['a', 'm'],
                'label': 'tag',
            },
        ]
        assert result['shapes'] == [
            {
                'group': 2,
                'source': 'auto',
                'attributes': ['a', 'm'],
                'elements': ['e'],
                'label': 'shape',
                'type': 'rectangle',
                'occluded': True,
                'outside': False,
                'z_order': 1,
                'rotation': 0.5,
                'points': [0, 0, 1, 1],
                'frame': 1,
            },
        ]
        assert result['tracks'] == []
        assert df.loc[df['label'] == 'tag', 'attributes'].iloc[0] == ['a', 'm']
        assert df.loc[df['label'] == 'shape', 'attributes'].iloc[0] == ['a', 'm']

    def test_df2annotations_tracks(self) -> None:
        """Строки одного трека собираются в описание с покадровыми формами."""
        df = add_row2df(
            label='car',
            frame=0,
            true_frame=0,
            track_id=3,
            group=3,
            source='auto',
            attributes=['track_attr'],
            mutable_attributes=['m0'],
            elements=['el0'],
            occluded=True,
            outside=False,
            z_order=1,
            rotation=0.25,
        )
        df = add_row2df(
            df,
            label='car',
            frame=1,
            true_frame=1,
            track_id=3,
            attributes=['track_attr'],
            mutable_attributes=['m1'],
        )
        result = df2annotations(df)
        assert result['shapes'] == []
        assert len(result['tracks']) == 1
        track = result['tracks'][0]
        assert track['group'] == 3
        assert track['source'] == 'auto'
        assert track['attributes'] == ['track_attr']
        assert track['elements'] == ['el0']
        assert track['label'] == 'car'
        assert track['frame'] == 0
        assert [shape['frame'] for shape in track['shapes']] == [0, 1]
        assert [shape['attributes'] for shape in track['shapes']] == [['m0'], ['m1']]
        assert track['shapes'][0] == {
            'type': 'polygon',
            'occluded': True,
            'outside': False,
            'z_order': 1,
            'rotation': 0.25,
            'points': [],
            'frame': 0,
            'attributes': ['m0'],
        }


class TestCheckDf:
    """Поиск противоречий в датафрейме разметки."""

    def test_unsupported_labels(self) -> None:
        """Метка вне разрешённого списка попадает в проблемы."""
        df = add_row2df(label='car', frame=0, true_frame=0)
        problems = check_df(df, labels=['person'])
        assert problems['Неподдерживаемые метки'] == {'car'}

    def test_missing_frame_in_true_frames(self) -> None:
        """Кадр, отсутствующий в словаре кадров, считается ошибкой."""
        df = add_row2df(label='car', frame=0, true_frame=0)
        problems = check_df(df, true_frames={5: 5})
        assert problems['Несуществующий "frame"'] == {0}

    def test_true_frame_mismatch(self) -> None:
        """Несовпадение true_frame со словарём кадров — ошибка."""
        df = add_row2df(label='car', frame=0, true_frame=20)
        problems = check_df(df, true_frames={0: 10})
        assert problems['"true_frame" не соответствует "frame"'] == {(0, 20)}

    def test_true_frame_match_is_not_a_problem(self) -> None:
        """Совпадающий со словарём true_frame ошибкой не считается."""
        df = add_row2df(label='car', frame=0, true_frame=10)
        assert dict(check_df(df, true_frames={0: 10})) == {}

    def test_duplicate_frame_without_true_frames(self) -> None:
        """Один frame с разными true_frame обнаруживается без словаря."""
        df = add_row2df(label='car', frame=0, true_frame=10)
        df = add_row2df(df, label='car', frame=0, true_frame=20)
        problems = check_df(df)
        assert problems['На один "frame" встречается несколько "true_frame"'] == {
            (0, (10, 20)),
        }

    def test_duplicate_track_on_same_frame(self) -> None:
        """Повтор объекта трека в одном кадре обнаруживается."""
        df = add_row2df(label='car', frame=0, true_frame=0, track_id=1)
        df = add_row2df(df, label='car', frame=0, true_frame=0, track_id=1)
        problems = check_df(df)
        assert problems['Трек продублирован на одном кадре'] == {(1, 0)}

    def test_clean_dataframe_has_no_problems(self) -> None:
        """Корректный датафрейм не даёт проблем."""
        df = add_row2df(label='car', frame=0, true_frame=0)
        df = add_row2df(df, label='car', frame=1, true_frame=1)
        assert dict(check_df(df)) == {}

    def test_empty_df_and_stringified_labels(self) -> None:
        """Пустой датафрейм валиден, числовые метки сравниваются как строки."""
        empty = check_df(new_df())
        assert isinstance(empty, defaultdict)
        assert empty == {}
        df = add_row2df(label='42', frame=0, true_frame=0)
        assert dict(check_df(df, true_frames={0: 0}, labels=[42])) == {}


# ---------------------------------------------------------------------------
# Сериализация датафреймов и применение функций к столбцам
# ---------------------------------------------------------------------------


class TestSerialization:
    """Сохранение, загрузка и преобразование значений датафрейма."""

    def test_list2tuple(self) -> None:
        """Список становится кортежем, остальные типы не меняются."""
        assert list2tuple([1, 2]) == (1, 2)
        assert list2tuple((1, 2)) == (1, 2)
        assert list2tuple(5) == 5

    def test_tuple2list(self) -> None:
        """Кортеж становится списком, остальные типы не меняются."""
        assert tuple2list((1, 2)) == [1, 2]
        assert tuple2list([1, 2]) == [1, 2]
        assert tuple2list(5) == 5

    def test_apply_func2df_columns_empty_df(self) -> None:
        """Пустой датафрейм возвращается без проверки columns."""
        df = new_df()
        assert apply_func2df_columns(df, lambda x: x, 123) is df

    def test_apply_func2df_columns_all(self) -> None:
        """columns='all' применяет функцию ко всем ячейкам."""
        df = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})
        result = apply_func2df_columns(df, lambda x: x + 1, 'all')
        assert result.to_dict('list') == {'a': [2, 3], 'b': [4, 5]}
        assert df.to_dict('list') == {'a': [1, 2], 'b': [3, 4]}

    def test_apply_func2df_columns_none(self) -> None:
        """columns=None также обрабатывает все столбцы."""
        df = pd.DataFrame({'a': [1]})
        result = apply_func2df_columns(df.copy(), lambda x: x * 2)
        assert result.loc[0, 'a'] == 2

    def test_apply_func2df_columns_single_name(self) -> None:
        """Строка трактуется как имя одного столбца и меняет df на месте."""
        df = pd.DataFrame({'a': [1], 'b': [1]})
        result = apply_func2df_columns(df, lambda x: x + 1, 'a')
        assert result is df
        assert result.loc[0, 'a'] == 2
        assert result.loc[0, 'b'] == 1

    @pytest.mark.parametrize('columns', [['a', 'missing'], ('a',), {'a'}])
    def test_apply_func2df_columns_sequences(self, columns: Any) -> None:
        """Списки, кортежи и множества ограничивают столбцы."""
        df = pd.DataFrame({'a': [1], 'b': [1]})
        result = apply_func2df_columns(df, lambda x: x + 1, columns)
        assert result is df
        assert result.loc[0, 'a'] == 2
        assert result.loc[0, 'b'] == 1

    def test_apply_func2df_columns_missing_columns_returns_df(self) -> None:
        """Если ни одного столбца не найдено, тот же объект не меняется."""
        df = pd.DataFrame({'label': ['a']})
        result = apply_func2df_columns(df, str.upper, columns=['missing'])
        assert result is df
        assert result['label'].tolist() == ['a']

    @pytest.mark.parametrize('columns', [123, {'label': 1}])
    def test_apply_func2df_columns_bad_type(self, columns: Any) -> None:
        """Неожиданный тип columns вызывает ValueError."""
        with pytest.raises(ValueError, match='Неожиданный тип columns'):
            apply_func2df_columns(
                pd.DataFrame({'label': ['a']}),
                lambda x: x,
                columns,
            )

    def test_df_list2tuple(self) -> None:
        """Столбцы со списками переводятся в кортежи на месте."""
        df = pd.DataFrame(
            {
                'points': [[1, 2]],
                'attributes': [[3]],
                'mutable_attributes': [['m']],
                'elements': [['e']],
                'attribs': [{'k': 1}],
                'label': ['x'],
            },
        )
        result = df_list2tuple(df)
        assert result is df
        assert result.loc[0, 'points'] == (1, 2)
        assert result.loc[0, 'attributes'] == (3,)
        assert result.loc[0, 'mutable_attributes'] == ('m',)
        assert result.loc[0, 'elements'] == ('e',)
        assert result.loc[0, 'attribs'] == {'k': 1}
        assert result.loc[0, 'label'] == 'x'

    def test_df_list2tuple_custom_columns(self) -> None:
        """Можно ограничить набор обрабатываемых столбцов."""
        df = pd.DataFrame({'points': [[1, 2]], 'other': [[3, 4]]})
        result = df_list2tuple(df, ['points'])
        assert result is df
        assert result.loc[0, 'points'] == (1, 2)
        assert isinstance(result.loc[0, 'points'], tuple)
        assert result.loc[0, 'other'] == [3, 4]
        assert isinstance(result.loc[0, 'other'], list)

    def test_df_tuple2list(self) -> None:
        """Столбцы с кортежами переводятся в списки на месте."""
        df = pd.DataFrame(
            {
                'points': [(1, 2)],
                'attributes': [(3,)],
                'mutable_attributes': [('m',)],
                'elements': [('e',)],
                'label': ['x'],
            },
        )
        result = df_tuple2list(df)
        assert result is df
        assert result.loc[0, 'points'] == [1, 2]
        assert result.loc[0, 'attributes'] == [3]
        assert result.loc[0, 'mutable_attributes'] == ['m']
        assert result.loc[0, 'elements'] == ['e']

    def test_df_tuple2list_custom_columns(self) -> None:
        """Выбранный столбец превращается в список, остальные не трогаются."""
        df = pd.DataFrame({'a': [(1,)], 'b': [(2,)]})
        result = df_tuple2list(df, ['a'])
        assert result is df
        assert result.iloc[0]['a'] == [1]
        assert isinstance(result.iloc[0]['a'], list)
        assert result.iloc[0]['b'] == (2,)
        assert isinstance(result.iloc[0]['b'], tuple)

    def test_df_save_and_load_roundtrip(self, tmp_path: Path) -> None:
        """Датафрейм сохраняется и читается без потери полей."""
        path = tmp_path / 'df.tsv'
        df = add_row2df(
            label='x',
            frame=0,
            true_frame=0,
            track_id=5,
            type='rectangle',
            points=[1, 2, 3, 4],
            attributes=['a'],
            mutable_attributes=['m'],
        )
        df = add_row2df(df, label='y', frame=1, true_frame=1, track_id=None)
        df_save(df, str(path))
        loaded = df_load(str(path))
        assert loaded['track_id'].tolist() == [5, None]
        assert loaded.loc[0, 'points'] == [1, 2, 3, 4]
        assert loaded.loc[0, 'attributes'] == ['a']
        assert loaded.loc[0, 'frame'] == 0
        assert loaded.loc[0, 'rotation'] == 0.0
        assert loaded.loc[0, 'occluded'] is np.False_

    def test_df_save_and_load_tuple_points(self, tmp_path: Path) -> None:
        """Кортеж точек при сохранении превращается в список в исходном df."""
        path = tmp_path / 'tuple.tsv'
        df = add_row2df(label='x', type='polygon', points=(1, 2, 3, 4))
        df_save(df, str(path))
        assert df.loc[0, 'points'] == [1, 2, 3, 4]
        assert isinstance(df.loc[0, 'points'], list)
        loaded = df_load(str(path))
        assert loaded.loc[0, 'points'] == [1, 2, 3, 4]

    def test_df_save_empty_roundtrip(self, tmp_path: Path) -> None:
        """Пустой датафрейм сохраняется и загружается с теми же колонками."""
        path = tmp_path / 'empty.tsv'
        df = new_df()
        assert df_save(df, path) is None
        loaded = df_load(path)
        assert len(loaded) == 0
        assert list(loaded.columns) == list(cvat.df_columns_type)

    def test_df_load_numpy_points_fails(self, tmp_path: Path) -> None:
        """Баг: numpy-массив точек не читается после df_save."""
        path = tmp_path / 'array.tsv'
        df = add_row2df(
            label='x',
            type='rectangle',
            points=np.array([1.0, 2.0, 3.0, 4.0]),
        )
        df_save(df, str(path))
        with pytest.raises(SyntaxError):
            df_load(str(path))

    def test_df_load_non_string_cells_are_kept(self, tmp_path: Path) -> None:
        """Ячейки, разобранные pandas не в строки, не проходят literal_eval."""
        path = tmp_path / 'custom.tsv'
        row = default_tsv_row()
        row[5] = ''
        row[10] = '5'
        write_custom_tsv(path, row)
        loaded = df_load(str(path))
        record = loaded.iloc[0]
        assert record['track_id'] is None
        assert pd.isna(record['points'])
        assert record['attributes'] == 5
        assert record['mutable_attributes'] == []
        assert record['attribs'] == {}
        assert record['elements'] == []
        assert bool(record['occluded']) is False
        assert record['frame'] == 0

    @pytest.mark.parametrize(
        ('index', 'value', 'error', 'match'),
        [
            (5, '[', SyntaxError, 'never closed'),
            (0, 'abc', ValueError, 'abc'),
        ],
    )
    def test_df_load_bad_cells_raise(
        self,
        tmp_path: Path,
        index: int,
        value: str,
        error: type[Exception],
        match: str,
    ) -> None:
        """Некорректный литерал и нечисловой track_id отвергаются."""
        path = tmp_path / 'bad.tsv'
        row = default_tsv_row()
        row[index] = value
        write_custom_tsv(path, row)
        with pytest.raises(error, match=match):
            df_load(str(path))

    def test_df_load_missing_file_and_columns(self, tmp_path: Path) -> None:
        """Отсутствие файла и неполный TSV дают разные ошибки."""
        with pytest.raises(FileNotFoundError, match=r'missing\.tsv'):
            df_load(str(tmp_path / 'missing.tsv'))
        path = tmp_path / 'missing_columns.tsv'
        path.write_text('track_id\nNone\n', encoding='utf-8')
        with pytest.raises(KeyError, match='points'):
            df_load(str(path))

    def test_df_load_default_file(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """df_load и df_save умеют работать с именем файла по умолчанию."""
        monkeypatch.chdir(tmp_path)
        df = add_row2df(label='x')
        df_save(df)
        assert df_load().loc[0, 'label'] == 'x'


# ---------------------------------------------------------------------------
# Triangle
# ---------------------------------------------------------------------------


class TestTriangle:
    """Площадь и центр масс треугольников и многоугольников."""

    def test_area_and_center(self) -> None:
        """Площадь со знаком и среднее координат вершин."""
        triangle = Triangle([0, 0, 4, 0, 0, 3])
        assert triangle.area() == -6
        assert np.array_equal(triangle.center(), [4 / 3, 1])
        assert np.array_equal(triangle.center(), [4 / 3, 1])  # Из кэша.
        assert triangle.area() == -6  # Значение закэшировано.

    def test_area_sign(self) -> None:
        """Перестановка вершин меняет знак площади."""
        assert Triangle([0, 0, 0, 3, 4, 0]).area() == 6

    def test_triangles_area(self) -> None:
        """Общая площадь списка треугольников — сумма площадей со знаком."""
        triangles = [Triangle([0, 0, 1, 0, 0, 1]), Triangle([0, 0, 0, 1, 1, 0])]
        assert Triangle.triangles_area(triangles) == 0
        assert Triangle.triangles_area([]) == 0

    def test_invalid_shape_and_triangles_center(self) -> None:
        """Неверный reshape отвергается, общий центр считается отдельно."""
        with pytest.raises(ValueError, match='reshape'):
            Triangle([0, 0, 0])
        triangle1 = Triangle([0, 0, 0, 1, 1, 0])
        triangle2 = Triangle([(2, 0), (2, 1), (4, 0)])
        assert Triangle.triangles_area([triangle1, triangle2]) == pytest.approx(1.5)
        area, center = Triangle.triangles_area_center([triangle1, triangle2])
        assert area == pytest.approx(1.5)
        assert np.allclose(center, [17 / 9, 1 / 3])
        assert np.allclose(
            Triangle.triangles_center([triangle1, triangle2]),
            [17 / 9, 1 / 3],
        )

    def test_triangles_area_center_nonzero(self) -> None:
        """Центр масс взвешивается по площади треугольников."""
        triangles = [Triangle([0, 0, 2, 0, 0, 2]), Triangle([2, 0, 4, 0, 4, 2])]
        area, center = Triangle.triangles_area_center(triangles)
        assert area == -4
        assert np.allclose(center, [2, 2 / 3])

    def test_triangles_area_center_zero_area(self) -> None:
        """При нулевой площади берётся центр обрамляющего прямоугольника."""
        triangles = [Triangle([0, 0, 2, 0, 4, 0])]
        area, center = Triangle.triangles_area_center(triangles)
        assert area == 0
        assert np.array_equal(center, [2, 0])

    def test_poly2triangles_without_center(self) -> None:
        """Веер треугольников строится от первой точки контура."""
        points: np.ndarray = np.array([[0, 0], [4, 0], [4, 3], [0, 3]], float)
        triangles = Triangle.poly2triangles(points)
        assert len(triangles) == 2
        assert np.array_equal(triangles[0].points, [[0, 0], [4, 0], [4, 3]])
        assert np.array_equal(triangles[1].points, [[0, 0], [4, 3], [0, 3]])

    def test_poly2triangles_with_center(self) -> None:
        """С заданным центром число треугольников равно числу точек."""
        points: np.ndarray = np.array([[0, 0], [4, 0], [4, 3], [0, 3]], float)
        triangles = Triangle.poly2triangles(points, center=[2, 2])
        assert len(triangles) == 4
        assert np.array_equal(triangles[0].points[0], [2, 2])
        assert np.array_equal(triangles[0].points, [[2, 2], [0, 0], [4, 0]])
        assert np.array_equal(triangles[-1].points, [[2, 2], [0, 3], [0, 0]])

    def test_poly2triangles_too_few_points(self) -> None:
        """Меньше трёх точек — нарушение предусловия."""
        with pytest.raises(AssertionError):
            Triangle.poly2triangles(np.array([[0, 0], [1, 1]]))

    def test_poly_area_and_center(self) -> None:
        """Площадь и центр квадрата считаются через треугольники."""
        points: np.ndarray = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], float)
        assert Triangle.poly_area(points) == -16
        assert np.allclose(Triangle.poly_center(points), [2, 2])
        area, center = Triangle.poly_area_center(points)
        assert area == -16
        assert np.allclose(center, [2, 2])

        collinear: np.ndarray = np.array([[0, 0], [2, 0], [4, 0]], float)
        assert Triangle.poly_area(collinear) == 0
        assert np.allclose(Triangle.poly_center(collinear), [2, 0])
        area, center = Triangle.poly_area_center(collinear)
        assert area == 0
        assert np.allclose(center, [2, 0])

    def test_poly_area_with_list_fails(self) -> None:
        """Баг: методу нужен numpy-массив, список точек не принимается."""
        with pytest.raises(AttributeError):
            Triangle.poly_area([[0, 0], [1, 0], [0, 1]])


# ---------------------------------------------------------------------------
# CVATPoints: создание и геометрия
# ---------------------------------------------------------------------------


class TestCVATPointsInit:
    """Инициализация контура и базовые методы."""

    def test_from_flat_vector(self) -> None:
        """Плоский вектор точек превращается в матрицу (n, 2)."""
        points = CVATPoints([1, 2, 3, 4])
        assert points.points.shape == (2, 2)
        assert np.array_equal(points.points, [[1, 2], [3, 4]])

    def test_from_matrix(self) -> None:
        """Матрица (n, 2) сохраняется как есть."""
        array: np.ndarray = np.array([[1, 2], [3, 4]])
        points = CVATPoints(array)
        assert points.points is array

    def test_bad_number_of_columns(self) -> None:
        """Матрица не с двумя столбцами отвергается."""
        with pytest.raises(ValueError, match=r'points\.shape\[1\] != 2'):
            CVATPoints(np.zeros((2, 3)))

    def test_bad_dimensions(self) -> None:
        """Трёхмерный массив и скаляр отвергаются."""
        with pytest.raises(ValueError, match='либо вектором'):
            CVATPoints(np.zeros((2, 2, 2)))
        with pytest.raises(ValueError, match='либо вектором'):
            CVATPoints(np.array(5))
        with pytest.raises(ValueError, match='reshape array of size 3'):
            CVATPoints([1, 2, 3])

    def test_rotation_applied_immediately(self) -> None:
        """При rotate_immediately=True поворот применяется в конструкторе."""
        points = CVATPoints(SQUARE, rotation=90)
        assert points.rotation == 0
        assert points.type == 'polygon'
        assert points.points.shape == (4, 2)

        with pytest.raises(TypeError, match="unexpected keyword argument 'type'"):
            CVATPoints(SQUARE, rotation=360)

    def test_rotation_not_applied(self) -> None:
        """При rotate_immediately=False угол сохраняется числом."""
        points = CVATPoints(SQUARE, rotation=90, rotate_immediately=False)
        assert points.rotation == 90
        assert np.array_equal(points.points, np.array(SQUARE).reshape(-1, 2))

    def test_apply_rot_zero_rotation_fails(self) -> None:
        """Баг: apply_rot при угле, кратном 360, передаёт неверное имя type."""
        for rotation in (0, 360):
            points = CVATPoints(
                [[0, 0], [1, 0], [0, 1]],
                'polygon',
                rotation=rotation,
                rotate_immediately=False,
            )
            with pytest.raises(TypeError, match='type'):
                points.apply_rot()

    def test_apply_rot_nonzero(self) -> None:
        """Ненулевой поворот возвращает многоугольник с нулевым углом."""
        rect = rectangle((1, 1, 5, 3), rotation=90, rotate_immediately=False)
        rotated = rect.apply_rot()
        assert rotated.type == 'polygon'
        assert rotated.rotation == 0
        assert rotated.points.shape == (4, 2)

        polygon = CVATPoints(
            [[-1, -1], [1, -1], [1, 1], [-1, 1]],
            'polygon',
            rotation=90,
            rotate_immediately=False,
            imsize=(10, 10),
            attribs={'a': 1},
        )
        rotated_polygon = polygon.apply_rot()
        assert rotated_polygon.type == 'polygon'
        assert rotated_polygon.rotation == 0
        assert rotated_polygon.imsize == (10, 10)
        assert rotated_polygon.attribs == {'a': 1}
        assert np.allclose(
            rotated_polygon.points,
            [[1, -1], [1, 1], [-1, 1], [-1, -1]],
        )

        rect_with_size = CVATPoints(
            [-2, -1, 2, 1],
            'rectangle',
            rotation=90,
            rotate_immediately=False,
            imsize=(10, 20),
            attribs={'a': 1},
        ).apply_rot()
        assert rect_with_size.type == 'polygon'
        assert rect_with_size.imsize == (10, 20)
        assert rect_with_size.attribs == {'a': 1}
        assert np.allclose(
            rect_with_size.points,
            [[1, -2], [1, 2], [-1, 2], [-1, -2]],
        )

        ellipse = CVATPoints(
            [0, 0, 2, 1],
            'ellipse',
            rotation=90,
            rotate_immediately=False,
        ).apply_rot()
        assert ellipse.type == 'polygon'
        assert ellipse.rotation == 0
        assert len(ellipse) == 64
        assert np.allclose(ellipse.points[0], [0, 2], atol=1e-12)

    def test_center_by_types(self) -> None:
        """Центр зависит от типа контура."""
        assert np.array_equal(rectangle((1, 2, 5, 6)).center(), [3, 4])
        assert np.array_equal(CVATPoints(SQUARE).center(), [3, 3])
        assert np.array_equal(CVATPoints([1, 1, 5, 5], 'points').center(), [3, 3])
        assert np.array_equal(CVATPoints([1, 1, 5, 5], 'polyline').center(), [3, 3])
        assert np.array_equal(CVATPoints([5, 5, 2, 1], 'ellipse').center(), [5, 5])
        assert CVATPoints([1, 1], 'tag').center() is None
        closed = CVATPoints([[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]])
        assert np.allclose(closed.center(), [1.6, 1.6])

    def test_center_degenerate_and_empty_polygon(self) -> None:
        """Совпадающие точки дают их координаты, пустой полигон — NaN с warn."""
        polygon = CVATPoints([[3, 7], [3, 7], [3, 7]], 'polygon')
        assert np.allclose(polygon.center(), [3, 7])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            center = CVATPoints([], 'polygon').center()
        assert any('Mean of empty slice' in str(item.message) for item in caught)
        assert np.isnan(center).all()

    def test_copy_len_flatten(self) -> None:
        """Копия делит points, но теряет attribs; поворот даёт полигон."""
        points = CVATPoints(
            SQUARE,
            imsize=IMSIZE,
            attribs={'a': 1},
        )
        copy = points.copy()
        copy.points[0, 0] = 99
        assert points.points[0, 0] == 99
        assert copy.type == 'polygon'
        assert copy.rotation == 0
        assert copy.imsize == IMSIZE
        assert copy.attribs == {}
        assert copy.points is points.points
        assert len(points) == 4
        assert np.array_equal(points.flatten(), [99, 1, 5, 1, 5, 5, 1, 5])

        rotated = CVATPoints(
            [-2, -1, 2, 1],
            'rectangle',
            rotation=90,
            rotate_immediately=False,
            imsize=(10, 20),
            attribs={'a': 1},
        ).copy()
        assert rotated.type == 'polygon'
        assert rotated.rotation == 0
        assert rotated.imsize == (10, 20)
        assert rotated.attribs == {}
        assert np.allclose(
            rotated.points,
            [[1, -2], [1, 2], [-1, 2], [-1, -2]],
        )
        assert len(CVATPoints([], 'polygon')) == 0
        assert len(CVATPoints([1, 2, 3, 4], 'rectangle')) == 2
        assert len(CVATPoints([1, 2, 3, 4], 'ellipse')) == 2
        assert len(CVATPoints([[0, 0], [1, 1], [2, 2]], 'points')) == 3
        assert CVATPoints([], 'polygon').flatten().shape == (0,)

    def test_shift_list_and_shift(self) -> None:
        """Сдвиг списка циклический, сдвиг координат аддитивный."""
        points = CVATPoints(
            [[0, 0], [2, 0], [2, 2], [0, 2]],
            'polygon',
            imsize=(10, 20),
            attribs={'a': 1},
        )
        assert np.array_equal(points.shift_list(), [[0, 2], [0, 0], [2, 0], [2, 2]])
        assert np.array_equal(
            points.shift_list(-1),
            [[2, 0], [2, 2], [0, 2], [0, 0]],
        )
        assert np.array_equal(
            points.points,
            [[0, 0], [2, 0], [2, 2], [0, 2]],
        )
        shifted = points.shift((3, 4))
        assert shifted.type == 'polygon'
        assert shifted.rotation == 0
        assert shifted.imsize == (10, 20)
        assert shifted.attribs == {'a': 1}
        assert np.array_equal(
            shifted.points,
            [[3, 4], [5, 4], [5, 6], [3, 6]],
        )
        rectangle = CVATPoints([1, 2, 3, 4], 'rectangle').shift([10, 20])
        assert rectangle.type == 'rectangle'
        assert np.array_equal(rectangle.flatten(), [11, 22, 13, 24])

    def test_scale_with_and_without_imsize(self) -> None:
        """Масштабирование сохраняет метаданные и переставляет размеры."""
        points = CVATPoints(
            [1, 1, 2, 2],
            'rectangle',
            imsize=(10, 20),
            attribs={'a': 1},
        )
        scaled = points.scale((2, 3))
        assert scaled.type == 'rectangle'
        assert scaled.rotation == 0
        assert scaled.attribs == {'a': 1}
        assert np.array_equal(scaled.points, [[2, 3], [4, 6]])
        assert scaled.imsize == (30, 40)
        without_size = CVATPoints([1, 1], 'polyline').scale((2, 3))
        assert without_size.type == 'polyline'
        assert without_size.imsize is None

    def test_segments_vectors_and_len(self) -> None:
        """Векторы и длины сегментов замкнутого контура."""
        points = CVATPoints([0, 0, 3, 0, 3, 4])
        assert np.array_equal(points.segments_vectors(), [[3, 0], [0, 4], [-3, -4]])
        assert np.allclose(points.segments_len(), [3, 4, 5])

    def test_reverse_and_switch_orientation(self) -> None:
        """Обратный порядок и разворот направления обхода."""
        points = CVATPoints(SQUARE)
        assert np.array_equal(points.reverse(), np.array(SQUARE).reshape(-1, 2)[::-1])
        assert np.array_equal(
            points.switch_orientation(),
            [[1, 1], [1, 5], [5, 5], [5, 1]],
        )

    def test_x_and_y(self) -> None:
        """Координаты всех вершин по осям."""
        points = CVATPoints(SQUARE)
        assert np.array_equal(points.x(), [1, 5, 5, 1])
        assert np.array_equal(points.y(), [1, 1, 5, 5])
        assert CVATPoints([], 'polygon').x().shape == (0,)
        assert CVATPoints([], 'polygon').y().shape == (0,)

    def test_arithmetic(self) -> None:
        """Сложение, умножение и обратное умножение контуров."""
        points = CVATPoints(
            [1, 2, 3, 4],
            imsize=(10, 20),
            attribs={'a': 1},
        )
        added = points + points
        assert added.type == 'polygon'
        assert added.rotation == 0
        assert added.imsize == (10, 20)
        assert added.attribs == {'a': 1}
        assert np.array_equal(added.points, [[2, 4], [6, 8]])
        rectangle = CVATPoints([1, 2, 3, 4], 'rectangle') + CVATPoints(
            [10, 20, 30, 40],
            'rectangle',
        )
        assert rectangle.type == 'rectangle'
        assert np.array_equal(rectangle.flatten(), [11, 22, 33, 44])
        multiplied = points * 2
        assert multiplied.type == 'polygon'
        assert multiplied.rotation == 0
        assert multiplied.attribs == {'a': 1}
        assert np.array_equal(multiplied.points, [[2, 4], [6, 8]])
        assert multiplied.imsize == (20, 40)
        assert np.array_equal((2 * points).points, [[2, 4], [6, 8]])
        assert (points * 2).imsize == (20, 40)
        reverse = 2 * points
        assert reverse.attribs == {'a': 1}
        assert np.allclose(reverse.points, multiplied.points)
        without_size = (
            CVATPoints(
                [1, 2, 3, 4],
                'rectangle',
                attribs={'a': 1},
            )
            * 0.5
        )
        assert without_size.type == 'rectangle'
        assert without_size.imsize is None
        assert without_size.attribs == {'a': 1}
        assert np.allclose(without_size.points, [[0.5, 1], [1.5, 2]])
        assert CVATPoints([1, 1]) * 3 is not None


class TestCVATPointsGeometry:
    """Пересечения, кроп, размеры и морфинг."""

    def test_intersection(self) -> None:
        """Пересечение двух прямоугольников сохраняет метаданные левого."""
        first = rectangle(
            (0, 0, 10, 10),
            imsize=(100, 100),
            attribs={'a': 1},
        )
        second = rectangle((5, 5, 15, 15), imsize=(50, 50), attribs={'b': 2})
        intersection = first & second
        assert intersection is not None
        assert intersection.type == 'rectangle'
        assert intersection.rotation == 0
        assert intersection.imsize == (100, 100)
        assert intersection.attribs == {'a': 1}
        assert np.array_equal(intersection.points, [[5, 5], [10, 10]])

        touching = CVATPoints([0, 0, 2, 2], 'rectangle') & CVATPoints(
            [2, 2, 4, 4],
            'rectangle',
        )
        assert touching is not None
        assert np.array_equal(touching.flatten(), [2, 2, 2, 2])

    def test_intersection_reversed_coordinates(self) -> None:
        """Перепутанные координаты прямоугольников упорядочиваются."""
        first = rectangle((10, 10, 0, 0))
        second = rectangle((5, 5, 15, 15))
        assert np.array_equal((first & second).points, [[5, 5], [10, 10]])
        inverted = CVATPoints([10, 10, 0, 0], 'rectangle') & CVATPoints(
            [15, 15, 5, 5],
            'rectangle',
        )
        assert inverted is not None
        assert np.array_equal(inverted.flatten(), [5, 5, 10, 10])

    def test_no_intersection_by_x(self) -> None:
        """При разрыве по абсциссе пересечения нет."""
        assert rectangle((0, 0, 10, 10)) & rectangle((20, 0, 30, 10)) is None

    def test_no_intersection_by_y(self) -> None:
        """При разрыве по ординате пересечения нет."""
        assert rectangle((0, 0, 10, 10)) & rectangle((0, 20, 10, 30)) is None

    def test_intersection_requires_rectangles(self) -> None:
        """Для не-прямоугольников пересечение запрещено."""
        with pytest.raises(AssertionError):
            CVATPoints(SQUARE) & CVATPoints(SQUARE)

    def test_union(self) -> None:
        """Объединение прямоугольников сохраняет метаданные левого."""
        first = rectangle(
            (0, 0, 10, 10),
            imsize=(100, 100),
            attribs={'a': 1},
        )
        second = rectangle((5, 5, 15, 15), imsize=(50, 50), attribs={'b': 2})
        result = first | second
        assert result.type == 'rectangle'
        assert result.rotation == 0
        assert result.imsize == (100, 100)
        assert result.attribs == {'a': 1}
        assert np.array_equal(result.points, [[0, 0], [15, 15]])
        inverted = CVATPoints([10, 10, 0, 0], 'rectangle') | CVATPoints(
            [8, 8, 2, 2],
            'rectangle',
        )
        assert np.array_equal(inverted.flatten(), [0, 0, 10, 10])

    def test_union_requires_rectangles(self) -> None:
        """Для не-прямоугольников объединение запрещено."""
        with pytest.raises(AssertionError):
            CVATPoints(SQUARE) | CVATPoints(SQUARE)

    def test_crop(self) -> None:
        """Кроп возвращает пересечение в локальных координатах."""
        points = rectangle(
            (1, 2, 8, 9),
            imsize=(100, 100),
            attribs={'a': 1},
        )
        cropped = points.crop([2, 3, 10, 10])
        assert cropped is not None
        assert cropped.type == 'rectangle'
        assert cropped.rotation == 0
        assert cropped.imsize == (10, 10)
        assert cropped.attribs == {'a': 1}
        assert np.array_equal(cropped.points, [[0, 0], [6, 6]])

        inside = CVATPoints([3, 3, 5, 5], 'rectangle').crop([2, 2, 10, 10])
        assert inside is not None
        assert np.array_equal(inside.flatten(), [1, 1, 3, 3])
        touching = CVATPoints([3, 3, 5, 5], 'rectangle').crop([5, 5, 10, 10])
        assert touching is not None
        assert np.array_equal(touching.flatten(), [0, 0, 0, 0])

    def test_crop_without_intersection(self) -> None:
        """Кроп вне объекта возвращает None."""
        assert rectangle((1, 2, 3, 4)).crop([20, 20, 10, 10]) is None

    def test_crop_polygon_raises(self) -> None:
        """Кроп полигона падает на проверке прямоугольников."""
        polygon = CVATPoints([[0, 0], [4, 0], [4, 4], [0, 4]], 'polygon')
        with pytest.raises(AssertionError):
            polygon.crop([0, 0, 2, 2])

    def test_size_rectangle(self) -> None:
        """Площадь прямоугольника со знаком даже при обратном порядке."""
        assert rectangle((1, 2, 5, 6)).size() == 16
        assert rectangle((5, 6, 1, 2)).size() == 16
        assert CVATPoints([2, 0, 0, 3], 'rectangle').size() == pytest.approx(-6)

    def test_size_points_polyline_ellipse_polygon(self) -> None:
        """Размер прочих типов: число точек, длина, площадь, площадь."""
        assert CVATPoints([1, 1, 5, 5], 'points').size() == 2
        assert CVATPoints([], 'points').size() == 0
        assert CVATPoints([0, 0, 3, 4], 'polyline').size() == 5
        assert CVATPoints([[1, 1]], 'polyline').size() == 0
        assert np.isclose(CVATPoints([5, 5, 2, 3], 'ellipse').size(), 6 * np.pi)
        assert np.isclose(
            CVATPoints([5, 5, -2, 3], 'ellipse').size(),
            -6 * np.pi,
        )
        assert CVATPoints(SQUARE).size() == -16

    def test_size_unknown_type(self) -> None:
        """Неизвестный тип не имеет размера."""
        with pytest.raises(ValueError, match='Неподдерживаемый тип'):
            CVATPoints([1, 1], 'tag').size()

    def test_size_degenerate_polygon_is_zero(self) -> None:
        """Полигон из менее чем трёх точек имеет нулевую площадь."""
        assert CVATPoints([[0, 0], [1, 1]], 'polygon').size() == 0
        assert CVATPoints([[0, 0]], 'polygon').size() == 0
        assert CVATPoints([], 'polygon').size() == 0

    def test_rescale(self) -> None:
        """Баг: rescale сбрасывает imsize из-за перепутанной ветки."""
        points = CVATPoints([1, 1, 2, 2], imsize=(10, 20))
        scaled = points.rescale(2, 3)
        assert np.array_equal(scaled.points, [[3, 2], [6, 4]])
        assert scaled.imsize is None

    def test_rescale_rotated_rectangle(self) -> None:
        """Rescale повёрнутого прямоугольника даёт полигон без imsize."""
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

    def test_rescale_without_imsize_fails(self) -> None:
        """Баг: rescale без imsize падает на подстановке None."""
        with pytest.raises(TypeError):
            CVATPoints([1, 1, 2, 2]).rescale(2, 3)

    def test_distance_sqr(self) -> None:
        """Квадрат расстояния между точками, включая нулевой."""
        assert CVATPoints._distance_sqr([0, 0], [3, 4]) == 25  # noqa: SLF001
        assert CVATPoints._distance_sqr([0, 0], [0, 0]) == 0  # noqa: SLF001

    def test_morph_same_size(self) -> None:
        """Морфинг контуров равного размера возвращает список точек."""
        first = CVATPoints(SQUARE)
        second = CVATPoints([2, 2, 6, 2, 6, 6, 2, 6])
        result = first.morph(second, [0.5])
        assert isinstance(result, CVATPoints)
        assert np.array_equal(
            result.points,
            [[1.5, 1.5], [5.5, 1.5], [5.5, 5.5], [1.5, 5.5]],
        )

    def test_morph_scalar_alpha(self) -> None:
        """Скалярный вес тоже допустим и даёт один контур."""
        first = CVATPoints(SQUARE)
        second = CVATPoints([2, 2, 6, 2, 6, 6, 2, 6])
        result = first._morph(second, 0.25)  # noqa: SLF001
        assert isinstance(result, CVATPoints)
        assert result.type == 'polygon'
        assert result.attribs == {}
        assert np.allclose(
            result.points,
            [[1.25, 1.25], [5.25, 1.25], [5.25, 5.25], [1.25, 5.25]],
        )
        assert np.allclose(first._morph(second, 0).points, first.points)  # noqa: SLF001
        assert np.allclose(first._morph(second, 1).points, second.points)  # noqa: SLF001
        assert first._morph(second, []) == []  # noqa: SLF001
        assert first.morph(first, 0.5).points.shape == (4, 2)

    def test_morph_different_point_count(self) -> None:
        """При разном числе точек короткий контур дублирует вершины."""
        first = CVATPoints(SQUARE)
        second = CVATPoints([0, 0, 10, 0, 10, 10, 0, 10, 5, 5, 6, 6])
        results = first.morph(second, [0.2, 0.8])
        assert isinstance(results, list)
        assert len(results) == 2
        assert all(result.points.shape == (6, 2) for result in results)
        # Обратное направление покрывает перестановку контуров внутри _morph.
        reverse_results = second.morph(first, [0.2, 0.8])
        assert len(reverse_results) == 2
        assert all(result.points.shape == (6, 2) for result in reverse_results)
        longer = CVATPoints([[0, 0], [4, 0], [4, 4], [0, 4]], 'polygon')
        shorter = CVATPoints([[10, 10], [20, 10], [20, 20]], 'polygon')
        assert np.allclose(
            longer._morph(shorter, 0.5).points,  # noqa: SLF001
            [[5, 5], [7, 5], [12, 7], [10, 12]],
        )
        assert np.allclose(
            shorter._morph(longer, 0.25).points,  # noqa: SLF001
            [[7.5, 7.5], [8.5, 7.5], [16, 8.5], [15, 16]],
        )

    def test_asrectangle_for_all_types(self) -> None:
        """Обрамляющий прямоугольник для эллипса, линии, полигона и тега."""
        ellipse = CVATPoints([5, 5, 2, 1], 'ellipse').asrectangle()
        assert np.array_equal(ellipse.points, [[2, 1], [8, 9]])
        polyline = CVATPoints([0, 0, 2, 3], 'polyline').asrectangle()
        assert np.array_equal(polyline.points, [[0, 0], [2, 3]])
        polygon = CVATPoints([[1, 5], [4, 2], [2, 6]], 'polygon').asrectangle()
        assert polygon.type == 'rectangle'
        assert np.array_equal(polygon.flatten(), [1, 2, 4, 6])
        tag = CVATPoints([1, 1], 'tag', imsize=IMSIZE).asrectangle()
        assert np.array_equal(tag.points, [[0, 0], [20, 10]])
        assert tag.imsize == IMSIZE

        points = CVATPoints(
            [3, 4, 1, 2],
            'rectangle',
            imsize=(10, 20),
            attribs={'a': 1},
        )
        normalized = points.asrectangle()
        assert normalized.type == 'rectangle'
        assert normalized.rotation == 0
        assert normalized.imsize == (10, 20)
        assert normalized.attribs == {'a': 1}
        assert np.array_equal(normalized.flatten(), [1, 2, 3, 4])

    def test_asrectangle_applies_rotation(self) -> None:
        """Сохранённый угол применяется перед построением рамки."""
        rect = CVATPoints(
            [-2, -1, 2, 1],
            'rectangle',
            rotation=90,
            rotate_immediately=False,
            imsize=(10, 20),
            attribs={'a': 1},
        )
        result = rect.asrectangle()
        assert result.type == 'rectangle'
        assert result.rotation == 0
        assert result.imsize == (10, 20)
        assert result.attribs == {'a': 1}
        assert np.allclose(result.points, [[-1, -2], [1, 2]])
        assert np.allclose(result.flatten(), [-1, -2, 1, 2])

        unrotated = rect.asrectangle(apply_rot=False)
        assert unrotated.type == 'rectangle'
        assert unrotated.rotation == 0
        assert np.array_equal(unrotated.flatten(), [-2, -1, 2, 1])

        with pytest.raises(TypeError, match="unexpected keyword argument 'type'"):
            CVATPoints(
                [1, 2, 3, 4],
                'rectangle',
                rotation=360,
                rotate_immediately=False,
            ).asrectangle()

    def test_asrectangle_tag_without_imsize(self) -> None:
        """Тег без размера изображения нельзя превратить в рамку."""
        with pytest.raises(ValueError, match='размеры изображения'):
            CVATPoints([1, 1], 'tag').asrectangle()

    def test_asrectangle_unknown_type(self) -> None:
        """Неизвестный тип не имеет обрамляющего прямоугольника."""
        with pytest.raises(ValueError, match='Неизвестный тип'):
            CVATPoints([1, 1], 'weird').asrectangle()

    def test_asbbox(self) -> None:
        """Обрамляющий прямоугольник в формате xywh."""
        assert rectangle((1, 2, 5, 6)).asbbox() == (1, 2, 4, 4)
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

    def test_yolobbox(self) -> None:
        """Относительные координаты YOLO из imsize и из аргументов."""
        rect = rectangle((0, 0, 10, 10), imsize=(20, 40))
        assert np.allclose(rect.yolobbox(), (0.125, 0.25, 0.25, 0.5))
        assert np.allclose(rect.yolobbox(20, 40), (0.125, 0.25, 0.25, 0.5))
        polygon = CVATPoints([[0, 0], [100, 50], [50, 100]], 'polygon')
        assert np.allclose(
            polygon.yolobbox(height=100, width=200),
            (0.25, 0.5, 0.5, 1.0),
        )

    def test_yolobbox_without_imsize(self) -> None:
        """Без imsize и аргументов YOLO-конвертация невозможна."""
        with pytest.raises(ValueError, match='imsize'):
            rectangle((0, 0, 10, 10)).yolobbox()

    def test_yolo2cvat_rectangle(self) -> None:
        """YOLO-рамка переводится в абсолютные координаты из imsize."""
        points = CVATPoints(
            [0.5, 0.5, 0.2, 0.4],
            'rectangle',
            imsize=(100, 200),
        ).yolo2cvat()
        assert np.array_equal(points.points, [[80, 30], [120, 70]])
        assert points.imsize == (100, 200)
        assert points.type == 'rectangle'

    def test_yolo2cvat_polygon(self) -> None:
        """YOLO-полигон переводится в абсолютные координаты из imsize."""
        points = CVATPoints(
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            'polygon',
            imsize=(100, 200),
        ).yolo2cvat()
        assert np.array_equal(points.points, [[20, 20], [60, 40], [100, 60]])
        assert points.imsize == (100, 200)

    def test_yolo2cvat_explicit_size(self) -> None:
        """Размер изображения можно передать аргументами."""
        points = CVATPoints([0.5, 0.5, 0.2, 0.4], 'rectangle').yolo2cvat(100, 200)
        assert np.array_equal(points.points, [[80, 30], [120, 70]])

    def test_yolo2cvat_without_size_fails(self) -> None:
        """Без imsize и аргументов YOLO-конвертация невозможна."""
        with pytest.raises(ValueError, match='imsize'):
            CVATPoints([0.5, 0.5, 0.2, 0.4], 'rectangle').yolo2cvat()

    def test_yolo2cvat_unknown_type_fails(self) -> None:
        """Неподдерживаемый тип нельзя перевести из YOLO."""
        with pytest.raises(ValueError, match='Способ конвертации'):
            CVATPoints([1, 1], 'tag', imsize=IMSIZE).yolo2cvat()

    def test_yolo2cvat_rotation_turns_rectangle_to_polygon(self) -> None:
        """Отложенный поворот прямоугольника превращает его в полигон."""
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

    def test_aspolygon_all_types(self) -> None:
        """Многоугольник из эллипса, прямоугольника, тега и полигона."""
        ellipse_points = CVATPoints(
            [10, 20, 5, 8],
            'ellipse',
            imsize=(100, 200),
            attribs={'a': 1},
        )
        ellipse = ellipse_points.aspolygon()
        assert ellipse.type == 'polygon'
        assert ellipse.rotation == 0
        assert ellipse.imsize == (100, 200)
        assert ellipse.attribs == {'a': 1}
        assert len(ellipse) == 64
        assert np.allclose(ellipse.points[0], [15, 20])
        assert np.allclose(ellipse.points[16], [10, 32], atol=1e-12)
        assert np.allclose(ellipse.points[32], [5, 20], atol=1e-12)
        rect = rectangle((1, 2, 5, 8), imsize=(10, 20), attribs={'a': 1})
        rect_polygon = rect.aspolygon()
        assert rect_polygon.type == 'polygon'
        assert rect_polygon.rotation == 0
        assert rect_polygon.imsize == (10, 20)
        assert rect_polygon.attribs == {'a': 1}
        assert np.array_equal(
            rect_polygon.points,
            [[1, 2], [5, 2], [5, 8], [1, 8]],
        )
        tag = CVATPoints([1, 1], 'tag', imsize=IMSIZE).aspolygon()
        assert np.array_equal(tag.points, [[0, 0], [20, 0], [20, 10], [0, 10]])
        polygon = CVATPoints(SQUARE).aspolygon()
        assert np.array_equal(polygon.points, np.array(SQUARE).reshape(-1, 2))

        rotated = CVATPoints(
            [[0, 0], [2, 0], [2, 2], [0, 2]],
            'polygon',
            rotation=90,
            rotate_immediately=False,
        )
        disabled = rotated.aspolygon(apply_rot=False)
        assert disabled.type == 'polygon'
        assert disabled.rotation == 0
        assert np.array_equal(disabled.points, rotated.points)
        applied = rotated.aspolygon()
        assert applied.type == 'polygon'
        assert applied.rotation == 0
        assert np.allclose(
            applied.points,
            [[2, 0], [2, 2], [0, 2], [0, 0]],
            atol=1e-12,
        )

        ellipse_rot = CVATPoints(
            [0, 0, 2, 1],
            'ellipse',
            rotation=90,
            rotate_immediately=False,
        )
        unrotated_ellipse = ellipse_rot.aspolygon(apply_rot=False)
        assert unrotated_ellipse.type == 'polygon'
        assert unrotated_ellipse.rotation == 0
        assert len(unrotated_ellipse) == 64
        assert np.allclose(unrotated_ellipse.points[0], [2, 0])

    def test_aspolygon_unsupported_types(self) -> None:
        """Ломаная и облако точек в полигон не конвертируются."""
        for type_ in ('polyline', 'points'):
            points = CVATPoints([[0, 0], [1, 1]], type_)
            with pytest.raises(
                ValueError,
                match=f'Неизвестный тип сегмента: {type_}',
            ):
                points.aspolygon()

    def test_aspolygon_tag_without_imsize(self) -> None:
        """Тег без размера изображения нельзя превратить в полигон."""
        with pytest.raises(ValueError, match='размеры изображения'):
            CVATPoints([1, 1], 'tag').aspolygon()

    def test_aspolygon_unknown_type(self) -> None:
        """Неизвестный тип нельзя превратить в полигон."""
        with pytest.raises(ValueError, match='Неизвестный тип'):
            CVATPoints([1, 1], 'weird').aspolygon()

    def test_astype_rectangle(self) -> None:
        """Приведение полигона к прямоугольнику сохраняет метаданные."""
        result = CVATPoints(
            SQUARE,
            imsize=(10, 10),
            attribs={'a': 1},
        ).astype('rectangle')
        assert result.type == 'rectangle'
        assert result.rotation == 0
        assert result.imsize == (10, 10)
        assert result.attribs == {'a': 1}
        assert np.array_equal(result.points, [[1, 1], [5, 5]])

    def test_astype_polygon(self) -> None:
        """astype('polygon') сохраняет форму и метаданные контура."""
        points = CVATPoints(SQUARE, imsize=(10, 10), attribs={'a': 1})
        polygon = points.astype('polygon')
        assert polygon.type == 'polygon'
        assert polygon.imsize == (10, 10)
        assert polygon.attribs == {'a': 1}
        assert np.array_equal(polygon.points, points.points)
        rectangle = CVATPoints(
            [1, 2, 5, 6],
            'rectangle',
            imsize=(10, 20),
            attribs={'a': 1},
        ).astype('polygon')
        assert rectangle.type == 'polygon'
        assert rectangle.imsize == (10, 20)
        assert rectangle.attribs == {'a': 1}
        assert rectangle.points.tolist() == [[1, 2], [5, 2], [5, 6], [1, 6]]

    def test_astype_rectangle_apply_rot_false(self) -> None:
        """apply_rot=False обнуляет rotation, но прямоугольник повернут."""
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

    def test_astype_unknown(self) -> None:
        """Неизвестный целевой тип отвергается."""
        with pytest.raises(ValueError, match='Неожиданный тип'):
            CVATPoints(SQUARE).astype('weird')

    def test_to_mask_and_bbox_kwargs(self) -> None:
        """Словари аргументов для Mask и BBox содержат ожидаемые поля."""
        points = rectangle((1, 2, 5, 6), imsize=IMSIZE, attribs={'a': 1})
        mask_kwargs = points.to_Mask_kwargs()
        assert set(mask_kwargs) == {'array', 'rect', 'attribs'}
        assert mask_kwargs['array'].dtype == bool
        assert mask_kwargs['array'].shape == IMSIZE
        assert np.array_equal(mask_kwargs['rect'], [1, 2, 5, 6])
        assert mask_kwargs['attribs'] == {'a': 1}
        assert mask_kwargs['attribs'] is not points.attribs
        bbox_kwargs = points.to_BBox_kwargs()
        assert set(bbox_kwargs) == {'xyxy', 'imsize', 'attribs'}
        assert np.array_equal(bbox_kwargs['xyxy'], [1, 2, 5, 6])
        assert bbox_kwargs['imsize'] == IMSIZE
        assert bbox_kwargs['attribs'] == {'a': 1}
        assert bbox_kwargs['attribs'] is points.attribs

        polygon = CVATPoints(
            [[0, 0], [4, 0], [4, 4], [0, 4]],
            'polygon',
            imsize=(10, 10),
            attribs={'a': 1},
        ).to_Mask_kwargs()
        assert polygon['array'].shape == (10, 10)
        assert polygon['array'].dtype == bool
        assert polygon['array'].sum() == 25
        assert np.array_equal(polygon['rect'], [0, 0, 4, 4])
        assert polygon['attribs'] is not points.attribs
        polyline = CVATPoints([[0, 0], [4, 4]], 'polyline', imsize=(10, 10))
        assert not polyline.to_Mask_kwargs()['array'].any()
        assert np.array_equal(polyline.to_Mask_kwargs()['rect'], [0, 0, 4, 4])
        with pytest.raises(ValueError, match='Неизвестный тип сегмента: points'):
            CVATPoints([[0, 0], [4, 4]], 'points', imsize=(10, 10)).to_Mask_kwargs()

    def test_to_dfrow_new_and_update(self) -> None:
        """Строка создаётся с нуля или обновляется поверх существующей."""
        points = CVATPoints(
            [[0, 0], [1, 0], [1, 1]],
            'polygon',
            attribs={'custom': 'val', 'label': 'from_attribs'},
        )
        df = points.to_dfrow(frame=5, extra=42)
        assert isinstance(df, pd.DataFrame)
        assert df.shape == (1, 16)
        assert df.loc[0, 'frame'] == 5
        assert df.loc[0, 'label'] == 'from_attribs'
        assert df.loc[0, 'type'] == 'polygon'
        assert df.loc[0, 'rotation'] == 0
        assert df.loc[0, 'attribs'] == {'extra': 42, 'custom': 'val'}
        assert np.array_equal(df.loc[0, 'points'], [0, 0, 1, 0, 1, 1])

        kwargs_row = CVATPoints(SQUARE, attribs={'label': 'car'}).to_dfrow(frame=2)
        assert kwargs_row.loc[0, 'label'] == 'car'
        assert np.array_equal(kwargs_row.loc[0, 'points'], np.array(SQUARE))
        updated = kwargs_row.iloc[0]
        new_row = CVATPoints(
            [[0, 0], [1, 0], [1, 1]],
            'polygon',
            rotation=15,
            rotate_immediately=False,
            attribs={'custom': 'new'},
        ).to_dfrow(dfrow=updated, frame=10, label='new', extra='v')
        assert new_row['label'] == 'new'
        assert new_row['frame'] == 10
        assert new_row['type'] == 'polygon'
        assert new_row['rotation'] == 15
        assert new_row['attribs'] == {'custom': 'new', 'extra': 'v'}
        assert np.array_equal(new_row['points'], [0, 0, 1, 0, 1, 1])
        assert updated['label'] == 'car'
        assert updated['frame'] == 2
        assert updated['attribs'] == {}

    def test_xmlparams_all_types(self) -> None:
        """Параметры XML для эллипса, рамки, полигона и тега."""
        ellipse = CVATPoints(
            [1, 2, 3, 4],
            'ellipse',
            rotation=12.5,
            rotate_immediately=False,
        ).xmlparams()
        assert ellipse[0] == ['ellipse']
        assert ellipse[1] == {
            'rotation': '12.5',
            'cx': '1',
            'cy': '2',
            'rx': '3',
            'ry': '4',
        }
        rect = CVATPoints(
            [3, 4, 1, 2],
            'rectangle',
            rotation=45,
            rotate_immediately=False,
        ).xmlparams()
        assert rect[0] == ['box']
        assert rect[1] == {
            'rotation': '45',
            'xtl': '1',
            'ytl': '2',
            'xbr': '3',
            'ybr': '4',
        }
        polygon = CVATPoints(SQUARE).xmlparams()
        assert polygon[0] == ['polygon']
        assert polygon[1]['points'].startswith('1.000000,1.000000;')
        polyline = CVATPoints([1, 2, 5, 8], 'polyline').xmlparams()
        assert polyline[0] == ['polyline']
        assert 'points' in polyline[1]
        points_type = CVATPoints([1, 2, 5, 8], 'points').xmlparams()
        assert points_type[0] == ['points']
        tag = CVATPoints(
            [1, 1],
            'tag',
            rotation=12.5,
            rotate_immediately=False,
        ).xmlparams()
        assert tag == (['tag'], {'rotation': '12.5'})

    @pytest.mark.parametrize('type_', ['polygon', 'polyline', 'points'])
    def test_xmlparams_open_shapes_round_and_ignore_rotation(
        self,
        type_: str,
    ) -> None:
        """Открытые типы теряют rotation и форматируют координаты %f."""
        args, kwargs = CVATPoints(
            [[0, 0], [1, 2.3456789], [10, 20]],
            type_,
            rotation=30,
            rotate_immediately=False,
        ).xmlparams()
        assert args == [type_]
        assert kwargs == {
            'points': ('0.000000,0.000000;1.000000,2.345679;10.000000,20.000000'),
        }

    def test_xmlparams_unknown_type(self) -> None:
        """Неизвестный тип не имеет XML-параметров."""
        with pytest.raises(ValueError, match='Неизвестный тип'):
            CVATPoints([1, 1], 'weird').xmlparams()

    @pytest.mark.parametrize('type_', ['polygon', 'polyline', 'points'])
    def test_xmlparams_empty_points_raises(self, type_: str) -> None:
        """Пустой контур нельзя экспортировать в XML CVAT."""
        with pytest.raises(ValueError, match='пустой контур'):
            CVATPoints([], type_).xmlparams()

    @pytest.mark.parametrize(
        ('type_', 'points', 'expected'),
        [
            (
                'polygon',
                [[5, 6]],
                ('5.000000,6.000000;5.000000,6.000000;5.000000,6.000000'),
            ),
            (
                'polygon',
                [[1, 2], [3, 4]],
                ('1.000000,2.000000;3.000000,4.000000;3.000000,4.000000'),
            ),
            (
                'polyline',
                [[5, 6]],
                '5.000000,6.000000;5.000000,6.000000',
            ),
            ('points', [[5, 6]], '5.000000,6.000000'),
        ],
    )
    def test_xmlparams_degenerate_polygons_padded(
        self,
        type_: str,
        points: list[list[int]],
        expected: str,
    ) -> None:
        """Короткие полигон и ломаная дополняются повтором для CVAT."""
        args, kwargs = CVATPoints(points, type_).xmlparams()
        assert args == [type_]
        assert kwargs == {'points': expected}


class TestCVATPointsFlips:
    """Отражения и повороты на 90 градусов."""

    @pytest.mark.parametrize('axis', [0, 1])
    def test_flip_rectangle(self, axis: int) -> None:
        """Отражение прямоугольника по каждой оси."""
        points = rectangle((1, 2, 5, 8), imsize=IMSIZE)
        result = points.flip(axis)
        assert result.type == 'rectangle'
        assert result.imsize == IMSIZE

    def test_flip_both_axes(self) -> None:
        """Отражение сразу по двум осям."""
        points = CVATPoints(SQUARE, imsize=IMSIZE)
        result = points.flip({0, 1})
        assert np.array_equal(result.points, [[19, 9], [15, 9], [15, 5], [19, 5]])

    def test_flip_ellipse_polygon_polyline(self) -> None:
        """Отражения эллипса, полигона и ломаной."""
        ellipse = CVATPoints([5, 5, 2, 1], 'ellipse', imsize=IMSIZE).flip(0)
        assert np.array_equal(ellipse.points, [[5, 5], [2, 9]])
        ellipse_lr = CVATPoints([5, 5, 2, 1], 'ellipse', imsize=IMSIZE).flip(1)
        assert np.array_equal(ellipse_lr.points, [[15, 5], [18, 1]])
        polygon = CVATPoints(SQUARE, imsize=IMSIZE).flip(1)
        assert np.array_equal(polygon.points, [[19, 1], [15, 1], [15, 5], [19, 5]])
        polyline = CVATPoints([1, 1, 5, 8], 'polyline', imsize=IMSIZE).flip(0)
        assert np.array_equal(polyline.points, [[1, 9], [5, 2]])

    def test_flip_tag_returns_none(self) -> None:
        """Баг: отражение тега молча возвращает None."""
        assert CVATPoints([1, 1], 'tag', imsize=IMSIZE).flip(0) is None

    def test_flip_explicit_size(self) -> None:
        """Размер можно передать аргументами вместо imsize."""
        points = CVATPoints(SQUARE)
        assert points.flip(0, 10, 20).imsize == (10, 20)

    def test_flip_errors(self) -> None:
        """Неверная ось, отсутствие размера и неизвестный тип."""
        points = CVATPoints(SQUARE, imsize=IMSIZE)
        with pytest.raises(AssertionError):
            points.flip(2)
        with pytest.raises(AssertionError):
            points.flip('x')
        with pytest.raises(ValueError, match='imsize'):
            CVATPoints(SQUARE).flip(0)
        with pytest.raises(ValueError, match='Неизвестный тип'):
            CVATPoints([1, 1], 'weird', imsize=IMSIZE).flip(0)

    def test_fliplr_and_flipud(self) -> None:
        """Горизонтальное и вертикальное отражения — частные случаи flip."""
        points = CVATPoints(SQUARE, imsize=IMSIZE)
        assert np.array_equal(
            points.fliplr().points,
            [[19, 1], [15, 1], [15, 5], [19, 5]],
        )
        assert np.array_equal(points.flipud().points, [[1, 9], [5, 9], [5, 5], [1, 5]])

    @pytest.mark.parametrize('k', [0, 1, 2, 3, 4, -1, -3])
    def test_rot90_rectangle(self, k: int) -> None:
        """Поворот прямоугольника для всех k, включая отрицательные."""
        result = rectangle((1, 2, 5, 8), imsize=IMSIZE).rot90(k)
        assert result.imsize is not None
        assert result.points.shape == (2, 2)

    def test_rot90_types(self) -> None:
        """Поворот эллипса, полигона и тега."""
        ellipse = CVATPoints([5, 5, 2, 1], 'ellipse', imsize=IMSIZE).rot90(1)
        assert np.array_equal(ellipse.points, [[5, 15], [1, 18]])
        ellipse_270 = CVATPoints([5, 5, 2, 1], 'ellipse', imsize=IMSIZE).rot90(3)
        assert np.array_equal(ellipse_270.points, [[5, 5], [9, 2]])
        polygon = CVATPoints(SQUARE, imsize=IMSIZE).rot90(1)
        assert np.array_equal(polygon.points, [[1, 19], [1, 15], [5, 15], [5, 19]])
        polygon_270 = CVATPoints(SQUARE, imsize=IMSIZE).rot90(3)
        assert np.array_equal(polygon_270.points, [[9, 1], [9, 5], [5, 5], [5, 1]])
        tag = CVATPoints([1, 1], 'tag', imsize=IMSIZE)
        assert np.array_equal(tag.rot90(0).points, [[1, 1]])

    def test_rot90_tag_quarter_turn_returns_none(self) -> None:
        """Баг: поворот тега на 90/180/270 молча возвращает None."""
        tag = CVATPoints([1, 1], 'tag', imsize=IMSIZE)
        for k in (1, 2, 3):
            assert tag.rot90(k) is None

    def test_rot90_unknown_type_returns_none(self) -> None:
        """Баг: поворот неизвестного типа на 90 градусов возвращает None."""
        points = CVATPoints([1, 1], 'weird', imsize=IMSIZE)
        assert points.rot90(1) is None

    def test_rot90_explicit_size(self) -> None:
        """Размер можно передать аргументами вместо imsize."""
        result = CVATPoints(SQUARE).rot90(1, 10, 20)
        assert result.imsize == (20, 10)

    def test_rot90_errors(self) -> None:
        """Без размера поворот невозможен."""
        with pytest.raises(ValueError, match='imsize'):
            CVATPoints(SQUARE).rot90(1)

    def test_flip_axis_validation_and_metadata(self) -> None:
        """Оси flip проверяются, а метаданные и частичный imsize сохраняются."""
        points = CVATPoints([[0, 0], [1, 1]], 'polyline')
        assert points.flip(axis=0, height=10, width=20).imsize == (10, 20)
        assert points.flip(axis={0, 1}, height=10, width=20).points.tolist() == [
            [20, 10],
            [19, 9],
        ]

        square = CVATPoints(
            [[1, 2], [6, 8], [3, 4]],
            'polygon',
            rotation=30,
            imsize=(12, 20),
            rotate_immediately=False,
            attribs={'a': 1},
        )
        flipped_lr = square.fliplr()
        assert flipped_lr.points.tolist() == [[19, 2], [14, 8], [17, 4]]
        assert flipped_lr.rotation == -30
        assert flipped_lr.imsize == (12, 20)
        assert flipped_lr.attribs == {'a': 1}

        flipped_ud = square.flipud()
        assert flipped_ud.points.tolist() == [[1, 10], [6, 4], [3, 8]]
        assert flipped_ud.rotation == -30
        assert flipped_ud.imsize == (12, 20)
        assert flipped_ud.attribs == {'a': 1}
        assert square.points.tolist() == [[1, 2], [6, 8], [3, 4]]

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
        assert rect.flip({0, 1}).points.tolist() == [[14, 4], [19, 10]]
        assert rect.flip(0, height=12).imsize == (12, None)
        assert rect.flip(1, width=20).imsize == (None, 20)

        tag = CVATPoints([0, 0], 'tag', imsize=(12, 20))
        assert tag.flip(0) is None
        assert tag.flip() is None
        with pytest.raises(AssertionError):
            rect.flip(2)
        with pytest.raises(AssertionError):
            rect.flip({2})
        with pytest.raises(TypeError, match='not supported between instances'):
            rect.flip([0, 1])

    def test_rot90_exact_branches_and_metadata(self) -> None:
        """rot90 сохраняет rotation и покрывает полигон, тег, точки и weird."""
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
        assert poly.rot90(2).points.tolist() == [[19, 10], [14, 4], [17, 8]]
        assert poly.rot90(3).points.tolist() == [[10, 1], [4, 6], [8, 3]]
        assert poly.rot90(4).points.tolist() == r0.points.tolist()
        assert poly.rot90(-1).points.tolist() == poly.rot90(3).points.tolist()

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


class TestCVATPointsMultiPoly:
    """Расщепление и сшивание многоконтурных полигонов."""

    def test_get_split_inds_non_polygon_and_short(self) -> None:
        """Не-полигон и короткий контур не расщепляются."""
        assert CVATPoints([0, 0, 1, 1], 'rectangle').get_split_inds() == []
        assert CVATPoints([0, 0, 1, 1]).get_split_inds() == []

    def test_get_split_inds_without_duplicates(self) -> None:
        """Обычный квадрат не имеет точек расщепления."""
        result = CVATPoints([0, 0, 10, 0, 10, 10, 0, 10]).get_split_inds()
        assert len(result) == 0

    def test_get_split_inds_with_duplicate(self) -> None:
        """Повтор вершины даёт индекс расщепления."""
        polygon: np.ndarray = np.array([[0, 0], [10, 0], [10, 10], [10, 10], [0, 10]])
        assert np.array_equal(CVATPoints(polygon).get_split_inds(), [3])

    def test_get_split_inds_three_duplicates(self) -> None:
        """Три одинаковые точки подряд расщепляются в одной точке."""
        polygon: np.ndarray = np.array(
            [[0, 0], [10, 0], [10, 10], [10, 10], [10, 10], [0, 10]],
        )
        assert np.array_equal(CVATPoints(polygon).get_split_inds(), [3])

    def test_get_split_inds_four_duplicates(self) -> None:
        """Четыре одинаковые точки подряд делятся на две пары."""
        polygon: np.ndarray = np.array(
            [[0, 0], [10, 0], [10, 10], [10, 10], [10, 10], [10, 10], [0, 10]],
        )
        assert np.array_equal(CVATPoints(polygon).get_split_inds(), [3, 5])

    def test_get_split_inds_long_cyclic_and_identical_runs(self) -> None:
        """Ряды дублей любой длины, включая циклические, делятся на пары."""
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
        assert np.array_equal(quad.get_split_inds(), [4, 6])

        wrap_triple = CVATPoints(
            [[0, 0], [0, 0], [0, 0], [1, 1], [2, 2]],
            'polygon',
        )
        assert np.array_equal(wrap_triple.get_split_inds(), [1])

        wrap_quad = CVATPoints(
            [[0, 0], [0, 0], [0, 0], [0, 0], [1, 1], [2, 2]],
            'polygon',
        )
        assert np.array_equal(wrap_quad.get_split_inds(), [1, 3])

        all_same = CVATPoints([[5, 5]] * 4, 'polygon')
        assert np.array_equal(all_same.get_split_inds(), [1, 3])

        pairs = CVATPoints(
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
        assert np.array_equal(pairs.get_split_inds(), [4, 9])

    def test_split_multipoly_non_polygon(self) -> None:
        """Прямоугольник возвращается одной копией."""
        parts = CVATPoints([0, 0, 1, 1], 'rectangle').split_multipoly()
        assert len(parts) == 1
        assert parts[0].type == 'rectangle'

    def test_split_multipoly_without_duplicates(self) -> None:
        """Обычный полигон возвращается одной копией."""
        parts = CVATPoints([0, 0, 10, 0, 10, 10, 0, 10]).split_multipoly()
        assert len(parts) == 1
        assert parts[0].points.shape == (4, 2)

    def test_split_multipoly_with_duplicates(self) -> None:
        """Два повтора вершин делят контур на две части."""
        polygon: np.ndarray = np.array(
            [[0, 0], [10, 0], [10, 0], [10, 10], [0, 10], [0, 10]],
        )
        parts = CVATPoints(polygon).split_multipoly()
        assert len(parts) == 2
        assert all(part.type == 'polygon' for part in parts)
        assert [part.points.shape for part in parts] == [(2, 2), (2, 2)]

    def test_split_multipoly_applies_rotation(self) -> None:
        """Перед расщеплением поворот применяется к копии."""
        polygon: np.ndarray = np.array(
            [[0, 0], [10, 0], [10, 0], [10, 10], [0, 10], [0, 10]],
        )
        parts = CVATPoints(
            polygon,
            rotation=90,
            rotate_immediately=False,
        ).split_multipoly()
        assert len(parts) == 2
        assert parts[0].rotation == 0

    def test_unite_multipoly_empty(self) -> None:
        """Пустой список контуров даёт None."""
        assert CVATPoints.unite_multipoly([]) is None

    def test_unite_multipoly_single(self) -> None:
        """Один контур копируется как есть."""
        result = CVATPoints.unite_multipoly([[[0, 0], [1, 0], [1, 1]]], imsize=IMSIZE)
        assert result.imsize == IMSIZE
        assert result.points.shape == (3, 2)

    def test_unite_multipoly_multiple(self) -> None:
        """Два контура сшиваются дублированием крайних точек."""
        result = CVATPoints.unite_multipoly(
            [
                [[0, 0], [2, 0], [2, 2], [0, 2]],
                [[10, 10], [12, 10], [12, 12], [10, 12]],
            ],
        )
        assert result.points.shape == (10, 2)

    def test_unite_multipoly_degenerate_single_points(self) -> None:
        """Одноточечные контуры сохраняются и сшиваются с обычными."""
        both_single = CVATPoints.unite_multipoly(
            [[[5, 5]], [[7, 7]]],
            imsize=(10, 10),
        )
        assert both_single is not None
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
        """Длинные ряды дублей не теряют одноточечные контуры."""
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

    def test_distance_matrix_and_nearest_points(self) -> None:
        """Матрица расстояний и ближайшие точки внутри и между контурами."""
        matrix = CVATPoints._distance_sqr_matrix(  # noqa: SLF001
            np.array([[0, 0]]),
            np.array([[3, 4], [0, 0]]),
        )
        assert matrix.shape == (1, 2)
        assert matrix[0, 0] == 25
        nearest = CVATPoints._nearest_points  # noqa: SLF001
        assert nearest(np.array([[0, 0], [1, 0], [5, 5]])) == (
            1,
            1,
            0,
        )
        assert nearest(
            np.array([[0, 0], [1, 0]]),
            np.array([[3, 4], [0, 0]]),
        ) == (0, 1, 0)

    def test_smart_fuse_multipoly_non_polygon(self) -> None:
        """Не-полигон возвращается копией."""
        result = CVATPoints([0, 0, 1, 1], 'rectangle').smart_fuse_multipoly()
        assert result.type == 'rectangle'

    def test_smart_fuse_multipoly_single_contour(self) -> None:
        """Один контур возвращается без сшивания."""
        result = CVATPoints([0, 0, 10, 0, 10, 10, 0, 10]).smart_fuse_multipoly()
        assert result.points.shape == (4, 2)

    def test_smart_fuse_multipoly_multiple_contours(self) -> None:
        """Два контура сшиваются перемычками в один."""
        multi = CVATPoints.unite_multipoly(
            [
                [[0, 0], [2, 0], [2, 2], [0, 2]],
                [[10, 10], [12, 10], [12, 12], [10, 12]],
            ],
        )
        result = multi.smart_fuse_multipoly()
        assert result.type == 'polygon'
        assert result.points.shape == (10, 2)

    def test_smart_fuse_multipoly_three_contours(self) -> None:
        """Три контура соединяются последовательными перемычками."""
        multi = CVATPoints.unite_multipoly(
            [
                [[0, 0], [2, 0], [2, 2], [0, 2]],
                [[10, 10], [12, 10], [12, 12], [10, 12]],
                [[20, 20], [22, 20], [22, 22], [20, 22]],
            ],
        )
        result = multi.smart_fuse_multipoly()
        assert result.type == 'polygon'
        assert result.points.shape == (16, 2)

    def test_smart_fuse_single_point_on_contour_vertex(self) -> None:
        """Одноточечный контур на вершине сохраняется при smart fuse."""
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

    def test_smart_fuse_multipoly_without_parts_returns_none(self) -> None:
        """Защитная ветка: если split_multipoly вернул None, то и результат None."""
        points = CVATPoints(SQUARE)
        points.split_multipoly = lambda: None
        assert points.smart_fuse_multipoly() is None

    def test_fuse_multipoly_non_polygon(self) -> None:
        """Не-полигон возвращается копией."""
        result = CVATPoints([0, 0, 1, 1], 'rectangle').fuse_multipoly()
        assert result.type == 'rectangle'

    def test_fuse_multipoly_removes_duplicates(self) -> None:
        """Повторяющиеся подряд точки удаляются."""
        polygon: np.ndarray = np.array([[0, 0], [0, 0], [1, 0], [1, 1]])
        result = CVATPoints(polygon).fuse_multipoly()
        assert np.array_equal(result.points, [[0, 0], [1, 0], [1, 1]])

    def test_fuse_multipoly_without_duplicates(self) -> None:
        """Контур без повторов не меняется."""
        polygon: np.ndarray = np.array([[0, 0], [1, 0], [1, 1]])
        result = CVATPoints(polygon).fuse_multipoly()
        assert np.array_equal(result.points, polygon)

    def test_fuse_multipoly_degenerate_contours(self) -> None:
        """Одноточечный, парный и пустой контуры сохраняют форму."""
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

        empty = CVATPoints([], 'polygon').fuse_multipoly()
        assert empty.type == 'polygon'
        assert empty.points.shape == (0, 2)

    def test_get_split_inds_all_nonpolygon_types(self) -> None:
        """Get_split_inds пуст для всех не-полигональных типов и коротких."""
        for type_ in ('rectangle', 'polyline', 'ellipse', 'points', 'tag'):
            poly = CVATPoints([[0, 0], [1, 0], [2, 2]], type_)
            assert poly.get_split_inds() == []

        assert CVATPoints([], 'polygon').get_split_inds() == []
        assert CVATPoints([[0, 0]], 'polygon').get_split_inds() == []
        short = CVATPoints([[0, 0], [0, 0], [1, 1]], 'polygon')
        assert short.get_split_inds() == []

    def test_split_multipoly_non_polygon_types_and_metadata(self) -> None:
        """Не-полигоны всех типов возвращаются копией с метаданными."""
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

    def test_split_multipoly_duplicates_and_rotation_metadata(self) -> None:
        """split_multipoly режет дубли и применяет rotation к копии."""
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

    def test_unite_multipoly_metadata_and_exact_points(self) -> None:
        """unite_multipoly сохраняет kwargs и восстанавливается split."""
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

    def test_fuse_multipoly_removes_closing_duplicates_and_metadata(self) -> None:
        """fuse_multipoly убирает подряд идущие и замыкающие дубли."""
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


class TestCVATPointsConstructors:
    """Создание контуров из масок, рамок и строк датафрейма."""

    def test_from_mask_uint8(self) -> None:
        """Маска uint8 векторизуется в контур с размером изображения."""
        mask = filled_mask(boxes=[(2, 2, 6, 6), (10, 10, 16, 16)])
        points = CVATPoints.from_mask(mask)
        assert points.type == 'polygon'
        assert points.imsize == (20, 20)
        assert points.points.shape == (10, 2)

    def test_from_mask_object_keeps_attribs(self) -> None:
        """Маска-объект передаёт свои атрибуты контуру."""
        mask = Mask(filled_mask(boxes=[(1, 1, 5, 5)]) > 0, attribs={'label': 'car'})
        points = CVATPoints.from_mask(mask)
        assert points.attribs == {'label': 'car'}

    def test_from_mask_empty(self) -> None:
        """Пустая маска даёт None."""
        assert CVATPoints.from_mask(np.zeros((10, 10), np.uint8)) is None

    def test_from_mask_not_an_image(self) -> None:
        """Не-массив передаётся в OpenCV и отвергается им."""
        with pytest.raises(cv2.error):
            CVATPoints.from_mask('not a mask')

    def test_from_mask_bool(self) -> None:
        """Bool-маска приводится к uint8 и векторизуется."""
        points = CVATPoints.from_mask(filled_mask(boxes=[(1, 1, 5, 5)]) > 0)
        assert points.type == 'polygon'
        assert points.imsize == (20, 20)
        assert len(points) == 4

    @pytest.mark.parametrize(
        'mode',
        [
            cv2.CHAIN_APPROX_NONE,
            cv2.CHAIN_APPROX_SIMPLE,
            cv2.CHAIN_APPROX_TC89_L1,
            cv2.CHAIN_APPROX_TC89_KCOS,
        ],
    )
    def test_from_mask_single_pixel_keeps_point(self, mode: int) -> None:
        """Одиночный пиксель даёт одноточечный контур при любом режиме."""
        mask: np.ndarray = np.zeros((12, 12), np.uint8)
        mask[3, 3] = 255
        result = CVATPoints.from_mask(mask, mode)
        assert result is not None
        assert result.type == 'polygon'
        assert result.points.tolist() == [[3, 3]]
        assert result.imsize == (12, 12)

    def test_from_mask_two_single_pixels_form_multipoly(self) -> None:
        """Два одиночных пикселя сохраняются как два контура."""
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
        """Одиночная точка рядом с квадратом остаётся отдельным контуром."""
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
        """SIMPLE и TC89 по-разному упрощают диагональные пиксели."""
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
        """Одноточечный контур в длинном ряду дублей сохраняется и рисуется."""
        mask: np.ndarray = np.zeros((4, 4), np.uint8)
        mask[0, 1] = 255
        mask[1, 1] = 255
        mask[1, 2] = 255
        mask[2, 0] = 255
        mask[2, 2] = 255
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
        """Smart fuse маски с совпадающей точкой оставляет два контура."""
        mask: np.ndarray = np.zeros((4, 4), np.uint8)
        mask[0, 1] = 255
        mask[0, 2] = 255
        mask[1, 0] = 255
        mask[1, 2] = 255
        mask[2, 1] = 255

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

    def test_from_bbox_variants(self) -> None:
        """Рамка создаётся из списка, BBox и формата xyxy."""
        points = CVATPoints.from_bbox([1, 2, 3, 4])
        assert points.type == 'rectangle'
        assert np.array_equal(points.points, [[1, 2], [4, 6]])
        bbox = BBox([1, 2, 5, 6], attribs={'label': 'car'})
        assert CVATPoints.from_bbox(bbox).attribs == {'label': 'car'}
        assert np.array_equal(
            CVATPoints.from_bbox([1, 2, 5, 6], format='xyxy').points,
            [[1, 2], [5, 6]],
        )

    def test_from_bbox_bad_format(self) -> None:
        """Неизвестный формат рамки отвергается."""
        with pytest.raises(ValueError, match='Неподдерживаемый формат'):
            CVATPoints.from_bbox([1, 2, 3, 4], format='bad')

    def test_from_yolobbox(self) -> None:
        """YOLO-рамка переводится в абсолютные координаты."""
        points = CVATPoints.from_yolobbox(0.5, 0.5, 0.2, 0.4, (100, 200))
        assert np.allclose(points.points, [[80, 30], [120, 70]])

    def test_from_yoloseg(self) -> None:
        """YOLO-сегмент без размера и с размером изображения."""
        assert np.array_equal(
            CVATPoints.from_yoloseg([1, 2, 3, 4]).points,
            [[1, 2], [3, 4]],
        )
        scaled = CVATPoints.from_yoloseg([0.5, 0.5, 1.0, 1.0], (100, 200))
        assert np.array_equal(scaled.points, [[100, 50], [200, 100]])
        assert scaled.imsize == (100, 200)

    def test_from_dfrow(self) -> None:
        """Строка датафрейма превращается в контур с атрибутами."""
        raw = {
            'points': [1, 1, 2, 1, 2, 2],
            'type': 'polygon',
            'rotation': 0.0,
            'label': 'car',
            'frame': 3,
        }
        points = CVATPoints.from_dfrow(raw)
        assert points.attribs == {'label': 'car', 'frame': 3}
        assert points.points.shape == (3, 2)

    def test_from_dfrow_without_immediate_rotation(self) -> None:
        """Флаг rotate_immediately передаётся в конструктор."""
        raw = {'points': SQUARE, 'type': 'polygon', 'rotation': 90.0}
        points = CVATPoints.from_dfrow(raw, rotate_immediately=False)
        assert points.rotation == 90

    def test_reducepoly_empty(self) -> None:
        """Пустой контур возвращается копией."""
        result = CVATPoints(np.zeros((0, 2))).reducepoly()
        assert result.points.shape == (0, 2)

    def test_reducepoly_single_contour(self) -> None:
        """Упрощение одного контура уменьшает число вершин."""
        polygon: np.ndarray = np.array(
            [[0, 0], [10, 0], [10, 10], [5, 10], [0, 10]],
            float,
        )
        result = CVATPoints(polygon).reducepoly(0.1)
        assert result.points.shape[0] <= polygon.shape[0]

    def test_reducepoly_too_coarse_returns_copy(self) -> None:
        """Слишком большой epsilon оставляет исходный контур."""
        polygon: np.ndarray = np.array(
            [[0, 0], [10, 0], [10, 10], [5, 10], [0, 10]],
            float,
        )
        result = CVATPoints(polygon).reducepoly(100)
        assert np.array_equal(result.points, polygon)

    def test_reducepoly_multipoly(self) -> None:
        """Составной контур упрощается по частям и сшивается обратно."""
        multi = CVATPoints.unite_multipoly(
            [
                [[0, 0], [2, 0], [2, 2], [0, 2]],
                [[10, 10], [12, 10], [12, 12], [10, 12]],
            ],
        )
        result = multi.reducepoly(0.1)
        assert result.type == 'polygon'
        assert result.points.shape == (10, 2)

    def test_yoloseg(self) -> None:
        """Многоугольник переводится в относительные координаты YOLO."""
        result = CVATPoints([1, 1, 5, 1, 5, 5], imsize=IMSIZE).yoloseg()
        assert np.allclose(result, [0.05, 0.1, 0.25, 0.1, 0.25, 0.5])
        rect = rectangle((1, 2, 5, 8), imsize=IMSIZE).yoloseg()
        assert rect.shape == (8,)
        explicit = rectangle((1, 2, 5, 8)).yoloseg(10, 20)
        assert np.allclose(explicit, rect)

    def test_yoloseg_without_imsize(self) -> None:
        """Без размера изображения YOLO-сегментация невозможна."""
        with pytest.raises(ValueError, match='imsize'):
            CVATPoints([1, 1, 2, 2]).yoloseg()

    def test_from_bbox_options_and_format_override(self) -> None:
        """from_bbox принимает imsize/format и отвергает неизвестный формат."""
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

    def test_from_yolobbox_absolute_and_metadata(self) -> None:
        """from_yolobbox возвращает прямоугольник с imsize."""
        result = CVATPoints.from_yolobbox(0.5, 0.5, 0.2, 0.4, (10, 20))
        assert result.type == 'rectangle'
        assert result.points.tolist() == [[8.0, 3.0], [12.0, 7.0]]
        assert result.imsize == (10, 20)

    def test_from_yoloseg_variants_dtype_and_empty(self) -> None:
        """from_yoloseg поддержан для плоских/вложенных входов и пустого."""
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

    def test_from_dfrow_full_fields_series_and_rotation(self) -> None:
        """from_dfrow читает все поля и применяет/откладывает rotation."""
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
        assert from_series.attribs == {
            'label': 'cat',
            'group': 2,
            'occluded': True,
        }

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

    def test_reducepoly_requires_polygon_and_metadata_copy(self) -> None:
        """Reducepoly проверяет тип и сохраняет метаданные коротких копий."""
        for type_ in ('rectangle', 'polyline'):
            poly = CVATPoints([[0, 0], [1, 0], [1, 1]], type_)
            with pytest.raises(AssertionError):
                poly.reducepoly()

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

    def test_reducepoly_exact_single_and_multipoly_metadata(self) -> None:
        """Reducepoly даёт точный контур и метаданные для одного/множества."""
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

    def test_yoloseg_tag_ellipse_and_errors(self) -> None:
        """Yoloseg покрывает тег/эллипс и все ветки ошибок."""
        tag = CVATPoints([0, 0], 'tag', imsize=(10, 20), rotate_immediately=False)
        assert np.allclose(
            tag.yoloseg(),
            [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
        )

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


class TestCVATPointsDrawing:
    """Отрисовка контуров и показ изображения."""

    def test_draw_polygon_without_imsize(self) -> None:
        """Без imsize изображение строится по размеру контура."""
        image = CVATPoints(SQUARE).draw()
        assert image.shape == (5, 5)

    def test_draw_polygon_with_imsize(self) -> None:
        """С imsize изображение имеет заданный размер."""
        assert CVATPoints(SQUARE, imsize=IMSIZE).draw().shape == IMSIZE

    def test_draw_filled_outline_and_alpha(self) -> None:
        """Заливка, контур и полупрозрачность дают изображение."""
        points = CVATPoints(SQUARE, imsize=IMSIZE)
        assert points.draw(thickness=-1)[3, 3] == 255
        assert points.draw(thickness=1).shape == IMSIZE
        assert points.draw(thickness=0).shape == IMSIZE
        assert points.draw(alpha=0.5).shape == IMSIZE

    def test_draw_on_given_image(self) -> None:
        """Готовая картинка копируется и не меняется на месте."""
        image: np.ndarray = np.zeros(IMSIZE, np.uint8)
        points = CVATPoints(SQUARE, imsize=IMSIZE)
        result = points.draw(image)
        assert result.shape == IMSIZE
        assert image.sum() == 0

    def test_draw_empty_contour(self) -> None:
        """Пустой контур не меняет изображение."""
        points = CVATPoints(np.zeros((0, 2)), imsize=IMSIZE)
        assert points.draw().shape == IMSIZE

    def test_draw_start_point(self) -> None:
        """Обводка первой вершины рисуется для всех частей контура."""
        points = CVATPoints(SQUARE, imsize=IMSIZE)
        assert points.draw(show_start_point=True).shape == IMSIZE

    def test_draw_rectangle(self) -> None:
        """Прямоугольник рисуется контуром и подписью на цветном изображении."""
        points = rectangle((1, 1, 5, 5), imsize=IMSIZE)
        assert points.draw().shape == IMSIZE
        assert points.draw(thickness=0).shape == IMSIZE
        color_image: np.ndarray = np.zeros((*IMSIZE, 3), np.uint8)
        assert points.draw(color_image, caption='x').shape == (*IMSIZE, 3)

    def test_draw_ellipse(self) -> None:
        """Эллипс рисуется по центру и радиусам."""
        points = CVATPoints([5, 5, 2, 1], 'ellipse', imsize=IMSIZE)
        assert points.draw().shape == IMSIZE
        assert points.draw(thickness=0).shape == IMSIZE

    def test_draw_points(self) -> None:
        """Облако точек рисуется только при положительной толщине."""
        points = CVATPoints([1, 1, 5, 5], 'points', imsize=IMSIZE)
        assert points.draw(thickness=2).shape == IMSIZE
        assert points.draw(thickness=0).shape == IMSIZE
        color_image: np.ndarray = np.zeros((*IMSIZE, 3), np.uint8)
        assert points.draw(color_image, caption='x').shape == (*IMSIZE, 3)

    def test_draw_polyline(self) -> None:
        """Ломаная линия рисуется без заливки."""
        points = CVATPoints([1, 1, 5, 5], 'polyline', imsize=IMSIZE)
        assert points.draw().shape == IMSIZE

    def test_draw_rotated_polygon(self) -> None:
        """Перед отрисовкой применяется записанный поворот."""
        points = CVATPoints([1, 1, 5, 1, 5, 5], rotation=15)
        assert points.draw().shape == (5, 4)

    def test_draw_stored_rotation(self) -> None:
        """Угол, не применённый в конструкторе, применяется при отрисовке."""
        points = CVATPoints([1, 1, 5, 1, 5, 5], rotation=90, rotate_immediately=False)
        assert points.draw().shape == (5, 5)

    def test_draw_fill_error_is_reraised(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Ошибка fillPoly печатает состояние и пробрасывается дальше."""

        def fail_fill(*_args: Any, **_kwargs: Any) -> None:
            msg = 'fill failed'
            raise RuntimeError(msg)

        monkeypatch.setattr(cvat.cv2, 'fillPoly', fail_fill)
        points = CVATPoints(SQUARE, imsize=IMSIZE)
        with pytest.raises(RuntimeError, match='fill failed'):
            points.draw(thickness=-1)

    def test_draw_caption_on_gray_image_fails(self) -> None:
        """Баг: подпись на двумерном изображении роняет put_text_carefully."""
        points = CVATPoints(SQUARE, imsize=IMSIZE)
        with pytest.raises(ValueError, match='broadcast'):
            points.draw(caption='x')

    def test_draw_unknown_type(self) -> None:
        """Неизвестный тип контура не рисуется."""
        with pytest.raises(ValueError, match='Неизвестный тип контура'):
            CVATPoints([1, 1], 'weird', imsize=IMSIZE).draw()

    def test_draw_auto_image_shift_and_empty_contours(self) -> None:
        """Draw сам подбирает холст, сдвигает отрицательные координаты и пуст."""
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

        with pytest.raises(ValueError, match='zero-size array'):
            CVATPoints([], 'polygon').draw()
        black = CVATPoints([], 'polygon', imsize=(6, 8)).draw()
        assert black.shape == (6, 8)
        assert np.count_nonzero(black) == 0
        source: np.ndarray = np.zeros((4, 5), np.uint8)
        copied = CVATPoints([], 'polygon').draw(img=source)
        assert copied is not source
        assert np.array_equal(copied, source)

    def test_draw_polygon_colors_thickness_and_alpha(self) -> None:
        """Draw полигона учитывает цвет, толщину и полупрозрачность."""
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

    def test_draw_polyline_and_all_shape_specifics(self) -> None:
        """Draw полилинии, прямоугольника, эллипса и точек различает режимы."""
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
        with_start = multi.draw(
            img=img,
            color=255,
            thickness=1,
            show_start_point=True,
        )
        assert np.count_nonzero(with_start) > np.count_nonzero(no_start)

        rect = CVATPoints([10, 10, 25, 20], 'rectangle', imsize=(60, 60))
        assert np.count_nonzero(rect.draw(img=img, color=255, thickness=0)) == 0
        rect_outline = rect.draw(img=img, color=255, thickness=1)
        rect_filled = rect.draw(img=img, color=255, thickness=-1)
        assert np.count_nonzero(rect_outline) > 0
        assert np.count_nonzero(rect_filled) > np.count_nonzero(rect_outline)
        rect_start = rect.draw(
            img=img,
            color=255,
            thickness=1,
            show_start_point=True,
        )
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

    def test_draw_caption_all_types_and_fill_error_output(
        self,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Caption работает для всех типов, а ошибка fillPoly печатает параметры."""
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

        for type_ in ('tag', 'weird'):
            poly = CVATPoints([[1, 1], [2, 2]], type_, imsize=(10, 10))
            with pytest.raises(
                ValueError,
                match=f'Неизвестный тип контура "{type_}"!',
            ):
                poly.draw()

        poly = CVATPoints([[1, 1], [3, 1], [3, 3]], 'polygon', imsize=(5, 5))

        def fail_fill(*_args: Any, **_kwargs: Any) -> None:
            msg = 'boom'
            raise RuntimeError(msg)

        monkeypatch.setattr(cvat.cv2, 'fillPoly', fail_fill)
        with pytest.raises(RuntimeError, match='boom'):
            poly.draw(
                img=np.zeros((5, 5), np.uint8),
                color=7,
                thickness=-1,
            )
        captured = capsys.readouterr()
        assert '(5, 5)' in captured.out
        assert '7' in captured.out

    def test_show(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Show передаёт изображение в pyplot и выключает оси."""
        calls = []
        monkeypatch.setattr(
            cvat.plt,
            'imshow',
            lambda image, **_kwargs: calls.append(('imshow', image.shape)),
        )
        monkeypatch.setattr(
            cvat.plt,
            'axis',
            lambda *args, **_kwargs: calls.append(('axis', args)),
        )
        CVATPoints(SQUARE, imsize=IMSIZE).show()
        assert calls == [('imshow', IMSIZE), ('axis', (False,))]

    def test_obj2dfrow_bbox(self) -> None:
        """BBox превращается в строку прямоугольника."""
        df = obj2dfrow(BBox([1, 2, 5, 6], attribs={'label': 'car'}))
        assert df.loc[0, 'type'] == 'rectangle'
        assert df.loc[0, 'label'] == 'car'
        assert np.array_equal(df.loc[0, 'points'], [1, 2, 5, 6])

    def test_obj2dfrow_mask(self) -> None:
        """Mask превращается в строку многоугольника."""
        mask = Mask(filled_mask(boxes=[(1, 1, 5, 5)]) > 0, attribs={'label': 'car'})
        df = obj2dfrow(mask)
        assert df.loc[0, 'type'] == 'polygon'
        assert df.loc[0, 'label'] == 'car'

    def test_obj2dfrow_bad_type(self) -> None:
        """Неподдерживаемый объект вызывает TypeError."""
        with pytest.raises(TypeError, match='Неподдерживаемый тип'):
            obj2dfrow('not an object')


# ---------------------------------------------------------------------------
# Метки CVAT
# ---------------------------------------------------------------------------


class TestCVATLabelSVG:
    """SVG-описание элементов метки."""

    def test_element_parses_types(self) -> None:
        """Целые и вещественные атрибуты преобразуются, прочие — строки."""
        element = CVATLabelSVGElement(
            '<circle data-element-id="3" cx="1.5" fill="red"/>',
        )
        assert element.name == 'circle'
        assert element.dict == {'data-element-id': 3, 'cx': 1.5, 'fill': 'red'}

    def test_element_to_str(self) -> None:
        """Экспорт элемента обратно в строку XML."""
        element = CVATLabelSVGElement(
            '<circle data-element-id="3" cx="1.5" fill="red"/>',
        )
        assert element.to_str() == (
            '<circle data-element-id="3" cx="1.5" fill="red" />'
        )

    def test_empty_svg(self) -> None:
        """Пустой SVG даёт пустой список элементов и пустую строку."""
        svg = CVATLabelSVG('')
        assert svg.elems == []
        assert svg.to_str() == ''

    def test_multiline_svg_roundtrip(self) -> None:
        """Многострочный SVG разбирается и собирается обратно."""
        svg = '<circle data-element-id="1" cx="1.5"/>\n<rect x1="2"/>'
        parsed = CVATLabelSVG(svg)
        assert [elem.name for elem in parsed.elems] == ['circle', 'rect']
        assert parsed.to_str() == (
            '<circle data-element-id="1" cx="1.5" />\n<rect x1="2.0" />'
        )

    def test_parses_all_numeric_attribute_sets(self) -> None:
        """Все целые и вещественные ключи преобразуются, прочие строки."""
        xml = (
            '<node data-element-id="1" data-label-id="2" data-node-id="3" '
            'data-node-from="4" data-node-to="5" cx="1.5" cy="2.5" r="3.5" '
            'x1="4.5" x2="5.5" y1="6.5" y2="7.5" fill="red"/>'
        )
        elem = CVATLabelSVGElement(xml)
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

    def test_element_without_attributes(self) -> None:
        """Элемент без атрибутов даёт пустой словарь и самозакрывающийся тег."""
        elem = CVATLabelSVGElement('<g/>')
        assert elem.name == 'g'
        assert elem.dict == {}
        assert elem.to_str() == '<g />'


class TestCVATLabel:
    """Одна CVAT-метка."""

    def test_from_string(self) -> None:
        """Строка превращается в метку с цветом по умолчанию."""
        label = CVATLabel('car')
        assert label.name == 'car'
        assert label.color == '#ff0000'
        assert label.type == 'any'
        assert label.attributes == []
        assert str(label) == 'car'

    def test_from_dict(self) -> None:
        """Словарь сохраняет обязательные и избыточные поля."""
        label = CVATLabel(
            {
                'name': 'car',
                'color': '#ff0000',
                'type': 'any',
                'id': 1,
                'has_parent': False,
                'attributes': [{'name': 'a'}],
            },
        )
        assert label.id == 1
        assert label.has_parent is False
        assert label.parent_id is None
        assert label.to_dict() == {
            'name': 'car',
            'color': '#ff0000',
            'type': 'any',
            'attributes': [{'name': 'a'}],
        }

    def test_from_object_with_to_dict(self) -> None:
        """Объект с методом to_dict тоже принимается."""

        class FakeLabel:
            def to_dict(self) -> Any:
                return {'name': 'fake', 'color': '#00ff00', 'type': 'any'}

        assert CVATLabel(FakeLabel()).name == 'fake'

    def test_unknown_key_raises(self) -> None:
        """Незнакомое поле метки вызывает ValueError со списком полей."""
        with pytest.raises(ValueError, match='zzz'):
            CVATLabel({'name': 'x', 'color': '#fff', 'type': 'any', 'zzz': 1})

    def test_missing_required_key_raises(self) -> None:
        """Без обязательного поля словарь не принимается."""
        with pytest.raises(KeyError):
            CVATLabel({'name': 'x'})

    def test_rgb_getter_and_setters(self) -> None:
        """Цвет читается и задаётся списком, float-каналами и скаляром."""
        label = CVATLabel('car')
        assert label.rgb == (255, 0, 0)
        label.rgb = [1, 2, 3]
        assert label.color == '#010203'
        label.rgb = [0.5, 0.25, 0.0]
        assert label.color == '#7f3f00'
        label.rgb = 128
        assert label.color == '#808080'

    def test_rgb_float_out_of_range(self) -> None:
        """Вещественные каналы вне [0, 1] запрещены."""
        label = CVATLabel('car')
        with pytest.raises(AssertionError):
            label.rgb = [2.0, 0, 0]

    def test_to_dict_with_svg_and_sublabels(self) -> None:
        """SVG и подметки сериализуются в словаре."""
        label = CVATLabel(
            {
                'name': 'x',
                'color': '#fff',
                'type': 'any',
                'svg': '<circle data-element-id="1" cx="1.5"/>',
                'sublabels': [{'name': 's', 'color': '#000', 'type': 'any'}],
            },
        )
        result = label.to_dict()
        assert result['svg'] == '<circle data-element-id="1" cx="1.5" />'
        assert result['sublabels'] == [{'name': 's', 'color': '#000', 'type': 'any'}]

    def test_to_dict_skips_empty_values(self) -> None:
        """Пустые необязательные поля не попадают в словарь."""
        result = CVATLabel('car').to_dict()
        assert 'svg' not in result
        assert 'sublabels' not in result

    def test_defaults_and_full_dict_fields(self) -> None:
        """Метка хранит defaults, а словарь — все известные поля."""
        label = CVATLabel('cat')
        assert label.name == 'cat'
        assert label.color == '#ff0000'
        assert label.type == 'any'
        assert label.attributes == []
        assert label.sublabels.names() == []
        assert label.svg.to_str() == ''
        assert label.id is None
        assert label.parent_id is None
        assert label.has_parent is None

        full = CVATLabel(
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
        assert full.name == 'root'
        assert full.color == '#010203'
        assert full.type == 'rectangle'
        assert full.attributes == [{'name': 'attr'}]
        assert full.sublabels.names() == ['child']
        assert full.svg.to_str() == '<rect data-element-id="1" />'
        assert full.id == 10
        assert full.parent_id == 2
        assert full.has_parent is True

    def test_unknown_key_exact_error(self) -> None:
        """Неожиданное поле перечисляется в сообщении ValueError."""
        with pytest.raises(ValueError, match='неожиданные поля') as exc_info:
            CVATLabel(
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

    def test_rgb_conversions_and_out_of_range(self) -> None:
        """RGB принимает tuple/float-скаляр и отвергает каналы вне [0, 1]."""
        label = CVATLabel('cat')
        label.rgb = [0.5, 1.0, 128]
        assert label.color == '#7fff80'
        assert label.rgb == (127, 255, 128)
        label.rgb = (0.0, 0, 1.0)
        assert label.color == '#0000ff'
        label.rgb = 85
        assert label.color == '#555555'
        label.rgb = 0.5
        assert label.color == '#7f7f7f'
        for channel in (1.5, -0.1):
            with pytest.raises(AssertionError):
                label.rgb = channel

    def test_to_dict_ignores_args_and_includes_non_empty(self) -> None:
        """to_dict возвращает полный словарь и игнорирует переданные kwargs."""
        label = CVATLabel(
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


class _CVATLabelsWithEmptySublabels(CVATLabels):
    """Набор меток, у копий которого подметки заменены на пустой список."""

    def copy(self) -> CVATLabels:
        """Копирует метки, делая подметки ложными для проверки ветки."""
        copied = super().copy()
        for label in copied:
            label.sublabels = []
        return copied


class TestCVATLabels:
    """Набор CVAT-меток."""

    def test_from_strings_assigns_colors(self) -> None:
        """Строки становятся метками с разными автоматическими цветами."""
        labels = CVATLabels(['a', 'b'])
        assert labels.names() == ['a', 'b']
        assert labels.labels[0].color == '#ff0000'
        assert labels.labels[1].color == '#00ffff'

    def test_from_dicts_keeps_colors(self) -> None:
        """Словари сохраняют заданные цвета."""
        labels = CVATLabels([{'name': 'a', 'color': '#123456', 'type': 'any'}])
        assert labels.to_dicts() == [{'name': 'a', 'color': '#123456', 'type': 'any'}]

    def test_mixed_strings_and_dicts_keep_colors(self) -> None:
        """Смешанный набор не перекрашивает метки."""
        labels = CVATLabels(['a', {'name': 'b', 'color': '#00ff00', 'type': 'any'}])
        assert [label.color for label in labels] == ['#ff0000', '#00ff00']

    def test_from_json_file(self, tmp_path: Path) -> None:
        """Строка-путь к json-файлу загружает метки оттуда."""
        path = tmp_path / 'labels.json'
        path.write_text(
            json.dumps(
                [
                    {'name': 'a', 'color': '#000000', 'type': 'any'},
                ],
            ),
            encoding='utf-8',
        )
        assert CVATLabels(str(path)).names() == ['a']

    def test_bad_file_extension_raises(self) -> None:
        """Строка с неподдерживаемым расширением отвергается."""
        with pytest.raises(AssertionError):
            CVATLabels('labels.txt')

    def test_iteration_and_attributes(self) -> None:
        """Итерация и проброс атрибутов к списку меток."""
        labels = CVATLabels(['a', 'b'])
        assert [label.name for label in labels] == ['a', 'b']
        assert labels.append == labels.labels.append
        assert next(iter(labels)).name == 'a'

    def test_next_fails(self) -> None:
        """Баг: __next__ вызывает next() у списка, а не у итератора."""
        with pytest.raises(TypeError):
            next(CVATLabels(['a']))

    def test_radio_buttons_kwargs(self) -> None:
        """Аргументы радиокнопки содержат имена и описание."""
        assert CVATLabels(['a']).get_ipy_radio_buttons_kwargs('Класс') == {
            'options': ['a'],
            'description': 'Класс',
        }

    def test_sort_labels_and_sublabels(self) -> None:
        """Сортировка по имени рекурсивно сортирует подметки."""
        labels = CVATLabels(
            [
                {'name': 'b', 'color': '#000000', 'type': 'any'},
                {
                    'name': 'a',
                    'color': '#000000',
                    'type': 'any',
                    'sublabels': [
                        {'name': 'z', 'color': '#000000', 'type': 'any'},
                        {'name': 'b', 'color': '#000000', 'type': 'any'},
                    ],
                },
            ],
        )
        sorted_labels = labels.sort()
        assert sorted_labels.names() == ['a', 'b']
        assert sorted_labels.labels[0].sublabels.names() == ['b', 'z']

    def test_sort_handles_falsy_sublabels(self) -> None:
        """Ложные подметки пропускаются без вызова sort."""
        labels = _CVATLabelsWithEmptySublabels(['b', 'a'])
        assert labels.sort().names() == ['a', 'b']

    def test_copy_is_deep(self) -> None:
        """Копия набора не делит вложенные атрибуты с оригиналом."""
        original = CVATLabels(
            [
                {
                    'name': 'a',
                    'color': '#000000',
                    'type': 'any',
                    'attributes': [{'name': 'x'}],
                },
            ],
        )
        copy = original.copy()
        copy.labels[0].attributes.append({'name': 'y'})
        assert original.labels[0].attributes == [{'name': 'x'}]

    def test_init_jsonl_tuple_set_mixed_and_empty(
        self,
        tmp_path: Path,
    ) -> None:
        """CVATLabels читает jsonl и принимает tuple/set/смешанные входы."""
        path = tmp_path / 'labels.jsonl'
        lines = [
            {'name': 'b', 'color': '#111111', 'type': 'any'},
            {'name': 'a', 'color': '#222222', 'type': 'rectangle'},
        ]
        path.write_text(
            '\n'.join(json.dumps(line) for line in lines),
            encoding='utf-8',
        )
        jsonl_labels = CVATLabels(str(path))
        assert jsonl_labels.names() == ['b', 'a']
        assert jsonl_labels.to_dicts() == lines

        tuple_labels = CVATLabels(
            ({'name': 'a', 'color': '#010203', 'type': 'any'},),
        )
        assert tuple_labels.to_dicts() == [
            {'name': 'a', 'color': '#010203', 'type': 'any'},
        ]

        set_labels = CVATLabels({'b', 'a'})
        assert sorted(set_labels.names()) == ['a', 'b']
        assert {item['color'] for item in set_labels.to_dicts()} == {
            '#ff0000',
            '#00ffff',
        }

        mixed = CVATLabels(
            [
                'plain',
                {'name': 'dict', 'color': '#010203', 'type': 'rectangle'},
            ],
        )
        assert mixed.names() == ['plain', 'dict']
        assert mixed.to_dicts()[0]['color'] == '#ff0000'
        assert mixed.to_dicts()[1]['color'] == '#010203'

        empty = CVATLabels([])
        assert empty.labels == []
        assert empty.names() == []
        assert empty.to_dicts() == []

    def test_copy_drops_excess_fields_and_sort_is_immutable(self) -> None:
        """Copy глубоко чистит поля id, а sort не мутирует исходные метки."""
        labels = CVATLabels(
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

        sortable = CVATLabels(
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
        sorted_labels = sortable.sort()
        assert sortable.names() == ['z', 'a']
        assert sortable.labels[1].sublabels.names() == ['sub_z', 'sub_a']
        assert sorted_labels.names() == ['a', 'z']
        assert sorted_labels.labels[0].sublabels.names() == ['sub_a', 'sub_z']

    def test_radio_default_getattr_and_iter(self) -> None:
        """Радиокнопки по умолчанию, __iter__ и __getattr__ к списку меток."""
        labels = CVATLabels(['b', 'a'])
        assert [label.name for label in labels] == ['b', 'a']
        assert labels.get_ipy_radio_buttons_kwargs() == {
            'options': ['b', 'a'],
            'description': 'Класс:',
        }
        assert labels.get_ipy_radio_buttons_kwargs('Метка:') == {
            'options': ['b', 'a'],
            'description': 'Метка:',
        }
        assert labels.index(labels.labels[0]) == 0
        assert labels.count(labels.labels[0]) == 1
        with pytest.raises(AttributeError):
            _ = labels.missing_attribute


# ---------------------------------------------------------------------------
# Разделение, объединение и конвертация объектов
# ---------------------------------------------------------------------------


class TestDataFrameSplitting:
    """Разделение датафрейма по видимости и объединение."""

    def test_split_df_by_visibility_both_parts(self) -> None:
        """Видимые и невидимые объекты расходятся по двум датафреймам."""
        visible = add_row2df(label='a', frame=0, outside=False)
        invisible = add_row2df(label='b', frame=0, outside=True)
        result = split_df_by_visibility(pd.concat([visible, invisible]))
        assert result[0]['label'].tolist() == ['a']
        assert result[1]['label'].tolist() == ['b']

    def test_split_df_by_visibility_only_visible(self) -> None:
        """Если невидимых нет, второй датафрейм пуст и типизирован."""
        visible = add_row2df(label='a')
        visible_df, invisible_df = split_df_by_visibility(visible)
        assert len(visible_df) == 1
        assert len(invisible_df) == 0
        assert list(invisible_df.columns) == list(cvat.df_columns_type)

    def test_split_df_by_visibility_only_invisible(self) -> None:
        """Если видимых нет, первый датафрейм пуст и типизирован."""
        invisible = add_row2df(label='a', outside=True)
        visible_df, invisible_df = split_df_by_visibility(invisible)
        assert len(visible_df) == 0
        assert len(invisible_df) == 1


class TestConcatDfs:
    """Объединение датафреймов, строк и вложенных списков."""

    def test_empty_returns_none(self) -> None:
        """Из пустого списка датафрейм не получается."""
        assert concat_dfs([]) is None

    def test_single_returns_same_frame(self) -> None:
        """Один датафрейм возвращается без копирования."""
        df = add_row2df(label='a')
        assert concat_dfs([df]) is df

    def test_multiple_and_nested(self) -> None:
        """Несколько датафреймов и вложенные списки объединяются."""
        first = add_row2df(label='a')
        second = add_row2df(label='b')
        third = add_row2df(label='c', frame=2)
        assert len(concat_dfs([first, second])) == 2
        assert len(concat_dfs([first, [second], (third,)])) == 3

    def test_series_and_none(self) -> None:
        """Строки превращаются в датафреймы, None пропускается."""
        first = add_row2df(label='a')
        second = add_row2df(label='b')
        result = concat_dfs([first.iloc[0], None, second.iloc[0]])
        assert result['label'].tolist() == ['a', 'b']

    def test_unexpected_type_raises(self) -> None:
        """Строка не является допустимым элементом."""
        with pytest.raises(ValueError, match='неожиданный тип'):
            concat_dfs(['not a dataframe'])

    def test_smart_keeps_distinct_tracks(self) -> None:
        """Разные треки в разных датафреймах не переименовываются."""
        first = add_row2df(label='a', frame=0, track_id=0)
        second = add_row2df(label='b', frame=1, track_id=1)
        result = concat_dfs([first, second], smart=True)
        assert result['track_id'].tolist() == [0, 1]

    def test_smart_renames_intersecting_tracks(self) -> None:
        """Совпадающие номера треков получают новые уникальные номера."""
        first = add_row2df(label='a', frame=0, track_id=0)
        second = add_row2df(label='b', frame=1, track_id=0)
        result = concat_dfs([first, second], smart=True)
        assert result['track_id'].tolist() == [0, 1]

    def test_smart_renames_multiple_intersections(self) -> None:
        """Несколько пересечений получают последовательные номера."""
        first = add_row2df(label='a', frame=0, track_id=0)
        second = add_row2df(label='b', frame=1, track_id=1)
        third = add_row2df(label='c', frame=2, track_id=1)
        fourth = add_row2df(label='d', frame=3, track_id=0)
        result = concat_dfs([first, second, third, fourth], smart=True)
        assert result['track_id'].tolist() == [0, 1, 2, 3]


class TestObjectConversion:
    """Конвертация датафрейма в маски/рамки и обратно."""

    def test_df2masks(self) -> None:
        """Полигон превращается в Mask с заданным размером."""
        df = add_row2df(label='a', type='polygon', points=SQUARE)
        masks = df2masks(df, IMSIZE)
        assert len(masks) == 1
        assert isinstance(masks[0], Mask)
        assert masks[0].array.shape == IMSIZE

    def test_df2masks_lazy(self) -> None:
        """Отложенная маска создаётся при первом обращении к атрибуту."""
        df = add_row2df(label='a', type='polygon', points=SQUARE)
        masks = df2masks(df, IMSIZE, saving_memory=True)
        assert type(masks[0]).__name__ == 'DelayedInit'
        assert masks[0].array.shape == IMSIZE
        assert masks[0].array.any()
        assert isinstance(masks[0], Mask)

    def test_df2masks_empty(self) -> None:
        """Пустой датафрейм даёт пустой список."""
        assert df2masks(new_df(), IMSIZE) == []

    def test_df2bboxes_empty(self) -> None:
        """Пустой датафрейм даёт пустой список рамок."""
        assert df2bboxes(new_df(), IMSIZE) == []

    def test_df2bboxes_fails(self) -> None:
        """Баг: в df2bboxes переменная mask не определена."""
        df = add_row2df(label='a', type='rectangle', points=[1, 2, 5, 6])
        with pytest.raises(NameError, match='mask'):
            df2bboxes(df, IMSIZE)

    def test_df2objs_polygon_mask(self) -> None:
        """Полигон конвертируется в Mask."""
        df = add_row2df(label='a', type='polygon', points=SQUARE)
        result = df2objs(df, IMSIZE)
        assert len(result) == 1
        assert isinstance(result[0], Mask)

    def test_df2objs_rectangle_bbox(self) -> None:
        """Прямоугольник конвертируется в BBox."""
        df = add_row2df(label='a', type='rectangle', points=[1, 2, 5, 6])
        result = df2objs(df, IMSIZE)
        assert isinstance(result[0], BBox)
        assert np.array_equal(result[0].xyxy, [1, 2, 5, 6])

    def test_df2objs_unsupported_type(self) -> None:
        """Неподдерживаемый тип объекта вызывает TypeError."""
        df = add_row2df(label='a', type='tag')
        with pytest.raises(TypeError, match='Неподдерживаемый тип объекта'):
            df2objs(df, IMSIZE)

    def test_df2objs_empty(self) -> None:
        """Пустой датафрейм даёт пустой список объектов."""
        assert df2objs(new_df(), IMSIZE) == []

    def test_objs2df_mask_and_bbox(self) -> None:
        """Маски и рамки превращаются в строки датафрейма."""
        mask = Mask(filled_mask(boxes=[(1, 1, 5, 5)]) > 0, attribs={'label': 'm'})
        bbox = BBox([1, 2, 5, 6], attribs={'label': 'b'})
        df = objs2df([mask, bbox], label='x')
        assert df['label'].tolist() == ['m', 'b']
        assert df['type'].tolist() == ['polygon', 'rectangle']
        assert df['frame'].tolist() == [0, 0]

    def test_objs2df_without_concat(self) -> None:
        """Без объединения возвращается список однострочных датафреймов."""
        bbox = BBox([1, 2, 5, 6])
        result = objs2df([bbox], concat=False)
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0].loc[0, 'type'] == 'rectangle'

    def test_objs2df_frame_kwarg(self) -> None:
        """Общие kwargs попадают в строки датафрейма."""
        bbox = BBox([1, 2, 5, 6])
        assert objs2df([bbox], frame=7).loc[0, 'frame'] == 7

    def test_objs2df_unsupported_object(self) -> None:
        """Объект без attribs падает раньше проверки типа."""
        with pytest.raises(AttributeError):
            objs2df([object()])

    def test_objs2df_unsupported_object_with_attribs(self) -> None:
        """Объект с attribs, но не Mask/BBox, отвергается TypeError."""

        class Fake:
            attribs: dict = {}  # noqa: RUF012

        with pytest.raises(TypeError, match='Неподдерживаемый тип объекта'):
            objs2df([Fake()])

    def test_objs2df_empty(self) -> None:
        """Пустой список объектов даёт None."""
        assert objs2df([]) is None
