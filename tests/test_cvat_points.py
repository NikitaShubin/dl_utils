"""Тесты cvat.py: датафреймы разметки, контуры и метки CVAT.

Покрывают первую половину модуля: создание и преобразование строк
разметки, классы Triangle и CVATPoints, метки CVATLabel(SVG) и
конвертацию объектов cv_utils в датафрейм и обратно.
"""

from __future__ import annotations

import json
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


# ---------------------------------------------------------------------------
# Датафреймы разметки
# ---------------------------------------------------------------------------


class TestDataFrameBasics:
    """Создание строк и датафреймов разметки."""

    def test_get_column_ind(self) -> None:
        """Номер столбца находится по имени."""
        df = new_df()
        assert get_column_ind(df, 'label') == list(df.columns).index('label')
        assert get_column_ind(df, 'points') == list(df.columns).index('points')

    def test_new_df_columns_and_types(self) -> None:
        """Новый датафрейм пуст и содержит все типизированные столбцы."""
        df = new_df()
        assert len(df) == 0
        assert list(df.columns) == list(cvat.df_columns_type)
        assert df['frame'].dtype == np.dtype('int64')
        assert df['rotation'].dtype == np.dtype('float64')
        assert df['occluded'].dtype == np.dtype('bool')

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

    def test_update_row_overwrites_existing_attribs(self) -> None:
        """Старые attribs теряются при обновлении строки."""
        row = add_row2df(label='a').iloc[0]
        row['attribs'] = {'old': 1}
        updated = update_row(row, new='y')
        assert updated['attribs'] == {'new': 'y'}

    def test_row2df(self) -> None:
        """Строка превращается в однотипный однострочный датафрейм."""
        row = pd.Series(cvat.df_default_vals)
        df = row2df(row)
        assert len(df) == 1
        assert df['frame'].dtype == np.dtype('int64')
        assert df.loc[0, 'type'] == 'polygon'

    def test_add_row2df_defaults(self) -> None:
        """Незаданные поля берутся из значений по умолчанию."""
        df = add_row2df(label='car')
        record = df.iloc[0]
        assert record['label'] == 'car'
        assert record['type'] == 'polygon'
        assert record['frame'] == 0
        assert record['outside'] is np.False_
        assert record['points'] == []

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
        """Контекст отключает предупреждение и возвращает прежнее значение."""
        old = pd.options.mode.chained_assignment
        with cvat.DisableSettingWithCopyWarning() as ctx:
            assert pd.options.mode.chained_assignment is None
            assert isinstance(ctx, cvat.DisableSettingWithCopyWarning)
        assert pd.options.mode.chained_assignment == old

    def test_tag2df(self) -> None:
        """Тег превращается в строку с типом tag."""
        df = tag2df({'frame': 2, 'label': 'scene', 'attributes': ['x']})
        record = df.iloc[0]
        assert record['type'] == 'tag'
        assert record['frame'] == 2
        assert record['label'] == 'scene'
        assert record['attributes'] == ['x']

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
        df = shape2df({'label': 'a'}, {'frame': 5, 'true_frame': 9, 'source': 'auto'})
        record = df.iloc[0]
        assert record['frame'] == 5
        assert record['source'] == 'auto'

    def test_shape2df_track_id_and_existing_df(self) -> None:
        """Новая форма без track_id не наследует номер предыдущей."""
        df = shape2df({'label': 'a'}, track_id=7)
        df = shape2df({'label': 'b', 'frame': 1}, df=df)
        assert df['track_id'].tolist() == [7, None]
        assert df['frame'].tolist() == [0, 1]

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
        df = tag2df({'frame': 0, 'label': 'tag'})
        df = shape2df(
            {
                'label': 'shape',
                'frame': 1,
                'type': 'rectangle',
                'points': [0, 0, 1, 1],
                'attributes': ['a'],
                'mutable_attributes': ['m'],
            },
            df=df,
        )
        result = df2annotations(df)
        assert result['version'] == 0
        assert len(result['tags']) == 1
        assert result['tags'][0]['label'] == 'tag'
        assert len(result['shapes']) == 1
        shape = result['shapes'][0]
        assert shape['label'] == 'shape'
        assert shape['attributes'] == ['a', 'm']
        assert 'mutable_attributes' not in shape
        assert result['tracks'] == []

    def test_df2annotations_tracks(self) -> None:
        """Строки одного трека собираются в описание с покадровыми формами."""
        df = add_row2df(
            label='car',
            frame=0,
            true_frame=0,
            track_id=3,
            attributes=['track_attr'],
            mutable_attributes=['m0'],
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
        assert track['label'] == 'car'
        assert track['frame'] == 0
        assert track['attributes'] == ['track_attr']
        assert [shape['frame'] for shape in track['shapes']] == [0, 1]
        assert [shape['attributes'] for shape in track['shapes']] == [['m0'], ['m1']]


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
        """Пустой датафрейм возвращается без изменений."""
        df = pd.DataFrame()
        assert apply_func2df_columns(df, lambda x: x, 'missing') is df

    def test_apply_func2df_columns_all(self) -> None:
        """columns='all' применяет функцию ко всем ячейкам."""
        df = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})
        result = apply_func2df_columns(df.copy(), lambda x: x + 1, 'all')
        assert result.to_dict('list') == {'a': [2, 3], 'b': [4, 5]}

    def test_apply_func2df_columns_none(self) -> None:
        """columns=None также обрабатывает все столбцы."""
        df = pd.DataFrame({'a': [1]})
        result = apply_func2df_columns(df.copy(), lambda x: x * 2)
        assert result.loc[0, 'a'] == 2

    def test_apply_func2df_columns_single_name(self) -> None:
        """Строка трактуется как имя одного столбца."""
        df = pd.DataFrame({'a': [1], 'b': [1]})
        result = apply_func2df_columns(df.copy(), lambda x: x + 1, 'a')
        assert result.loc[0, 'a'] == 2
        assert result.loc[0, 'b'] == 1

    @pytest.mark.parametrize('columns', [['a', 'missing'], ('a',), {'a'}])
    def test_apply_func2df_columns_sequences(self, columns: Any) -> None:
        """Списки, кортежи и множества ограничивают столбцы."""
        df = pd.DataFrame({'a': [1], 'b': [1]})
        result = apply_func2df_columns(df.copy(), lambda x: x + 1, columns)
        assert result.loc[0, 'a'] == 2
        assert result.loc[0, 'b'] == 1

    def test_apply_func2df_columns_bad_type(self) -> None:
        """Неожиданный тип columns вызывает ValueError."""
        with pytest.raises(ValueError, match='Неожиданный тип columns'):
            apply_func2df_columns(pd.DataFrame({'a': [1]}), lambda x: x, 5)

    def test_df_list2tuple(self) -> None:
        """Столбцы со списками переводятся в кортежи."""
        df = pd.DataFrame({'points': [[1, 2]], 'attributes': [[3]], 'label': ['x']})
        result = df_list2tuple(df)
        assert result.loc[0, 'points'] == (1, 2)
        assert result.loc[0, 'attributes'] == (3,)
        assert result.loc[0, 'label'] == 'x'

    def test_df_list2tuple_custom_columns(self) -> None:
        """Можно ограничить набор обрабатываемых столбцов."""
        df = pd.DataFrame({'points': [[1, 2]], 'label': ['x']})
        result = df_list2tuple(df, ['label'])
        assert result.loc[0, 'points'] == [1, 2]

    def test_df_tuple2list(self) -> None:
        """Столбцы с кортежами переводятся в списки."""
        df = pd.DataFrame({'points': [(1, 2)], 'attributes': [(3,)], 'label': ['x']})
        result = df_tuple2list(df)
        assert result.loc[0, 'points'] == [1, 2]
        assert result.loc[0, 'attributes'] == [3]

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
        """Кортеж точек при сохранении превращается в список."""
        path = tmp_path / 'tuple.tsv'
        df = add_row2df(label='x', type='polygon', points=(1, 2, 3, 4))
        df_save(df, str(path))
        loaded = df_load(str(path))
        assert loaded.loc[0, 'points'] == [1, 2, 3, 4]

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

    def test_poly2triangles_with_center(self) -> None:
        """С заданным центром число треугольников равно числу точек."""
        points: np.ndarray = np.array([[0, 0], [4, 0], [4, 3], [0, 3]], float)
        triangles = Triangle.poly2triangles(points, center=[2, 2])
        assert len(triangles) == 4
        assert np.array_equal(triangles[0].points[0], [2, 2])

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
        """Трёхмерный массив отвергается."""
        with pytest.raises(ValueError, match='либо вектором'):
            CVATPoints(np.zeros((2, 2, 2)))

    def test_rotation_applied_immediately(self) -> None:
        """При rotate_immediately=True поворот применяется в конструкторе."""
        points = CVATPoints(SQUARE, rotation=90)
        assert points.rotation == 0
        assert points.type == 'polygon'
        assert points.points.shape == (4, 2)

    def test_rotation_not_applied(self) -> None:
        """При rotate_immediately=False угол сохраняется числом."""
        points = CVATPoints(SQUARE, rotation=90, rotate_immediately=False)
        assert points.rotation == 90
        assert np.array_equal(points.points, np.array(SQUARE).reshape(-1, 2))

    def test_apply_rot_zero_rotation_fails(self) -> None:
        """Баг: apply_rot при нулевом угле передаёт неверное имя type."""
        with pytest.raises(TypeError, match='type'):
            CVATPoints(SQUARE).apply_rot()

    def test_apply_rot_nonzero(self) -> None:
        """Ненулевой поворот возвращает многоугольник с нулевым углом."""
        rect = rectangle((1, 1, 5, 3), rotation=90, rotate_immediately=False)
        rotated = rect.apply_rot()
        assert rotated.type == 'polygon'
        assert rotated.rotation == 0
        assert rotated.points.shape == (4, 2)

    def test_center_by_types(self) -> None:
        """Центр зависит от типа контура."""
        assert np.array_equal(rectangle((1, 2, 5, 6)).center(), [3, 4])
        assert np.array_equal(CVATPoints(SQUARE).center(), [3, 3])
        assert np.array_equal(CVATPoints([1, 1, 5, 5], 'points').center(), [3, 3])
        assert np.array_equal(CVATPoints([1, 1, 5, 5], 'polyline').center(), [3, 3])
        assert np.array_equal(CVATPoints([5, 5, 2, 1], 'ellipse').center(), [5, 5])
        assert CVATPoints([1, 1], 'tag').center() is None

    def test_copy_len_flatten(self) -> None:
        """Баг: копия делит массив points с исходным контуром."""
        points = CVATPoints(SQUARE, imsize=IMSIZE)
        copy = points.copy()
        copy.points[0, 0] = 99
        assert points.points[0, 0] == 99
        assert len(points) == 4
        assert np.array_equal(points.flatten(), [99, 1, 5, 1, 5, 5, 1, 5])

    def test_shift_list_and_shift(self) -> None:
        """Сдвиг списка циклический, сдвиг координат аддитивный."""
        points = CVATPoints([0, 0, 2, 0, 2, 2, 0, 2])
        assert np.array_equal(points.shift_list(), [[0, 2], [0, 0], [2, 0], [2, 2]])
        shifted = points.shift((3, 4))
        assert np.array_equal(shifted.points[0], [3, 4])
        assert shifted.rotation == points.rotation

    def test_scale_with_and_without_imsize(self) -> None:
        """Масштабирование точек и размера изображения."""
        points = CVATPoints([1, 1, 2, 2], imsize=(10, 20))
        scaled = points.scale((2, 3))
        assert np.array_equal(scaled.points, [[2, 3], [4, 6]])
        assert scaled.imsize == (30, 40)
        assert CVATPoints([1, 1]).scale((2, 3)).imsize is None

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

    def test_arithmetic(self) -> None:
        """Сложение, умножение и обратное умножение контуров."""
        points = CVATPoints([1, 2, 3, 4], imsize=(10, 20))
        added = points + points
        assert np.array_equal(added.points, [[2, 4], [6, 8]])
        multiplied = points * 2
        assert np.array_equal(multiplied.points, [[2, 4], [6, 8]])
        assert multiplied.imsize == (20, 40)
        assert np.array_equal((2 * points).points, [[2, 4], [6, 8]])
        assert (points * 2).imsize == (20, 40)
        assert CVATPoints([1, 1]) * 3 is not None


class TestCVATPointsGeometry:
    """Пересечения, кроп, размеры и морфинг."""

    def test_intersection(self) -> None:
        """Пересечение двух прямоугольников."""
        first = rectangle((0, 0, 10, 10))
        second = rectangle((5, 5, 15, 15))
        intersection = first & second
        assert intersection is not None
        assert np.array_equal(intersection.points, [[5, 5], [10, 10]])

    def test_intersection_reversed_coordinates(self) -> None:
        """Перепутанные координаты прямоугольников упорядочиваются."""
        first = rectangle((10, 10, 0, 0))
        second = rectangle((5, 5, 15, 15))
        assert np.array_equal((first & second).points, [[5, 5], [10, 10]])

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
        """Объединение двух прямоугольников."""
        first = rectangle((0, 0, 10, 10))
        second = rectangle((5, 5, 15, 15))
        assert np.array_equal((first | second).points, [[0, 0], [15, 15]])

    def test_union_requires_rectangles(self) -> None:
        """Для не-прямоугольников объединение запрещено."""
        with pytest.raises(AssertionError):
            CVATPoints(SQUARE) | CVATPoints(SQUARE)

    def test_crop(self) -> None:
        """Кроп возвращает пересечение в локальных координатах."""
        cropped = rectangle((1, 2, 8, 9)).crop([2, 3, 10, 10])
        assert cropped is not None
        assert np.array_equal(cropped.points, [[0, 0], [6, 6]])
        assert cropped.imsize == (10, 10)

    def test_crop_without_intersection(self) -> None:
        """Кроп вне объекта возвращает None."""
        assert rectangle((1, 2, 3, 4)).crop([20, 20, 10, 10]) is None

    def test_size_rectangle(self) -> None:
        """Площадь прямоугольника положительна даже при обратном порядке."""
        assert rectangle((1, 2, 5, 6)).size() == 16
        assert rectangle((5, 6, 1, 2)).size() == 16

    def test_size_points_polyline_ellipse_polygon(self) -> None:
        """Размер прочих типов: число точек, длина, площадь, площадь."""
        assert CVATPoints([1, 1, 5, 5], 'points').size() == 2
        assert CVATPoints([0, 0, 3, 4], 'polyline').size() == 5
        assert np.isclose(CVATPoints([5, 5, 2, 3], 'ellipse').size(), 6 * np.pi)
        assert CVATPoints(SQUARE).size() == -16

    def test_size_unknown_type(self) -> None:
        """Неизвестный тип не имеет размера."""
        with pytest.raises(ValueError, match='Неподдерживаемый тип'):
            CVATPoints([1, 1], 'tag').size()

    def test_rescale(self) -> None:
        """Баг: rescale сбрасывает imsize из-за перепутанной ветки."""
        points = CVATPoints([1, 1, 2, 2], imsize=(10, 20))
        scaled = points.rescale(2, 3)
        assert np.array_equal(scaled.points, [[3, 2], [6, 4]])
        assert scaled.imsize is None

    def test_rescale_without_imsize_fails(self) -> None:
        """Баг: rescale без imsize падает на подстановке None."""
        with pytest.raises(TypeError):
            CVATPoints([1, 1, 2, 2]).rescale(2, 3)

    def test_distance_sqr(self) -> None:
        """Квадрат расстояния между точками."""
        assert CVATPoints._distance_sqr([0, 0], [3, 4]) == 25  # noqa: SLF001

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
        result = first.morph(first, 0.5)
        assert isinstance(result, CVATPoints)
        assert np.array_equal(result.points, np.array(SQUARE).reshape(-1, 2))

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

    def test_asrectangle_for_all_types(self) -> None:
        """Обрамляющий прямоугольник для эллипса, линии и тега."""
        ellipse = CVATPoints([5, 5, 2, 1], 'ellipse').asrectangle()
        assert np.array_equal(ellipse.points, [[2, 1], [8, 9]])
        polyline = CVATPoints([0, 0, 2, 3], 'polyline').asrectangle()
        assert np.array_equal(polyline.points, [[0, 0], [2, 3]])
        tag = CVATPoints([1, 1], 'tag', imsize=IMSIZE).asrectangle()
        assert np.array_equal(tag.points, [[0, 0], [20, 10]])
        assert tag.imsize == IMSIZE

    def test_asrectangle_applies_rotation(self) -> None:
        """Сохранённый угол применяется перед построением рамки."""
        rect = CVATPoints(
            [1, 1, 5, 3],
            'rectangle',
            rotation=90,
            rotate_immediately=False,
        )
        result = rect.asrectangle()
        assert result.type == 'rectangle'
        assert np.allclose(result.points, [[2, 0], [4, 4]])
        assert result.rotation == 0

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

    def test_yolobbox(self) -> None:
        """Относительные координаты YOLO из imsize и из аргументов."""
        rect = rectangle((0, 0, 10, 10), imsize=(20, 40))
        assert np.allclose(rect.yolobbox(), (0.125, 0.25, 0.25, 0.5))
        assert np.allclose(rect.yolobbox(20, 40), (0.125, 0.25, 0.25, 0.5))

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

    def test_aspolygon_all_types(self) -> None:
        """Многоугольник из эллипса, прямоугольника, тега и полигона."""
        ellipse = CVATPoints([5, 5, 2, 1], 'ellipse').aspolygon()
        assert ellipse.points.shape == (64, 2)
        rect = rectangle((1, 2, 5, 8)).aspolygon()
        assert np.array_equal(rect.points, [[1, 2], [5, 2], [5, 8], [1, 8]])
        tag = CVATPoints([1, 1], 'tag', imsize=IMSIZE).aspolygon()
        assert np.array_equal(tag.points, [[0, 0], [20, 0], [20, 10], [0, 10]])
        polygon = CVATPoints(SQUARE).aspolygon()
        assert np.array_equal(polygon.points, np.array(SQUARE).reshape(-1, 2))

    def test_aspolygon_tag_without_imsize(self) -> None:
        """Тег без размера изображения нельзя превратить в полигон."""
        with pytest.raises(ValueError, match='размеры изображения'):
            CVATPoints([1, 1], 'tag').aspolygon()

    def test_aspolygon_unknown_type(self) -> None:
        """Неизвестный тип нельзя превратить в полигон."""
        with pytest.raises(ValueError, match='Неизвестный тип'):
            CVATPoints([1, 1], 'weird').aspolygon()

    def test_astype_rectangle(self) -> None:
        """Приведение полигона к прямоугольнику."""
        result = CVATPoints(SQUARE).astype('rectangle')
        assert result.type == 'rectangle'
        assert np.array_equal(result.points, [[1, 1], [5, 5]])

    def test_astype_polygon(self) -> None:
        """astype('polygon') сохраняет форму контура."""
        points = CVATPoints(SQUARE)
        polygon = points.astype('polygon')
        assert polygon.type == 'polygon'
        assert np.array_equal(polygon.points, points.points)

    def test_astype_unknown(self) -> None:
        """Неизвестный целевой тип отвергается."""
        with pytest.raises(ValueError, match='Неожиданный тип'):
            CVATPoints(SQUARE).astype('weird')

    def test_to_mask_and_bbox_kwargs(self) -> None:
        """Словари аргументов для Mask и BBox содержат ожидаемые поля."""
        points = rectangle((1, 2, 5, 6), imsize=IMSIZE, attribs={'a': 1})
        mask_kwargs = points.to_Mask_kwargs()
        assert mask_kwargs['array'].dtype == bool
        assert mask_kwargs['array'].shape == IMSIZE
        assert np.array_equal(mask_kwargs['rect'], [1, 2, 5, 6])
        assert mask_kwargs['attribs'] == {'a': 1}
        bbox_kwargs = points.to_BBox_kwargs()
        assert np.array_equal(bbox_kwargs['xyxy'], [1, 2, 5, 6])
        assert bbox_kwargs['imsize'] == IMSIZE
        assert bbox_kwargs['attribs'] == {'a': 1}

    def test_to_dfrow_new_and_update(self) -> None:
        """Строка создаётся с нуля или обновляется поверх существующей."""
        points = CVATPoints(SQUARE, attribs={'label': 'car'})
        df = points.to_dfrow(frame=2)
        assert df.loc[0, 'frame'] == 2
        assert df.loc[0, 'label'] == 'car'
        assert np.array_equal(df.loc[0, 'points'], np.array(SQUARE))
        updated = points.to_dfrow(df.iloc[0], frame=3, z_order=4)
        assert updated['frame'] == 3
        assert updated['z_order'] == 4
        assert updated['label'] == 'car'

    def test_xmlparams_all_types(self) -> None:
        """Параметры XML для эллипса, рамки, полигона и тега."""
        ellipse = CVATPoints([5, 5, 2, 1], 'ellipse').xmlparams()
        assert ellipse[0] == ['ellipse']
        assert ellipse[1]['cx'] == '5'
        rect = rectangle((1, 2, 5, 8)).xmlparams()
        assert rect[0] == ['box']
        assert (rect[1]['xtl'], rect[1]['ybr']) == ('1', '8')
        polygon = CVATPoints(SQUARE).xmlparams()
        assert polygon[0] == ['polygon']
        assert polygon[1]['points'].startswith('1.000000,1.000000;')
        polyline = CVATPoints([1, 2, 5, 8], 'polyline').xmlparams()
        assert polyline[0] == ['polyline']
        assert 'points' in polyline[1]
        points_type = CVATPoints([1, 2, 5, 8], 'points').xmlparams()
        assert points_type[0] == ['points']
        tag = CVATPoints([1, 1], 'tag').xmlparams()
        assert tag[0] == ['tag']

    def test_xmlparams_unknown_type(self) -> None:
        """Неизвестный тип не имеет XML-параметров."""
        with pytest.raises(ValueError, match='Неизвестный тип'):
            CVATPoints([1, 1], 'weird').xmlparams()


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

    def test_get_split_inds_four_duplicates_raise(self) -> None:
        """Четыре одинаковые точки подряд автоматически не расщепить."""
        polygon: np.ndarray = np.array(
            [[0, 0], [10, 0], [10, 10], [10, 10], [10, 10], [10, 10], [0, 10]],
        )
        with pytest.raises(IndexError, match='более 3х точек'):
            CVATPoints(polygon).get_split_inds()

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
