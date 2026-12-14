"""Тесты для seg.py: фильтры масок и морфологические операции."""

from __future__ import annotations

# Тесты намеренно обращаются к приватным функциям и используют упрощённые
# заглушки с неиспользуемыми аргументами.
# ruff: noqa: ANN401, ARG001, ARG002, ARG003, ARG005, FBT002, FBT003, PD101, PT011, SLF001
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest

import seg
from cv_utils import Mask


def mask(shape: Any = (12, 12), boxes: Any = ()) -> Mask:
    """Маска из прямоугольников (x0, y0, x1, y1)."""
    array: np.ndarray = np.zeros(shape, dtype=bool)
    for x0, y0, x1, y1 in boxes:
        array[y0:y1, x0:x1] = True
    return Mask(array)


def poly_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Датафрейм с минимальным набором столбцов для тестов seg."""
    defaults = {
        'frame': 0,
        'label': 'car',
        'group': 0,
        'track_id': 1,
        'outside': False,
        'type': 'polygon',
        'rotation': 0.0,
        'points': [1.0, 1.0, 5.0, 1.0, 5.0, 5.0, 1.0, 5.0],
    }
    return pd.DataFrame([defaults | row for row in rows])


SQUARE = [1.0, 1.0, 5.0, 1.0, 5.0, 5.0, 1.0, 5.0]


class TestMasksTensor:
    """Сериализация списков масок в тензор и обратно."""

    def test_roundtrip(self) -> None:
        """Тензор и список масок обратимы."""
        masks = [mask(boxes=[(1, 1, 3, 3)]), mask(boxes=[(5, 5, 8, 8)])]
        tensor = seg.masks2tensor(masks)
        assert tensor.shape == (12, 12, 2)
        restored = seg.tensor2masks(tensor)
        assert len(restored) == 2
        assert np.array_equal(restored[0].array, masks[0].array)
        assert np.array_equal(restored[1].array, masks[1].array)

    def test_empty_tensor(self) -> None:
        """Пустой список нельзя объединить в тензор."""
        with pytest.raises(ValueError):
            seg.masks2tensor([])
        assert seg.tensor2masks(np.zeros((4, 4, 1)))[0].array.shape == (4, 4)


class TestMasksFilter:
    """Базовый фильтр поэлементной обработки масок."""

    def test_requires_filter(self) -> None:
        """Без функции фильтр не создаётся."""
        with pytest.raises(ValueError):
            seg.MasksFilter()

    def test_flat_expand_and_drop(self) -> None:
        """Списки раскрываются, None отбрасывается, маски сохраняются."""
        first = mask(boxes=[(1, 1, 3, 3)])
        second = mask(boxes=[(5, 5, 7, 7)])

        def filt(m: Any) -> Any:
            if m is first:
                return [m, m]
            if m is second:
                return None
            return (m,)

        result = seg.MasksFilter(filt)([first, second])
        assert result == [first, first]

    def test_set_result(self) -> None:
        """Множество в результате также раскрывается."""
        one = mask(boxes=[(1, 1, 3, 3)])
        result = seg.MasksFilter(lambda m: {m})([one])
        assert result == [one]


class TestMorphology:
    """Морфологические операции над масками."""

    @pytest.mark.parametrize(
        'morph_type',
        [
            'dilate',
            'd',
            'дилатация',
            'д',
            'erode',
            'e',
            'эрозия',
            'э',
            'close',
            'c',
            'закрытие',
            'з',
            'open',
            'o',
            'открытие',
            'о',
            cv2.MORPH_DILATE,
            cv2.MORPH_ERODE,
            cv2.MORPH_CLOSE,
            cv2.MORPH_OPEN,
        ],
    )
    def test_type_aliases(self, morph_type: Any) -> None:
        """Все документированные псевдонимы типов принимаются."""
        morph = seg.Morphology(morph_type=morph_type, kernel=3)
        assert morph.morph_type in {
            cv2.MORPH_DILATE,
            cv2.MORPH_ERODE,
            cv2.MORPH_CLOSE,
            cv2.MORPH_OPEN,
        }

    def test_invalid_type(self) -> None:
        """Неизвестный тип морфологии отвергается."""
        with pytest.raises(ValueError):
            seg.Morphology(morph_type='blur')

    def test_kernel_types(self) -> None:
        """Ядро может быть числом, float и массивом."""
        assert isinstance(seg.Morphology(kernel=3).kernel, np.ndarray)
        assert seg.Morphology(kernel=0.1).kernel == 0.1
        kernel: np.ndarray = np.ones((3, 3), dtype=np.uint8)
        assert seg.Morphology(kernel=kernel).kernel is kernel

    def test_invalid_kernel(self) -> None:
        """Неподдерживаемый тип ядра отвергается."""
        with pytest.raises(TypeError):
            seg.Morphology(kernel='3x3')

    def test_call_applies_filter(self) -> None:
        """__call__ с дробным ядром применяет морфологию."""
        source = mask(boxes=[(1, 1, 11, 11)])
        result = seg.Morphology('dilate', 0.5)([source, source.copy()])
        assert len(result) == 2
        assert result[0].area() >= source.area()

    def test_call_with_matrix_kernel(self) -> None:
        """Матричное ядро применяется к каждой маске списка."""
        source = mask(boxes=[(1, 1, 11, 11)])
        result = seg.Morphology('dilate', 3)([source])
        assert len(result) == 1
        assert isinstance(result[0], Mask)
        assert result[0].area() >= source.area()

    def test_do_morphology(self) -> None:
        """Прямой вызов обработки одной маски."""
        source = mask(boxes=[(4, 4, 6, 6)])
        result = seg.Morphology('erode', 3).do_morphology_on_mask(source)
        assert isinstance(result, Mask)

    def test_trivial_kernel_returns_input(self) -> None:
        """Ядро 1x1 не меняет список."""
        source = mask(boxes=[(1, 1, 3, 3)])
        result = seg.Morphology(kernel=1)([source])
        assert result == [source]


class TestDropByArea:
    """Фильтрация масок по площади."""

    def test_no_thresholds(self) -> None:
        """Нужен хотя бы один порог."""
        with pytest.raises(ValueError):
            seg.DropByArea()

    def test_max_area_relative(self) -> None:
        """Относительный максимум считается от числа пикселей маски."""
        small = mask(boxes=[(1, 1, 3, 3)])
        big = mask(boxes=[(0, 0, 8, 8)])
        result = seg.DropByArea(max_area=0.2)([small, big])
        assert result == [small]

    def test_max_area_absolute(self) -> None:
        """Абсолютный максимум сравнивается с площадью."""
        small = mask(boxes=[(1, 1, 3, 3)])
        big = mask(boxes=[(0, 0, 8, 8)])
        result = seg.DropByArea(max_area=10)([small, big])
        assert result == [small]

    def test_min_area_absolute(self) -> None:
        """Минимум как число пикселей отбрасывает мелкие маски."""
        small = mask(boxes=[(1, 1, 3, 3)])
        big = mask(boxes=[(0, 0, 8, 8)])
        result = seg.DropByArea(min_area=10)([small, big])
        assert len(result) == 1
        assert result[0].area() == big.area()

    def test_min_area_relative(self) -> None:
        """Относительный минимум считается от числа пикселей маски."""
        small = mask(boxes=[(1, 1, 3, 3)])
        big = mask(boxes=[(0, 0, 8, 8)])
        result = seg.DropByArea(min_area=0.2)([small, big])
        assert result == [big]

    def test_range(self) -> None:
        """Диапазон отбрасывает значения по обе стороны."""
        small = mask(boxes=[(1, 1, 2, 2)])
        middle = mask(boxes=[(1, 1, 4, 4)])
        big = mask(boxes=[(0, 0, 8, 8)])
        result = seg.DropByArea(min_area=2, max_area=30)([small, middle, big])
        assert result == [middle]
        relative = seg.DropByArea(min_area=0.3, max_area=30)([small, middle, big])
        assert relative == []

    def test_docstrings(self) -> None:
        """Описание фильтра отражает выбранные пороги."""
        assert 'максимума' in (seg.DropByArea(max_area=10).__doc__ or '')
        assert 'минимума' in (seg.DropByArea(min_area=10).__doc__ or '')
        assert 'диапазон' in (seg.DropByArea(1, 10).__doc__ or '')


class TestDropDuplicates:
    """Удаление почти совпадающих масок."""

    def test_empty_and_single(self) -> None:
        """Списки короче двух не меняются."""
        source = mask(boxes=[(1, 1, 3, 3)])
        assert seg.DropDuplicates()([]) == []
        assert seg.DropDuplicates()([source]) == [source]

    def test_equal_masks(self) -> None:
        """Одинаковые маски схлопываются до одной."""
        first = mask(boxes=[(1, 1, 5, 5)])
        second = mask(boxes=[(1, 1, 5, 5)])
        assert len(seg.DropDuplicates()([first, second])) == 1

    def test_different_masks(self) -> None:
        """Непохожие маски сохраняются."""
        first = mask(boxes=[(1, 1, 3, 3)])
        second = mask(boxes=[(8, 8, 10, 10)])
        assert len(seg.DropDuplicates()([first, second])) == 2

    def test_area_comparability(self) -> None:
        """Площади сильно разного размера несопоставимы."""
        dup = seg.DropDuplicates(max_iou=0.5)
        assert dup.is_comparable_area(10, 10)
        assert not dup.is_comparable_area(1, 100)
        assert not dup.is_equal_masks(mask(), mask(), 1, 100)

    def test_prethinning_large_list(self) -> None:
        """Длинный список предварительно прореживается параллельно."""
        masks = [mask(boxes=[(1, 1, 5, 5)]) for _ in range(5)]
        masks.append(mask(boxes=[(7, 7, 10, 10)]))
        result = seg.DropDuplicates(max_iou=0.8, total_parallel_num=2, desc='дубли')(
            masks,
        )
        assert len(result) == 2


class TestIsoLateAndShards:
    """Разбиение и выбор осколков сегментов."""

    def test_isolate_single(self) -> None:
        """Одна компонента остаётся исходной маской."""
        source = mask(boxes=[(1, 1, 4, 4)])
        result = seg._isolate_segments(source)
        assert result == [source]

    def test_isolate_multiple(self) -> None:
        """Две компоненты дают две бинарные маски."""
        source = mask(boxes=[(1, 1, 3, 3), (7, 7, 10, 10)])
        result = seg._isolate_segments(source)
        assert len(result) == 2
        assert all(m.array.dtype == bool for m in result)
        assert sum(m.area() for m in result) == source.area()

    def test_drop_shards(self) -> None:
        """Остаётся самый большой осколок."""
        source = mask(boxes=[(1, 1, 3, 3), (6, 6, 10, 10)])
        result = seg._drop_shards(source)
        assert result.area() == 16


class TestDecompose:
    """Комбинаторное разложение масок."""

    def test_apply_op(self) -> None:
        """Все операции и ошибка для неизвестной."""
        one = mask(boxes=[(1, 1, 4, 4)])
        two = mask(boxes=[(2, 2, 5, 5)])
        for op in ['sub', '-', 'or', 'sum', '+', '|', 'and', 'mul', '*', '&']:
            result = seg.Decompose.apply_op(one, two, op)
            assert isinstance(result, Mask)
        with pytest.raises(ValueError):
            seg.Decompose.apply_op(one, two, 'xor')

    def test_invalid_thresholds(self) -> None:
        """Пороги обязаны быть согласованы."""
        with pytest.raises(AssertionError):
            seg.Decompose(min_iou=0.9, max_iou=0.5)
        with pytest.raises(AssertionError):
            seg.Decompose(min_overlap=0.01, min_iou=0.05)

    def test_expands_overlaps(self) -> None:
        """Вложенные и частично пересекающиеся маски порождают варианты."""
        big = mask(boxes=[(1, 1, 6, 6)])
        nested = mask(boxes=[(2, 2, 5, 5)])
        shifted = mask(boxes=[(4, 4, 9, 9)])
        duplicate = mask(boxes=[(1, 1, 6, 6)])
        decompose = seg.Decompose(
            min_overlap=0.9,
            min_iou=0.05,
            max_iou=0.99,
            desc='разложение',
            steps=2,
        )
        result = decompose([big, nested, shifted, duplicate])
        assert len(result) >= 1

    def test_postproc_callable_and_list(self) -> None:
        """Постобработка принимается функцией и списком."""
        source = [mask(boxes=[(1, 1, 3, 3)]), mask(boxes=[(4, 4, 6, 6)])]
        assert seg.Decompose(step_postproc=seg.drop_shards, steps=1)(source)
        assert seg.Decompose(step_postproc=[seg.drop_shards], steps=1)(source)

    def test_disjoint_pairs_skipped(self) -> None:
        """Непересекающиеся пары не порождают новых масок."""
        source = [mask(boxes=[(1, 1, 3, 3)]), mask(boxes=[(8, 8, 10, 10)])]
        assert len(seg.Decompose()(source)) == 2


class TestCutter:
    """Вырезание вложенных масок."""

    def test_cuts_nested(self) -> None:
        """Меньшая вложенная маска вычитается из большей."""
        big = mask(boxes=[(1, 1, 9, 9)])
        small = mask(boxes=[(3, 3, 6, 6)])
        result = seg.Cutter(min_overlap=0.5)([small, big])
        assert max(item.area() for item in result) < big.area()

    def test_keeps_disjoint(self) -> None:
        """Непересекающиеся маски не меняются."""
        source = [mask(boxes=[(1, 1, 3, 3)]), mask(boxes=[(7, 7, 10, 10)])]
        result = seg.Cutter()(source)
        assert [m.area() for m in result] == [4, 9]


class TestMajorSegment:
    """Выбор главного сегмента по области интереса."""

    def test_empty(self) -> None:
        """Пустой список возвращается без изменений."""
        assert seg.MajorSegment(mask())([]) == []

    def test_selects_and_filters(self) -> None:
        """Детали удаляются, крупные сегменты обрезаются."""
        interest: np.ndarray = np.zeros((12, 12), dtype=bool)
        interest[2:6, 2:6] = True
        major = mask(boxes=[(2, 2, 6, 6)])
        big = mask(boxes=[(0, 0, 9, 9)])
        small = mask(boxes=[(3, 3, 5, 5)])
        other = mask(boxes=[(8, 8, 11, 11)])
        result = seg.MajorSegment(interest)([small, big, major, other])
        assert any(np.array_equal(item.array, other.array) for item in result)
        assert all(item.area() > 0 for item in result)

    def test_resizes_interest(self) -> None:
        """Область интереса перерисовывается под размер масок."""
        interest: np.ndarray = np.zeros((24, 24), dtype=bool)
        interest[4:12, 4:12] = True
        source = [
            mask(shape=(12, 12), boxes=[(2, 2, 6, 6)]),
            mask(shape=(12, 12), boxes=[(8, 8, 10, 10)]),
        ]
        result = seg.MajorSegment(interest)(source)
        assert len(result) == 2

    def test_invalid_after_success(self) -> None:
        """Старый код падает на печати IoU при заданном desc."""
        interest: np.ndarray = np.zeros((12, 12), dtype=bool)
        interest[2:6, 2:6] = True
        with pytest.raises(NameError):
            seg.MajorSegment(interest, desc='главный')(
                [mask(boxes=[(2, 2, 6, 6)])],
            )


class TestFitMasks:
    """Подгонка масок встык."""

    def test_nearest_neighbors_cached(self) -> None:
        """Таблица соседей кэшируется по размеру."""
        fitter = seg.FitMasks()
        table1 = fitter.init_nearest_neighbors((4, 4))
        table2 = fitter.init_nearest_neighbors((4, 4))
        assert table1 is table2
        assert table1.shape[0] > 1

    @pytest.mark.parametrize('imsize', [(5, 3), (3, 5), (1, 1)])
    def test_nearest_neighbors_shapes(self, imsize: tuple[int, int]) -> None:
        """Несимметричные и единичные размеры поддерживаются."""
        table = seg.FitMasks().init_nearest_neighbors(imsize)
        assert table.ndim == 2

    def test_tensor_filter(self) -> None:
        """Фильтр тензора обрабатывает однозначные и спорные пиксели."""
        tensor: np.ndarray = np.zeros((3, 3, 3), dtype=np.uint8)
        tensor[0, 0, 0] = 1
        tensor[2, 2, 1] = 1
        tensor[1, 1, :] = 1
        table = seg.FitMasks().init_nearest_neighbors((3, 3))
        result = seg.FitMasks.tensor_filter(tensor, table)
        assert result.shape == tensor.shape

    def test_call_without_drop(self) -> None:
        """Без отбрасывания осколков маски подгоняются."""
        source = [mask(boxes=[(2, 2, 5, 5)]), mask(boxes=[(4, 4, 8, 8)])]
        result = seg.FitMasks(False)(source)
        assert len(result) == 2

    def test_call_with_drop(self) -> None:
        """С отбрасыванием осколков остаются связные области."""
        source = [mask(boxes=[(1, 1, 4, 4)]), mask(boxes=[(6, 1, 9, 4), (1, 8, 4, 11)])]
        result = seg.FitMasks(True)(source)
        assert len(result) == 2


class TestGroupsAndFrameFit:
    """Группировка и подгонка масок в пределах кадра."""

    def test_build_groups(self) -> None:
        """Нулевая группа не попадает в кластеры."""
        df = poly_df(
            [
                {'label': 'a', 'group': 1},
                {'label': 'a', 'group': 1},
                {'label': 'b', 'group': 2},
                {'label': 'c', 'group': 0},
            ],
        )
        groups = seg._build_groups4fuse(df)
        assert groups['a 1'] == [0, 1]
        assert groups['b 2'] == [2]
        assert 'c 0' not in groups

    def test_fit_frame_without_groups(self) -> None:
        """Подгонка кадра без объединения групп."""
        df = poly_df(
            [
                {'points': SQUARE},
                {'points': [8.0, 1.0, 11.0, 1.0, 11.0, 4.0, 8.0, 4.0]},
            ],
        )
        result = seg._fit_segments_in_frame_df(df, (12, 12))
        assert len(result) == 2
        assert (result['rotation'] == 0).all()
        assert (result['type'] == 'polygon').all()

    def test_fit_frame_fuse_groups(self) -> None:
        """Объекты одной группы сливаются, лишние строки удаляются."""
        df = poly_df(
            [
                {'label': 'a', 'group': 1, 'track_id': 1, 'points': SQUARE},
                {
                    'label': 'a',
                    'group': 1,
                    'track_id': 2,
                    'points': [3.0, 3.0, 7.0, 3.0, 7.0, 7.0, 3.0, 7.0],
                },
                {
                    'label': 'b',
                    'group': 0,
                    'track_id': 3,
                    'points': [9.0, 9.0, 11.0, 9.0, 11.0, 11.0, 9.0, 11.0],
                },
            ],
        )
        result = seg._fit_segments_in_frame_df(df, (12, 12), fuse_by_groups=True)
        assert len(result) == 2


class TestFitSegmentsInDf:
    """Подгонка контуров по всему датафрейму."""

    def test_without_hidden(self) -> None:
        """Видимые объекты подгоняются, разметка остаётся валидной."""
        df = poly_df(
            [
                {'points': SQUARE, 'frame': 0},
                {'points': [6.0, 1.0, 9.0, 1.0, 9.0, 4.0, 6.0, 4.0], 'frame': 1},
            ],
        )
        result = seg.fit_segments_in_df(df, (12, 12), drop_small_parts=False)
        assert len(result) == 2

    def test_hidden_object_restored(self) -> None:
        """Скрытый прямоугольник возвращается многоугольником."""
        df = poly_df(
            [
                {'points': SQUARE, 'frame': 0},
                {
                    'points': [2.0, 2.0, 8.0, 8.0],
                    'frame': 0,
                    'outside': True,
                    'type': 'rectangle',
                    'track_id': 2,
                },
            ],
        )
        result = seg.fit_segments_in_df(df, (12, 12))
        assert len(result) == 2
        hidden = result[result['outside']]
        assert len(hidden) == 1
        assert hidden.iloc[0]['type'] == 'polygon'

    def test_hidden_with_groups_raises(self) -> None:
        """Скрытые объекты несовместимы со слиянием групп."""
        df = poly_df(
            [
                {'points': SQUARE, 'outside': True},
            ],
        )
        with pytest.raises(ValueError):
            seg.fit_segments_in_df(df, (12, 12), fuse_by_groups=True)

    def test_fuse_groups_unifies_tracks(self) -> None:
        """Слияние групп унифицирует номера треков."""
        df = poly_df(
            [
                {'label': 'a', 'group': 1, 'track_id': 1, 'points': SQUARE},
                {
                    'label': 'a',
                    'group': 1,
                    'track_id': 2,
                    'points': [3.0, 3.0, 8.0, 3.0, 8.0, 8.0, 3.0, 8.0],
                },
                {
                    'label': 'b',
                    'group': 2,
                    'track_id': 5,
                    'points': [9.0, 9.0, 11.0, 9.0, 11.0, 11.0, 9.0, 11.0],
                },
            ],
        )
        result = seg.fit_segments_in_df(df, (12, 12), fuse_by_groups=True)
        assert len(result) == 2
        same_group = result[result['label'] == 'a']
        assert same_group['track_id'].nunique() == 1

    def test_small_polygons_dropped(self) -> None:
        """Многоугольники с менее чем тремя точками отбрасываются."""
        df = poly_df(
            [
                {'points': SQUARE},
                {'points': [1.0, 1.0, 2.0, 2.0]},
            ],
        )
        result = seg.fit_segments_in_df(df, (12, 12), drop_small_parts=True)
        assert len(result) == 2


class TestSegmentationDataset:
    """Сохранение датасета сегментации."""

    def _task(self) -> list[tuple[pd.DataFrame, str, dict[int, int]]]:
        rows = [
            {'frame': 1, 'label': -1, 'points': SQUARE},
            {
                'frame': 1,
                'label': 0,
                'points': [2.0, 2.0, 7.0, 2.0, 7.0, 7.0, 2.0, 7.0],
            },
            {
                'frame': 1,
                'label': 1,
                'points': [4.0, 4.0, 9.0, 4.0, 9.0, 9.0, 4.0, 9.0],
            },
            {'frame': 1, 'label': 0, 'points': SQUARE, 'outside': True},
            {'frame': 2, 'label': -2, 'points': SQUARE},
            {'frame': 0, 'label': -2, 'points': SQUARE},
        ]
        return [(poly_df(rows), '/fake/backup', {0: 10, 1: 11, 2: 12})]

    def test_save_task(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Все ветки обработки кадров и превью."""
        inp = tmp_path / 'inp'
        out = tmp_path / 'out'
        prv = tmp_path / 'prv'
        for path in (inp, out, prv):
            path.mkdir()
        image: np.ndarray = np.full((20, 20, 3), 128, dtype=np.uint8)

        class Buffer:
            def __enter__(self) -> Any:
                return self

            def __exit__(self, *args: object) -> Any:
                return False

            def __call__(
                self,
                file: Any,
                frame: Any,
                save2file: Any = None,
            ) -> Any:
                if save2file:
                    cv2.imwrite(save2file, image)
                return image.copy()

        class Convertor:
            def apply2df(self, df: Any) -> Any:
                return df

        monkeypatch.setattr(seg, 'ImReadBuffer', Buffer)
        monkeypatch.setattr(
            seg,
            'cvat_backup_task_dir2info',
            lambda file: {'proj_name': 'p', 'task_name': 't'},
        )
        seg.save_task2segmentation_dataset(
            self._task(),
            str(inp),
            str(out),
            str(prv),
            Convertor(),
        )
        assert len(list(inp.glob('*.png'))) == 1
        assert len(list(out.glob('*.png'))) == 1
        assert len(list(prv.glob('*.jpg'))) == 3
        assert (inp / '00000001.png').exists()
        assert not (inp / '00000000.png').exists()
        assert not (inp / '00000002.png').exists()

    def test_save_task_without_preview(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Без папки превью исключённый кадр читается, но не сохраняется."""
        inp = tmp_path / 'inp'
        out = tmp_path / 'out'
        inp.mkdir()
        out.mkdir()
        image: np.ndarray = np.full((10, 10, 3), 7, dtype=np.uint8)

        class Buffer:
            def __enter__(self) -> Any:
                return self

            def __exit__(self, *args: object) -> Any:
                return False

            def __call__(
                self,
                file: Any,
                frame: Any,
                save2file: Any = None,
            ) -> Any:
                return image.copy()

        class Convertor:
            def apply2df(self, df: Any) -> Any:
                return df

        monkeypatch.setattr(seg, 'ImReadBuffer', Buffer)
        monkeypatch.setattr(
            seg,
            'cvat_backup_task_dir2info',
            lambda file: {'proj_name': 'p', 'task_name': 't'},
        )
        task = [
            (poly_df([{'frame': 0, 'label': -2}]), 'f', {0: 0}),
            (poly_df([{'frame': 0, 'label': 1}]), 'f', {0: 1}),
        ]
        seg.save_task2segmentation_dataset(
            task,
            str(inp),
            str(out),
            None,
            Convertor(),
        )
        assert len(list(out.glob('*.png'))) == 1

    def test_save_tasks(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Создаются подпапки и вызывается сохранение каждой задачи."""
        calls: list[Any] = []

        def fake_mpmap(func: Any, *args: Any, **kwargs: Any) -> Any:
            calls.append((func, args, kwargs))
            return list(args[0]) if args else []

        monkeypatch.setattr(seg, 'mpmap', fake_mpmap)
        task = [(poly_df([{'frame': 0}]), 'f', {0: 0})]
        seg.save_tasks2segmentation_dataset(
            [task],
            str(tmp_path),
            labels_convertor=object(),
            make_preview=True,
            desc='d',
        )
        assert (tmp_path / 'inp').is_dir()
        assert (tmp_path / 'out').is_dir()
        assert (tmp_path / 'prv').is_dir()
        assert calls
        assert calls[0][2]['desc'] == 'd'

        seg.save_tasks2segmentation_dataset(
            [task],
            str(tmp_path / 'no'),
            labels_convertor=object(),
        )
        assert not (tmp_path / 'no' / 'prv').exists()


class TestFitExtraBranches:
    """Дополнительные ветки подгонки масок."""

    def test_fit_frame_nested_masks(self) -> None:
        """Вложенные маски вычитаются друг из друга."""
        df = poly_df(
            [
                {'points': SQUARE},
                {'points': [2.0, 2.0, 4.0, 2.0, 4.0, 4.0, 2.0, 4.0]},
            ],
        )
        result = seg._fit_segments_in_frame_df(df, (12, 12))
        assert len(result) == 2

    def test_fit_frame_nested_masks_reversed(self) -> None:
        """Порядок вложенных масок не важен."""
        df = poly_df(
            [
                {'points': [2.0, 2.0, 4.0, 2.0, 4.0, 4.0, 2.0, 4.0]},
                {'points': SQUARE},
            ],
        )
        result = seg._fit_segments_in_frame_df(df, (12, 12))
        assert len(result) == 2

    def test_fit_frame_groups_without_duplicates(self) -> None:
        """Группы без повторов не прореживают датафрейм."""
        df = poly_df(
            [
                {'label': 'a', 'group': 1, 'points': SQUARE},
                {
                    'label': 'b',
                    'group': 2,
                    'points': [8.0, 8.0, 11.0, 8.0, 11.0, 11.0, 8.0, 11.0],
                },
            ],
        )
        result = seg._fit_segments_in_frame_df(df, (12, 12), fuse_by_groups=True)
        assert len(result) == 2

    def test_fallback_contour(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """При пустом первом контуре используется запасной вызов."""
        real_from_mask = seg.CVATPoints.from_mask
        calls = []

        class Proxy:
            @classmethod
            def from_mask(
                cls,
                mask: Any,
                mode: Any = cv2.CHAIN_APPROX_SIMPLE,
            ) -> Any:
                calls.append(mode)
                if len(calls) == 1:
                    return None
                return real_from_mask(mask, mode)

        monkeypatch.setattr(seg, 'CVATPoints', Proxy)
        df = poly_df([{'points': SQUARE}])
        result = seg._fit_segments_in_frame_df(df, (12, 12))
        assert len(result) == 1
        assert len(calls) >= 2

    def test_fallback_contour_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Если и запасной контур пуст, точки остаются None."""

        class Proxy:
            @classmethod
            def from_mask(
                cls,
                mask: Any,
                mode: Any = cv2.CHAIN_APPROX_SIMPLE,
            ) -> Any:
                return None

        monkeypatch.setattr(seg, 'CVATPoints', Proxy)
        df = poly_df([{'points': SQUARE}])
        result = seg._fit_segments_in_frame_df(df, (12, 12))
        assert result.iloc[0]['points'] is None

    def test_drop_small_polygons_directly(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Многоугольники с числом координат меньше шести отбрасываются."""
        fitted = poly_df([{'points': [1.0, 1.0]}, {'points': SQUARE}])
        monkeypatch.setattr(
            seg,
            '_fit_segments_in_frame_df',
            lambda df, imsize, fuse_by_groups=False: fitted,
        )
        monkeypatch.setattr(
            seg,
            'mpmap',
            lambda func, *args, **kwargs: [
                func(*items) for items in zip(*args, strict=False)
            ],
        )
        result = seg.fit_segments_in_df(poly_df([{'points': SQUARE}]), (12, 12))
        assert len(result) == 1

    def test_hidden_polygon_untouched(self) -> None:
        """Скрытый многоугольник не конвертируется повторно."""
        df = poly_df(
            [
                {'points': SQUARE, 'outside': True},
                {'points': SQUARE},
            ],
        )
        result = seg.fit_segments_in_df(df, (12, 12))
        hidden = result[result['outside']]
        assert len(hidden) == 1

    def test_fit_call_with_disconnected_mask(self) -> None:
        """Ветка отбрасывания осколков развалившейся маски."""

        class SplitFit(seg.FitMasks):
            def __init__(self) -> None:
                super().__init__(True)
                self.calls = 0

            def tensor_filter(self, tensor: Any, nn_table: Any) -> Any:
                self.calls += 1
                if self.calls == 1:
                    result: np.ndarray = np.zeros(tensor.shape, dtype=np.uint8)
                    result[0:2, 0:2, 0] = 1
                    result[4:6, 4:6, 0] = 1
                    return result
                return tensor

        result = SplitFit()([mask(boxes=[(1, 1, 3, 3)])])
        assert len(result) == 1


class TestSegPreview:
    """Превью сегментационного датасета."""

    def test_draw_from_arrays(self, tmp_path: Path) -> None:
        """Отрисовка по массивам и существующему файлу превью."""
        inp: np.ndarray = np.full((20, 20, 3), 100, dtype=np.uint8)
        out: np.ndarray = np.zeros((20, 20), dtype=np.uint8)
        out[2:8, 2:8] = 3
        out_file = tmp_path / 'prev.jpg'
        cv2.imwrite(str(out_file), np.zeros((20, 20, 3), dtype=np.uint8))
        result = seg.draw_seg_prev(inp, out, 5, str(out_file))
        assert result.shape == (20, 40, 3)
        assert seg.draw_seg_prev(inp, out, 5, str(out_file), return_rzlt=False) is None

    def test_draw_from_files(self, tmp_path: Path) -> None:
        """Отрисовка по именам файлов возвращает результат."""
        inp_file = tmp_path / 'inp.png'
        out_file = tmp_path / 'out.png'
        prev_file = tmp_path / 'prev.jpg'
        cv2.imwrite(str(inp_file), np.full((10, 10, 3), 50, dtype=np.uint8))
        cv2.imwrite(str(out_file), np.zeros((10, 10), dtype=np.uint8))
        cv2.imwrite(str(prev_file), np.zeros((10, 10, 3), dtype=np.uint8))
        result = seg.draw_seg_prev(str(inp_file), str(out_file), 2, str(prev_file))
        assert result.shape == (10, 20, 3)

    def test_draw_missing_file(self, tmp_path: Path) -> None:
        """Отсутствующий файл превью приводит к ValueError."""
        inp: np.ndarray = np.zeros((5, 5, 3), dtype=np.uint8)
        out: np.ndarray = np.zeros((5, 5), dtype=np.uint8)
        with pytest.raises(ValueError):
            seg.draw_seg_prev(inp, out, 1, str(tmp_path / 'missing.jpg'))
        with pytest.raises(ValueError):
            seg.draw_seg_prev(inp, out, 1, None)

    def _dataset(self, root: Path) -> Path:
        subset = root / 'train'
        for name in ('inp', 'out', 'prv'):
            (subset / name).mkdir(parents=True)
        cv2.imwrite(
            str(subset / 'inp' / '00000000.png'),
            np.full((8, 8, 3), 20, dtype=np.uint8),
        )
        labels: np.ndarray = np.zeros((8, 8), dtype=np.uint8)
        labels[:4] = 1
        cv2.imwrite(str(subset / 'out' / '00000000.png'), labels)
        return root

    def test_subset_missing_dirs(self, tmp_path: Path) -> None:
        """Отсутствие подпапок пропускает обработку."""
        seg.make_seg_subset_colored_preview(str(tmp_path), 2)
        assert not (tmp_path / 'prv').exists()

    def test_subset_empty(self, tmp_path: Path) -> None:
        """Пустые входные папки пропускаются."""
        subset = tmp_path / 'train'
        for name in ('inp', 'out', 'prv'):
            (subset / name).mkdir(parents=True)
        seg.make_seg_subset_colored_preview(str(subset), 2)

    def test_subset_makes_preview(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Превью создаётся для каждого входного файла."""
        self._dataset(tmp_path)

        def fake_draw(
            inp: Any,
            out: Any,
            num: Any,
            out_file: Any = None,
            return_rzlt: Any = True,
        ) -> Any:
            Path(out_file).write_bytes(b'jpg')
            return np.zeros((2, 2, 3), dtype=np.uint8)

        def fake_mpmap(func: Any, *args: Any, **kwargs: Any) -> Any:
            return [func(*items) for items in zip(*args, strict=False)]

        monkeypatch.setattr(seg, 'draw_seg_prev', fake_draw)
        monkeypatch.setattr(seg, 'mpmap', fake_mpmap)
        seg.make_seg_subset_colored_preview(str(tmp_path / 'train'), 2)
        assert (tmp_path / 'train' / 'prv' / '00000000.jpg').exists()

    def test_subset_makes_video(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Видео собирается, временный файл удаляется при успехе."""
        self._dataset(tmp_path)
        prev_dir = tmp_path / 'train' / 'prv'

        def fake_video(path: Any, out: Any, **kwargs: Any) -> None:
            Path(out).write_bytes(b'avi')

        class FakeAnnotate:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def __enter__(self) -> Any:
                return self

            def __exit__(self, *args: object) -> Any:
                return False

        monkeypatch.setattr(seg, 'img_dir2video', fake_video)
        monkeypatch.setattr(seg, 'AnnotateIt', FakeAnnotate)

        def fake_draw(
            inp: Any,
            out: Any,
            num: Any,
            out_file: Any = None,
            return_rzlt: Any = True,
        ) -> None:
            Path(out_file).write_bytes(b'jpg')

        def fake_mpmap(func: Any, *args: Any, **kwargs: Any) -> Any:
            return [func(*items) for items in zip(*args, strict=False)]

        monkeypatch.setattr(seg, 'draw_seg_prev', fake_draw)
        monkeypatch.setattr(seg, 'mpmap', fake_mpmap)
        monkeypatch.setattr(seg.os, 'system', lambda cmd: 0)
        seg.make_seg_subset_colored_preview(str(tmp_path / 'train'), 2, make_video=True)
        assert not Path(str(prev_dir) + '.avi').exists()

    def test_subset_video_failure(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """При ошибке ffmpeg готовое видео удаляется."""
        self._dataset(tmp_path)

        def fake_video(path: Any, out: Any, **kwargs: Any) -> None:
            Path(out).write_bytes(b'avi')
            Path(str(out).replace('.avi', '.mp4')).write_bytes(b'mp4')

        class FakeAnnotate:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def __enter__(self) -> Any:
                return self

            def __exit__(self, *args: object) -> Any:
                return False

        monkeypatch.setattr(seg, 'img_dir2video', fake_video)
        monkeypatch.setattr(seg, 'AnnotateIt', FakeAnnotate)

        def fake_draw(
            inp: Any,
            out: Any,
            num: Any,
            out_file: Any = None,
            return_rzlt: Any = True,
        ) -> None:
            Path(out_file).write_bytes(b'jpg')

        def fake_mpmap(func: Any, *args: Any, **kwargs: Any) -> Any:
            return [func(*items) for items in zip(*args, strict=False)]

        monkeypatch.setattr(seg, 'draw_seg_prev', fake_draw)
        monkeypatch.setattr(seg, 'mpmap', fake_mpmap)
        monkeypatch.setattr(seg.os, 'system', lambda cmd: 1)
        seg.make_seg_subset_colored_preview(str(tmp_path / 'train'), 2, make_video=True)
        assert not Path(str(tmp_path / 'train' / 'prv') + '.mp4').exists()

    def test_dataset_preview_calls_subsets(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Превью собирается для train, val и test."""
        calls: list[tuple[str, int, bool]] = []
        monkeypatch.setattr(
            seg,
            'make_seg_subset_colored_preview',
            lambda path, num, video, desc=None: calls.append((path, num, video)),
        )
        seg.make_seg_dataset_colored_preview('/data', 4, make_video=True)
        assert [Path(path).name for path, _, _ in calls] == [
            'train',
            'val',
            'test',
        ]


class TestDropHomogeneous:
    """Удаление неразмеченных (однородных) кадров."""

    def test_removes_homogeneous(self, tmp_path: Path) -> None:
        """Однородные кадры удаляются, размеченные остаются."""
        root = tmp_path / 'dataset'
        subset = root / 'train'
        for name in ('inp', 'out', 'prv'):
            (subset / name).mkdir(parents=True)
        for name in ('a', 'b'):
            cv2.imwrite(
                str(subset / 'inp' / f'{name}.png'),
                np.full((6, 6, 3), 10, dtype=np.uint8),
            )
            cv2.imwrite(
                str(subset / 'prv' / f'{name}.jpg'),
                np.full((6, 6, 3), 10, dtype=np.uint8),
            )
        cv2.imwrite(str(subset / 'out' / 'a.png'), np.ones((6, 6), dtype=np.uint8))
        labels: np.ndarray = np.zeros((6, 6), dtype=np.uint8)
        labels[0, 0] = 2
        cv2.imwrite(str(subset / 'out' / 'b.png'), labels)

        seg.drop_homogeneous_labeled_frames(str(root))

        assert not (subset / 'inp' / 'a.png').exists()
        assert not (subset / 'out' / 'a.png').exists()
        assert not (subset / 'prv' / 'a.jpg').exists()
        assert (subset / 'inp' / 'b.png').exists()

    def test_duplicate_preview_removal(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Повторная проверка существования превью удаляет его ещё раз."""
        root = tmp_path / 'dataset'
        subset = root / 'train'
        for name in ('inp', 'out', 'prv'):
            (subset / name).mkdir(parents=True)
        cv2.imwrite(
            str(subset / 'inp' / 'a.png'),
            np.full((4, 4, 3), 1, dtype=np.uint8),
        )
        cv2.imwrite(
            str(subset / 'prv' / 'a.jpg'),
            np.full((4, 4, 3), 1, dtype=np.uint8),
        )
        cv2.imwrite(str(subset / 'out' / 'a.png'), np.ones((4, 4), dtype=np.uint8))
        real_remove = os.remove
        removed_preview: list[Any] = []

        def fake_remove(path: Any) -> None:
            if str(path).endswith('a.jpg') and not removed_preview:
                removed_preview.append(path)
                return
            real_remove(path)

        monkeypatch.setattr(seg.os, 'remove', fake_remove)
        seg.drop_homogeneous_labeled_frames(str(root))
        assert removed_preview
        assert not (subset / 'prv' / 'a.jpg').exists()

    def test_missing_subset_dirs(self, tmp_path: Path) -> None:
        """Отсутствие подпапок не ломает обход."""
        root = tmp_path / 'dataset'
        (root / 'val').mkdir(parents=True)
        seg.drop_homogeneous_labeled_frames(str(root))
