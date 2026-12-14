"""Тесты keras_utils.py: слои, модели, метрики и колбеки.

Тесты запускаются с Keras 3 (numpy backend) и проверяют сборку моделей,
формы выходов, конфигурацию слоёв и поведение вспомогательных классов.
"""

from __future__ import annotations

# Заглушки намеренно повторяют интерфейсы Keras и используют неиспользуемые
# аргументы ради проверки передачи вызовов.
# ruff: noqa: ANN401, ARG001, ARG002, ARG005, FBT001, FBT002, FBT003, NPY002, PTH100, PTH103, PTH118, PTH123, SLF001
import contextlib
import os
import signal
import sys
import types
from typing import TYPE_CHECKING, Any

import matplotlib as mpl

mpl.use('Agg')
import cv2
import keras
import numpy as np
import pytest
from keras import layers, models
from matplotlib import pyplot as plt

import keras_utils as ku

if TYPE_CHECKING:
    from pathlib import Path

# Старый код местами делит на ноль и вызывает подмодели с тензорами другой
# структуры; для проверки поведения эти предупреждения не должны валить тесты.
pytestmark = [
    pytest.mark.filterwarnings('ignore::UserWarning'),
    pytest.mark.filterwarnings('ignore::RuntimeWarning'),
]

# Размер входа для крошечных моделей (высота, ширина, каналы):
INPUT_SHAPE = (64, 64, 3)


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------


def _tiny_backbone(
    input_shape: tuple = (64, 64, 3),
    pools: int = 2,
    filters: int = 4,
    first_stride: int = 1,
    name: str = 'tiny',
) -> keras.Model:
    """Собирает крошечную функциональную backbone-модель.

    Каждый блок: MaxPooling2D + Conv2D. При ``first_stride=2`` первый слой
    тоже уменьшает разрешение (как у настоящих backbone-сетей).
    """
    inp = layers.Input(input_shape)
    x = layers.Conv2D(filters, 3, padding='same', strides=first_stride, name='c0')(inp)
    for index in range(pools):
        x = layers.MaxPooling2D(2)(x)
        x = layers.Conv2D(
            filters * (index + 1),
            3,
            padding='same',
            name=f'c{index + 1}',
        )(x)
    return models.Model(inp, x, name=name)


def _five_scale_encoder() -> keras.Model:
    """Собирает encoder с пятью выходами (1/2, 1/4, 1/8, 1/16, 1/32)."""
    inp = layers.Input((None, None, 3))
    x = layers.Conv2D(4, 3, strides=2, padding='same', name='s0')(inp)
    features = [x]
    for index in range(4):
        x = layers.MaxPooling2D(2)(x)
        x = layers.Conv2D(4 * (index + 1), 3, padding='same', name=f's{index + 1}')(x)
        features.append(x)
    return models.Model(inp, features, name='enc5')


def _compiled_model(optimizer: Any = None) -> keras.Model:
    """Собирает и компилирует крошечную модель для тестов колбеков."""
    inp = layers.Input((4, 4, 3))
    out = layers.Dense(2)(layers.Flatten()(inp))
    model = models.Model(inp, out)
    model.compile(
        optimizer=optimizer or keras.optimizers.SGD(learning_rate=0.1),
        loss='mse',
    )
    return model


def _write_seg_dataset(
    root: Any,
    count: int = 5,
    size: int = 8,
) -> None:
    """Создаёт папки inp/out с синтетическими изображениями для SegDataLoader."""
    inp_dir = os.path.join(root, 'inp')
    out_dir = os.path.join(root, 'out')
    os.makedirs(inp_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    for index in range(count):
        image: np.ndarray = np.full((size, size, 3), index * 10, dtype=np.uint8)
        mask: np.ndarray = np.full((size, size), index, dtype=np.uint8)
        cv2.imwrite(os.path.join(inp_dir, f'i{index}.png'), image)
        cv2.imwrite(os.path.join(out_dir, f'o{index}.png'), mask)


def _patch_backend(monkeypatch: pytest.MonkeyPatch, **attrs: Any) -> None:
    """Добавляет в keras.backend отсутствующие в Keras 3 алиасы."""
    for name, value in attrs.items():
        monkeypatch.setattr(keras.backend, name, value, raising=False)


class _AssignableActivationConv2D(layers.Conv2D):
    """Conv2D, которому можно подменить activation после сборки.

    В Keras 3 обычный слой запрещает добавлять новые подслои после build(),
    поэтому ветку replace_head с совпадающим числом фильтров иначе не пройти.
    """

    def __setattr__(self, name: Any, value: Any) -> None:
        if name == 'activation' and getattr(self, 'built', False):
            object.__setattr__(self, name, value)
        else:
            super().__setattr__(name, value)


class _NeverEqualConv2D(_AssignableActivationConv2D):
    """Слой, который не равен даже самому себе — проверка for/else в заморозке."""

    __hash__ = object.__hash__

    def __eq__(self, other: object) -> Any:
        return False


# ---------------------------------------------------------------------------
# BackboneShapes
# ---------------------------------------------------------------------------


class TestBackboneShapes:
    """Тесты расчёта размеров входа и выхода backbone-сети."""

    def test_default_geometry(self) -> None:
        """По умолчанию вход 1080x1920 приводится к 1056x1920, выход 33x60."""
        bbs = ku.BackboneShapes()
        assert tuple(bbs.true_input_shape) == (1080, 1920)
        assert bbs.input_channels == []
        assert bbs.output_filters == []
        assert bbs.pad_scale == 32
        assert np.array_equal(bbs.desirable_input_shape, [1080, 1920])
        assert bbs.input_shape == [1056, 1920]
        assert bbs.output_shape == [33, 60]

    def test_doctest_scale_example(self) -> None:
        """Пример из docstring: масштаб 1/1.6 даёт вход 736x992."""
        bbs = ku.BackboneShapes(true_input_shape=(1200, 1600), desirable_scale=1 / 1.6)
        assert bbs.input_shape == [736, 992]
        assert bbs.output_shape == [23, 31]
        assert np.allclose(bbs.desirable_output_shape, [23.4375, 31.25])

    def test_channels_are_kept_separately(self) -> None:
        """Число каналов (>2 измерений) сохраняется и добавляется к входу."""
        bbs = ku.BackboneShapes((1200, 1600, 3), desirable_scale=1 / 1.6)
        assert tuple(bbs.true_input_shape) == (1200, 1600)
        assert bbs.input_channels == [3]
        assert bbs.input_shape == [736, 992, 3]
        assert bbs.output_shape == [23, 31]

    def test_extra_channel_dimensions(self) -> None:
        """Все измерения после первых двух попадают в input_channels."""
        bbs = ku.BackboneShapes((300, 400, 4, 1))
        assert bbs.input_channels == [4, 1]
        assert bbs.input_shape == [288, 384, 4, 1]
        assert bbs.output_shape == [9, 12]

    def test_scalar_input_and_output_filters(self) -> None:
        """Скалярный размер дублируется, число фильтров попадает в выход."""
        bbs = ku.BackboneShapes(480, num_poolings=3, output_filters=5)
        assert tuple(bbs.true_input_shape) == (480, 480)
        assert bbs.input_shape == [480, 480]
        assert bbs.output_shape == [60, 60, 5]
        assert bbs.output_filters == [5]

    def test_output_filters_sequence(self) -> None:
        """Последовательность фильтров сохраняется как список."""
        bbs = ku.BackboneShapes((300, 400), output_filters=(2, 3))
        assert bbs.output_filters == [2, 3]
        assert bbs.output_shape == [9, 12, 2, 3]

    def test_zero_poolings(self) -> None:
        """При нулевом числе пулингов вход не масштабируется."""
        bbs = ku.BackboneShapes((64, 64), num_poolings=0, output_filters=1)
        assert bbs.pad_scale == 1
        assert bbs.input_shape == [64, 64]
        assert bbs.output_shape == [64, 64, 1]


# ---------------------------------------------------------------------------
# Элементы и слои модели
# ---------------------------------------------------------------------------


class TestModelElements:
    """Тесты get_model_elements, get_all_layers и работы с весами."""

    @staticmethod
    def _flat_model() -> keras.Model:
        """Модель с именованными слоями для поиска."""
        inp = layers.Input((8, 8, 3))
        x = layers.Conv2D(2, 3, name='conv_a')(inp)
        return models.Model(inp, layers.Flatten(name='flat')(x))

    def test_finds_all_elements_flat_model(self) -> None:
        """В плоской модели находятся все слои, включая InputLayer."""
        found = ku.get_model_elements(self._flat_model())
        assert sorted(found) == [0, 1, 2]
        assert found[0].__class__ is layers.InputLayer
        assert found[1].name == 'conv_a'
        assert found[2].name == 'flat'

    def test_filters_by_name_part(self) -> None:
        """Поиск по части имени возвращает только совпавшие слои."""
        model = self._flat_model()
        assert list(ku.get_model_elements(model, 'conv')) == [1]
        assert list(ku.get_model_elements(model, ['flat', 'conv'])) == [1, 2]

    def test_filters_by_class(self) -> None:
        """Поиск по классу возвращает только Conv2D."""
        model = self._flat_model()
        found = ku.get_model_elements(model, element_class=layers.Conv2D)
        assert list(found) == [1]

    def test_non_recursive_same_for_flat_model(self) -> None:
        """Для плоской модели рекурсивный режим ничего не меняет."""
        model = self._flat_model()
        assert ku.get_model_elements(model, recursive=False) == (
            ku.get_model_elements(model, recursive=True)
        )

    def test_recursion_into_submodel_raises_type_error(self) -> None:
        """Вложенная подмодель ломает склейку индексов: int не итерируется."""
        inp = layers.Input((8, 8, 3))
        sub = models.Model(inp, layers.Conv2D(2, 1)(inp), name='sub')
        inp2 = layers.Input((8, 8, 3))
        outer = models.Model(inp2, sub(inp2))
        with pytest.raises(TypeError, match='not iterable'):
            ku.get_model_elements(outer)

    def test_recursion_without_matching_sublayers_adds_only_submodel(self) -> None:
        """Совпадение с именем подмодели не требует совпадений внутри неё."""
        inp = layers.Input((8, 8, 3))
        sub = models.Model(
            inp,
            layers.Conv2D(2, 1, name='inner')(inp),
            name='sub_outer',
        )
        inp2 = layers.Input((8, 8, 3))
        outer = models.Model(inp2, sub(inp2), name='outer')

        found = ku.get_model_elements(outer, 'sub_outer')
        assert list(found) == [1]
        assert found[1] is sub

    def test_get_all_layers_recursive_and_flat(self) -> None:
        """Рекурсивный обход раскрывает подмодель, нерекурсивный — нет."""
        inp = layers.Input((8, 8, 3))
        inner = layers.Conv2D(2, 3, name='inner')(inp)
        sub = models.Model(inp, inner, name='sub')
        inp2 = layers.Input((8, 8, 3))
        outer = models.Model(inp2, sub(inp2), name='outer')

        assert [layer.name for layer in ku.get_all_layers(outer)] == ['inner']
        assert [layer.name for layer in ku.get_all_layers(outer, recurcive=False)] == [
            'sub',
        ]

    def test_get_all_layers_except_types(self) -> None:
        """except_types=None оставляет InputLayer-ы, кортеж — исключает."""
        inp = layers.Input((8, 8, 3))
        out = layers.Conv2D(2, 3, name='conv')(inp)
        model = models.Model(inp, out)

        with_inputs = ku.get_all_layers(model, except_types=None)
        assert any(isinstance(layer, layers.InputLayer) for layer in with_inputs)

        without_conv = ku.get_all_layers(model, except_types=(layers.Conv2D,))
        assert all(not isinstance(layer, layers.Conv2D) for layer in without_conv)
        assert len(without_conv) == 1

        # Одиночный класс (не tuple/list/set) оборачивается в кортеж:
        single_class = ku.get_all_layers(model, except_types=layers.Conv2D)
        assert len(single_class) == 1
        assert isinstance(single_class[0], layers.InputLayer)

    def test_get_all_layers_rejects_non_layer(self) -> None:
        """Объект, не являющийся ни слоем, ни моделью, даёт ValueError."""
        fake_model = types.SimpleNamespace(layers=[object()])
        with pytest.raises(ValueError, match='не является ни слоем'):
            ku.get_all_layers(fake_model)

    def test_hashed_weights_and_unfreeze(self) -> None:
        """Хэш весов меняется при разморозке; повторная разморозка — False."""
        layer = layers.Conv2D(2, 3)
        layer.build((None, 8, 8, 3))

        hashed = ku.get_hashed_trainable_weights(layer)
        assert isinstance(hashed, tuple)
        assert len(hashed) == 2

        layer.trainable = False
        assert ku.get_hashed_trainable_weights(layer) == ()
        assert ku.try_to_unfreeze_layer(layer) is True
        assert ku.try_to_unfreeze_layer(layer) is False

    def test_hashed_weights_of_input_layer_is_empty(self) -> None:
        """У слоя без весов кортеж параметров пуст."""
        layer = layers.InputLayer(shape=(8, 8, 3))
        assert ku.get_hashed_trainable_weights(layer) == ()


# ---------------------------------------------------------------------------
# SegDataLoader
# ---------------------------------------------------------------------------


class TestSegDataLoader:
    """Тесты даталоадера сегментации."""

    def test_lists_files_and_length(self, tmp_path: Path) -> None:
        """Пути до файлов строятся, длина округляется вверх."""
        _write_seg_dataset(tmp_path)
        loader = ku.SegDataLoader(str(tmp_path), batch_size=2)

        assert len(loader.inps) == len(loader.outs) == 5
        assert all(path.endswith('.png') for path in loader.inps)
        assert np.array_equal(loader.indexes, np.arange(5))
        assert len(loader) == 3

    def test_drop_incomplete_batch_changes_length(self, tmp_path: Path) -> None:
        """drop_incomplete_batch округляет число батчей вниз."""
        _write_seg_dataset(tmp_path)
        loader = ku.SegDataLoader(
            str(tmp_path),
            batch_size=2,
            drop_incomplete_batch=True,
        )
        assert len(loader) == 2

    def test_epoch_multiplier_repeats_indexes(self, tmp_path: Path) -> None:
        """epoch_multiplier повторяет индексы семплов в эпохе."""
        _write_seg_dataset(tmp_path)
        loader = ku.SegDataLoader(str(tmp_path), batch_size=2, epoch_multiplier=2)
        assert len(loader.indexes) == 10
        assert len(loader) == 5

    def test_batch_ids_middle_and_last(self, tmp_path: Path) -> None:
        """Последний батч обрезается по числу оставшихся семплов."""
        _write_seg_dataset(tmp_path)
        loader = ku.SegDataLoader(str(tmp_path), batch_size=2)

        assert np.array_equal(loader.batch_id2sample_ids(0), [0, 1])
        assert np.array_equal(loader.batch_id2sample_ids(2), [4])

    def test_get_sample_normalization(self, tmp_path: Path) -> None:
        """Вход нормализуется в [0, 1], маска тоже переводится во float."""
        _write_seg_dataset(tmp_path)
        loader = ku.SegDataLoader(str(tmp_path))

        image, mask = loader.get_sample(1)
        assert image.shape == (8, 8, 3)
        assert image.dtype == np.float32
        assert np.isclose(image.max(), 10 / 255)
        assert mask.shape == (8, 8)
        assert mask.dtype == np.float32
        assert np.isclose(mask.max(), 1 / 255)

    def test_get_sample_wraps_index(self, tmp_path: Path) -> None:
        """Индекс за пределами выборки повторяет семплы с начала."""
        _write_seg_dataset(tmp_path)
        loader = ku.SegDataLoader(str(tmp_path))

        image_1, mask_1 = loader.get_sample(1)
        image_6, mask_6 = loader.get_sample(6)
        assert np.array_equal(image_1, image_6)
        assert np.array_equal(mask_1, mask_6)

    def test_transforms_applied_to_image_and_mask(self, tmp_path: Path) -> None:
        """Аугментация получает image и mask и возвращает их в том же порядке."""
        _write_seg_dataset(tmp_path)

        def transforms(image: Any = None, mask: Any = None) -> Any:
            return {'image': image * 2, 'mask': mask + 1}

        loader = ku.SegDataLoader(str(tmp_path), transforms=transforms)
        image, mask = loader.get_sample(1)
        assert np.isclose(image.max(), 20 / 255)
        assert np.isclose(mask.max(), 2 / 255)

    def test_num_classes_one_hot(self, tmp_path: Path) -> None:
        """При num_classes маска становится one-hot float32."""
        _write_seg_dataset(tmp_path)
        loader = ku.SegDataLoader(str(tmp_path), num_classes=3)

        _, mask = loader.get_sample(1)
        assert mask.shape == (8, 8, 3)
        assert mask.dtype == np.float32
        assert np.isclose(mask.sum(), 64)

    def test_getitem_batches(self, tmp_path: Path) -> None:
        """__getitem__ объединяет семплы в батч по первому измерению."""
        _write_seg_dataset(tmp_path)
        loader = ku.SegDataLoader(str(tmp_path), batch_size=2)

        images, masks = loader[0]
        assert images.shape == (2, 8, 8, 3)
        assert masks.shape == (2, 8, 8)

    def test_getitem_multithreading_uses_mpmap(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Флаг use_multitherading направляет загрузку через mpmap."""
        _write_seg_dataset(tmp_path)
        seen_batches = []

        def fake_mpmap(func: Any, sample_ids: Any) -> Any:
            seen_batches.append(list(sample_ids))
            return [func(sample_id) for sample_id in sample_ids]

        monkeypatch.setattr(ku, 'mpmap', fake_mpmap)
        loader = ku.SegDataLoader(str(tmp_path), batch_size=2, use_multitherading=True)
        images, _ = loader[0]

        assert seen_batches == [[0, 1]]
        assert images.shape == (2, 8, 8, 3)

    def test_on_epoch_end_shuffles_indexes(self, tmp_path: Path) -> None:
        """При shuffle=True индексы перемешиваются на каждой эпохе."""
        _write_seg_dataset(tmp_path)
        loader = ku.SegDataLoader(str(tmp_path), shuffle=True)
        before = loader.indexes.copy()

        np.random.seed(0)
        loader.on_epoch_end()
        assert not np.array_equal(before, loader.indexes)

    def test_on_epoch_end_without_shuffle_keeps_indexes(self, tmp_path: Path) -> None:
        """Без shuffle индексы не меняются."""
        _write_seg_dataset(tmp_path)
        loader = ku.SegDataLoader(str(tmp_path), shuffle=False)
        before = loader.indexes.copy()
        loader.on_epoch_end()
        assert np.array_equal(before, loader.indexes)

    def test_different_file_names_are_accepted(self, tmp_path: Path) -> None:
        """Старая проверка имён — assert с многоточием — ничего не проверяет."""
        inp_dir = tmp_path / 'inp'
        out_dir = tmp_path / 'out'
        inp_dir.mkdir()
        out_dir.mkdir()
        cv2.imwrite(str(inp_dir / 'aaa.png'), np.zeros((4, 4, 3), np.uint8))
        cv2.imwrite(str(out_dir / 'zzz.png'), np.zeros((4, 4), np.uint8))

        loader = ku.SegDataLoader(str(tmp_path))
        assert len(loader.inps) == len(loader.outs) == 1

    def test_show_draws_each_sample(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Show рисует пару изображений на каждый семпл батча."""
        _write_seg_dataset(tmp_path, count=2)
        counts = dict.fromkeys(['figure', 'subplot', 'imshow', 'axis', 'show'], 0)

        def recorder(name: Any) -> Any:
            def record(*args: Any, **kwargs: Any) -> None:
                counts[name] += 1

            return record

        for name in counts:
            monkeypatch.setattr(plt, name, recorder(name))

        loader = ku.SegDataLoader(str(tmp_path), batch_size=2)
        loader.show()
        assert counts == {
            'figure': 2,
            'subplot': 4,
            'imshow': 4,
            'axis': 4,
            'show': 2,
        }


# ---------------------------------------------------------------------------
# Конструкторы keras.applications
# ---------------------------------------------------------------------------


class TestApplicationConstructors:
    """Тесты поиска конструкторов моделей keras.applications."""

    def test_function_with_input_shape_is_constructor(self) -> None:
        """Функция с параметром input_shape считается конструктором модели."""

        def model_maker(input_shape: Any = None) -> Any:
            return input_shape

        assert ku.get_keras_application_model_constructor_list(model_maker) == [
            model_maker,
        ]

    def test_function_without_input_shape_is_skipped(self) -> None:
        """Функция без input_shape не считается конструктором."""

        def other(a: Any, b: Any) -> Any:
            return a, b

        assert ku.get_keras_application_model_constructor_list(other) == []

    def test_nested_container_and_hidden_attributes(self) -> None:
        """Рекурсия находит конструктор во вложенном объекте и пропускает _*."""

        def model_maker(input_shape: Any = None) -> Any:
            return input_shape

        class Container:
            pass

        Container.model_maker = model_maker  # type: ignore[attr-defined]
        Container._hidden = model_maker  # type: ignore[attr-defined]

        found = ku.get_keras_application_model_constructor_list(Container)
        assert found == [model_maker]

    def test_real_applications_list(self) -> None:
        """Список keras.applications содержит известные конструкторы."""
        constructors = ku.get_keras_application_model_constructor_list()
        names = {constructor.__name__ for constructor in constructors}

        assert len(constructors) >= 20
        assert 'MobileNetV3Large' in names
        assert 'ResNet50' in names


# ---------------------------------------------------------------------------
# Backbone-хелперы
# ---------------------------------------------------------------------------


class TestBackboneHelpers:
    """Тесты backbone2encoder, replace_head, InputModel и конструкторов."""

    def test_backbone2encoder_defined_shape(self) -> None:
        """При определённом размере входа encoder содержит все масштабы."""
        backbone = _tiny_backbone((64, 64, 3), pools=2)
        encoder = ku.backbone2encoder(backbone)

        assert encoder.name == 'encoder'
        assert len(encoder.outputs) == 3
        # Выходы идут от последнего слоя к первому, без реверсии в этой ветке:
        assert encoder.output_shape == [
            (None, 64, 64, 4),
            (None, 32, 32, 4),
            (None, 16, 16, 8),
        ]

    def test_backbone2encoder_return_outputs(self) -> None:
        """return_outputs=True возвращает список тензоров без сборки модели."""
        backbone = _tiny_backbone((64, 64, 3), pools=2)
        outputs = ku.backbone2encoder(backbone, return_outputs=True)

        assert isinstance(outputs, list)
        assert len(outputs) == 3

    def test_backbone2encoder_adds_input_feature(self) -> None:
        """Если первый слой уменьшает карту, полный вход тоже в признаках."""
        backbone = _tiny_backbone((64, 64, 3), pools=1, first_stride=2)
        outputs = ku.backbone2encoder(backbone, return_outputs=True)

        assert len(outputs) == 3
        assert outputs[0].shape == (None, 64, 64, 3)

    def test_backbone2encoder_undefined_shape(self) -> None:
        """При None-размерах код прогоняет нули 512x512 и строит encoder."""
        backbone = _tiny_backbone((None, None, 3), pools=2)
        encoder = ku.backbone2encoder(backbone)

        assert len(encoder.outputs) == 4
        assert encoder.outputs[0].shape[1:] == (None, None, 3)

        result = encoder(np.zeros((1, 32, 32, 3), dtype='float32'))
        assert isinstance(result, list)
        assert result[0].shape == (1, 32, 32, 3)

    def test_backbone2encoder_accepts_constructor(self) -> None:
        """На вход можно передать конструктор, а не готовую модель."""
        calls = []

        def constructor(
            include_top: Any = None,
            weights: Any = None,
            **kwargs: Any,
        ) -> Any:
            calls.append((include_top, weights))
            return _tiny_backbone((64, 64, 3), pools=1)

        encoder = ku.backbone2encoder(constructor)
        assert len(encoder.outputs) == 2
        # Старый код требует от конструктора include_top и weights:
        assert calls == [(False, 'imagenet')]

    @staticmethod
    def _conv_model(name: str = 'head_model') -> keras.Model:
        inp = layers.Input((16, 16, 3))
        x = layers.Conv2D(4, 3, name='conv')(inp)
        x = layers.Conv2D(2, 3, name='head')(x)
        return models.Model(inp, x, name=name)

    def test_replace_head_replaces_filters_and_freezes(self) -> None:
        """Новая голова получает фильтры/активацию, хвост замораживается."""
        model = self._conv_model()
        new_model = ku.replace_head(model, 8, activation='relu')

        assert new_model.name == 'head_model'
        assert new_model.output_shape == (None, 12, 12, 8)
        head = new_model.layers[-1]
        assert isinstance(head, layers.Conv2D)
        assert head.filters == 8
        assert head.get_config()['activation'] == 'relu'
        assert new_model.layers[1].trainable is False
        assert head.trainable is True

    def test_replace_head_without_freezing(self) -> None:
        """freaze_nohead_layers=False оставляет старые слои обучаемыми."""
        new_model = ku.replace_head(
            self._conv_model(),
            8,
            activation='relu',
            freaze_nohead_layers=False,
        )
        assert new_model.layers[1].trainable is True

    def test_replace_head_same_filters_fails_in_keras3(self) -> None:
        """Keras 3 запрещает добавлять подслои в уже построенный слой."""
        with pytest.raises(ValueError, match='already built'):
            ku.replace_head(self._conv_model(), 2, activation='sigmoid')

    @staticmethod
    def _assignable_conv_model(with_tail: bool = False) -> keras.Model:
        """Модель из Conv2D с подменяемой активацией и опциональным хвостом."""
        inp = layers.Input((16, 16, 3))
        x = _AssignableActivationConv2D(4, 3, name='conv')(inp)
        x = _AssignableActivationConv2D(2, 3, name='head')(x)
        if with_tail:
            x = layers.Activation('linear', name='tail')(x)
        return models.Model(inp, x, name='head_model')

    def test_replace_head_same_filters_last_layer_recompiles(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Если фильтров столько же и слой последний — только перекомпиляция."""
        recompiled: list[dict[str, Any]] = []

        def fake_recompile(model: Any, **kwargs: Any) -> Any:
            recompiled.append(kwargs)
            return model

        monkeypatch.setattr(ku, 'recompile_model', fake_recompile)
        model = self._assignable_conv_model()

        result = ku.replace_head(model, 2, activation='relu')

        assert result is model
        assert recompiled == [{}]
        head = model.layers[-1]
        assert isinstance(head.activation, layers.Activation)
        assert head.activation.get_config()['activation'] == 'relu'
        # Всё до головы заморожено, сама голова осталась обучаемой:
        assert model.layers[1].trainable is False
        assert head.trainable is True

    def test_replace_head_same_filters_without_freezing(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """При freaze_nohead_layers=False слои перед головой остаются обучаемыми."""
        monkeypatch.setattr(ku, 'recompile_model', lambda model, **kwargs: model)
        model = self._assignable_conv_model()

        result = ku.replace_head(
            model,
            2,
            activation='tanh',
            freaze_nohead_layers=False,
        )

        assert result is model
        assert all(layer.trainable for layer in model.layers)

    def test_replace_head_freeze_guard_with_non_equal_layer(self) -> None:
        """Если слой не находится по ==, срабатывает защита от неудачной заморозки."""
        inp = layers.Input((16, 16, 3))
        x = _NeverEqualConv2D(4, 3, name='conv')(inp)
        x = _NeverEqualConv2D(2, 3, name='head')(x)
        model = models.Model(inp, x, name='never_equal')

        with pytest.raises(Exception, match='Ошибка заморозки слоёв'):
            ku.replace_head(model, 2, activation='relu')

    def test_replace_head_same_filters_truncates_model(self) -> None:
        """Совпавшая голова не последняя — модель обрезается по её выходу."""
        model = self._assignable_conv_model(with_tail=True)

        new_model = ku.replace_head(model, 2, activation='sigmoid')

        assert new_model is not model
        assert new_model.name == 'head_model'
        assert new_model.output_shape == (None, 12, 12, 2)
        head = new_model.layers[-1]
        assert isinstance(head, _AssignableActivationConv2D)
        assert head.activation.get_config()['activation'] == 'sigmoid'
        assert new_model.layers[1].trainable is False

    def test_replace_head_without_conv_raises(self) -> None:
        """В модели без Conv2D замена головы невозможна."""
        model = models.Sequential(
            [
                layers.Input((4, 4, 3)),
                layers.Flatten(),
                layers.Dense(2),
            ],
        )
        with pytest.raises(Exception, match='не найден ни один свёрточный'):
            ku.replace_head(model, 2)

    def test_input_model_none_creates_input(self) -> None:
        """При input_tensor=None создаётся Input нужного размера."""
        tensor, inputs = ku.InputModel(None, (8, 8, 3), input_batch_size=4)

        assert tensor is inputs
        assert tensor.shape == (4, 8, 8, 3)

    def test_input_model_from_tensor_returns_source_list(self) -> None:
        """При передаче тензора возвращаются исходные входы списком."""
        source = layers.Input((8, 8, 3))
        tensor = source * 2

        result_tensor, inputs = ku.InputModel(tensor, (8, 8, 3))
        assert result_tensor is tensor
        assert isinstance(inputs, list)
        assert len(inputs) == 1
        assert inputs[0] is source

    def test_input_model_multiple_sources(self) -> None:
        """У тензора с двумя источниками список входов содержит оба."""
        first = layers.Input((8, 8, 3))
        second = layers.Input((8, 8, 3))
        tensor = first + second

        _, inputs = ku.InputModel(tensor, (8, 8, 3))
        assert len(inputs) == 2
        assert {id(item) for item in inputs} == {id(first), id(second)}

    def test_model_constructor2model_passthrough(self) -> None:
        """Готовая модель возвращается без изменений."""
        model = _tiny_backbone((32, 32, 3), pools=1)
        assert ku.model_constructor2model(model) is model

    def test_model_constructor2model_arguments(self) -> None:
        """Конструктор вызывается с include_top=False и ImageNet-весами."""
        calls = []

        def constructor(
            include_top: Any = None,
            weights: Any = None,
            include_preprocessing: Any = None,
            **kwargs: Any,
        ) -> Any:
            calls.append(
                {
                    'include_top': include_top,
                    'weights': weights,
                    'include_preprocessing': include_preprocessing,
                    'kwargs': kwargs,
                },
            )
            return _tiny_backbone((32, 32, 3), pools=1)

        backbone = ku.model_constructor2model(constructor, input_shape=(32, 32, 3))
        assert isinstance(backbone, keras.Model)
        assert calls == [
            {
                'include_top': False,
                'weights': 'imagenet',
                'include_preprocessing': False,
                'kwargs': {'input_shape': (32, 32, 3)},
            },
        ]

    def test_model_constructor2model_fallback_without_preprocessing(self) -> None:
        """При ошибке конструктор повторно вызывается без include_preprocessing."""
        calls = []
        model = _tiny_backbone((32, 32, 3), pools=1)

        def constructor(
            include_top: Any = None,
            weights: Any = None,
            include_preprocessing: Any = None,
            **kwargs: Any,
        ) -> Any:
            calls.append(include_preprocessing)
            if include_preprocessing is not None:
                msg = 'include_preprocessing not supported'
                raise TypeError(msg)
            return model

        result = ku.model_constructor2model(constructor, input_shape=(32, 32, 3))
        assert result is model
        assert calls == [False, None]

    def test_model_constructor2model_by_name(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Строковое имя ищется среди атрибутов keras.applications."""
        model = _tiny_backbone((32, 32, 3), pools=1)
        monkeypatch.setattr(
            ku.applications,
            'FakeNetForTest',
            lambda **kwargs: model,
            raising=False,
        )
        assert (
            ku.model_constructor2model('FakeNetForTest', input_shape=(32, 32, 3))
            is model
        )

    def test_model_constructor2model_propagates_second_error(self) -> None:
        """Если падают оба вызова конструктора, ошибка уходит наружу."""
        calls = []

        def constructor(**kwargs: Any) -> None:
            calls.append(kwargs)
            msg = 'bad constructor'
            raise RuntimeError(msg)

        with pytest.raises(RuntimeError, match='bad constructor'):
            ku.model_constructor2model(constructor)
        assert len(calls) == 2

    def test_backbone_with_preprop_wraps_model(self) -> None:
        """Модель оборачивается во вход с Rescaling(2, -1) и заданным именем."""

        def constructor(
            include_top: Any = None,
            weights: Any = None,
            include_preprocessing: Any = None,
            input_shape: Any = None,
            **kwargs: Any,
        ) -> Any:
            return _tiny_backbone(input_shape or (32, 32, 3), pools=2, name='src')

        backbone = ku.backbone_with_preprop(
            constructor,
            input_shape=(32, 32, 3),
            name='wrapped',
        )
        assert backbone.name == 'wrapped'
        assert backbone.input_shape == (None, 32, 32, 3)
        assert backbone.output_shape == (None, 8, 8, 8)
        assert backbone.trainable is False

        rescaling = backbone.layers[1]
        assert isinstance(rescaling, layers.Rescaling)
        assert rescaling.get_config()['scale'] == 2.0
        assert rescaling.get_config()['offset'] == -1.0

    def test_backbone_with_preprop_default_name_and_trainable(self) -> None:
        """Без имени берётся имя backbone, trainable можно включить."""

        def constructor(
            include_top: Any = None,
            weights: Any = None,
            include_preprocessing: Any = None,
            input_shape: Any = None,
            **kwargs: Any,
        ) -> Any:
            return _tiny_backbone(input_shape or (32, 32, 3), pools=1, name='src')

        backbone = ku.backbone_with_preprop(
            constructor,
            input_shape=(32, 32, 3),
            trainable=True,
        )
        assert backbone.name == 'src'
        assert backbone.trainable is True

    def test_backbone_with_preprop_unwrapped_and_encoder(self) -> None:
        """as_submodel=False вызывает call, as_encoder=True даёт много выходов."""

        def constructor(
            include_top: Any = None,
            weights: Any = None,
            include_preprocessing: Any = None,
            input_shape: Any = None,
            **kwargs: Any,
        ) -> Any:
            return _tiny_backbone(input_shape or (32, 32, 3), pools=2, name='src')

        unwrapped = ku.backbone_with_preprop(
            constructor,
            input_shape=(32, 32, 3),
            as_submodel=False,
            training=True,
        )
        assert unwrapped.output_shape == (None, 8, 8, 8)

        encoder = ku.backbone_with_preprop(
            constructor,
            input_shape=(32, 32, 3),
            as_encoder=True,
        )
        assert len(encoder.outputs) == 3


# ---------------------------------------------------------------------------
# Мелкие строительные блоки
# ---------------------------------------------------------------------------


class TestBuildingBlocks:
    """Тесты NamingLayer, пулингов, SPP, fractal-узлов и Resizing."""

    def test_naming_layer_sets_name(self) -> None:
        """NamingLayer — Lambda с заданным именем и без изменения тензора."""
        inp = layers.Input((4, 4, 3))
        out = ku.NamingLayer('named')(inp)
        assert out.shape == (None, 4, 4, 3)

        model = models.Model(inp, out)
        assert model.layers[-1].name == 'named'
        assert isinstance(model.layers[-1], layers.Lambda)

    @pytest.mark.parametrize('mode', ['both', 'avg', 'max', 'BOTH'])
    def test_global_pool_bottleneck_modes(self, mode: str) -> None:
        """Все режимы пулинга дают карту 1x1 с out_size признаками."""
        inp = layers.Input((8, 8, 4))
        out = ku.global_pool_2D_with_bottleneck(inp, mode=mode)
        assert out.shape == (None, 1, 1, 4)

    def test_global_pool_bottleneck_float_sizes(self) -> None:
        """Дробные размеры считаются как доля числа входных каналов."""
        inp = layers.Input((8, 8, 4))
        out = ku.global_pool_2D_with_bottleneck(inp, bottleneck_size=0.5, out_size=0.5)
        model = models.Model(inp, out)
        conv_filters = [
            layer.filters for layer in model.layers if isinstance(layer, layers.Conv2D)
        ]
        assert conv_filters == [2, 2]

    def test_global_pool_bottleneck_integer_sizes(self) -> None:
        """Целочисленные размеры используются как есть, без пересчёта."""
        inp = layers.Input((8, 8, 4))
        out = ku.global_pool_2D_with_bottleneck(
            inp,
            bottleneck_size=3,
            out_size=2,
            mode='avg',
        )
        model = models.Model(inp, out)
        conv_filters = [
            layer.filters for layer in model.layers if isinstance(layer, layers.Conv2D)
        ]
        assert conv_filters == [3, 2]

    def test_global_pool_bottleneck_bad_mode(self) -> None:
        """Неизвестный режим пулинга даёт ValueError."""
        inp = layers.Input((8, 8, 4))
        with pytest.raises(ValueError, match='mode'):
            ku.global_pool_2D_with_bottleneck(inp, mode='bad')

    def test_res_block_adds_input_and_branch(self) -> None:
        """res_block складывает вход и результат ветки."""
        inp = layers.Input((8, 8, 4))
        out = ku.res_block(inp, layers.Conv2D(4, 1))

        assert out.shape == (None, 8, 8, 4)
        model = models.Model(inp, out)
        assert any(isinstance(layer, layers.Add) for layer in model.layers)

    def test_spatial_pyramid_pooling_shapes(self) -> None:
        """SPP с дилатациями и без них сохраняет разрешение и число каналов."""
        inp = layers.Input((8, 8, 4))
        with_dilations = ku.spatial_pyramid_pooling(inp, num_channels=6)
        without_dilations = ku.spatial_pyramid_pooling(
            inp,
            dilation_rates=[],
            num_channels=6,
        )
        assert with_dilations.shape == (None, 8, 8, 6)
        assert without_dilations.shape == (None, 8, 8, 6)

    def test_spatial_pyramid_pooling_dropout(self) -> None:
        """При dropout > 0 в графе появляется слой Dropout."""
        inp = layers.Input((8, 8, 4))
        out = ku.spatial_pyramid_pooling(
            inp,
            dilation_rates=[0, 2],
            num_channels=5,
            dropout=0.3,
        )
        model = models.Model(inp, out)
        assert out.shape == (None, 8, 8, 5)
        assert any(isinstance(layer, layers.Dropout) for layer in model.layers)

    def test_fractal_node_single_inputs(self) -> None:
        """Узел работает с одним любым из трёх входов."""
        skip = layers.Input((8, 8, 3))
        upsampled = layers.Input((16, 16, 5))
        downsampled = layers.Input((4, 4, 4))

        assert ku.fractal_unet_node(skip_connection=skip, use_out_skip=False).shape == (
            None,
            8,
            8,
            4,
        )
        assert ku.fractal_unet_node(upsampled=upsampled, use_out_skip=False).shape == (
            None,
            8,
            8,
            4,
        )
        assert ku.fractal_unet_node(
            donwsampled=downsampled,
            use_out_skip=False,
        ).shape == (None, 8, 8, 4)

    def test_fractal_node_concatenates_all_inputs(self) -> None:
        """Три входа объединяются; skip-выход содержит и x, и все входы."""
        skip = layers.Input((8, 8, 3))
        upsampled = layers.Input((16, 16, 5))
        downsampled = layers.Input((4, 4, 4))

        out, skip_out = ku.fractal_unet_node(skip, upsampled, downsampled)
        assert out.shape == (None, 8, 8, 4)
        assert skip_out.shape == (None, 8, 8, 16)

    def test_fractal_node_skip_only_channels(self) -> None:
        """skip-выход конкатенирует выход узла с единственным входом."""
        skip = layers.Input((8, 8, 3))
        out, skip_out = ku.fractal_unet_node(skip)
        assert out.shape == (None, 8, 8, 4)
        assert skip_out.shape == (None, 8, 8, 7)

    def test_fractal_node_spatial_dropout(self) -> None:
        """spatial_dropout=True ставит SpatialDropout2D, иначе Dropout."""
        inp = layers.Input((8, 8, 3))
        out, _ = ku.fractal_unet_node(inp, spatial_dropout=True)
        assert any(
            isinstance(layer, layers.SpatialDropout2D)
            for layer in models.Model(inp, out).layers
        )

        out2, _ = ku.fractal_unet_node(inp, spatial_dropout=False)
        assert any(
            isinstance(layer, layers.Dropout)
            for layer in models.Model(inp, out2).layers
        )

        out3, _ = ku.fractal_unet_node(inp, dropout_rate=0)
        assert not any(
            isinstance(layer, (layers.Dropout, layers.SpatialDropout2D))
            for layer in models.Model(inp, out3).layers
        )

    def test_fractal_node_output_layer_always_sigmoid(self) -> None:
        """Выходной узел всегда использует sigmoid, даже при многих фильтрах."""
        inp = layers.Input((8, 8, 3))
        for filters in (1, 4):
            out = ku.fractal_unet_node(
                inp,
                out_filters=filters,
                is_out_layer=True,
                use_out_skip=False,
                name='output',
            )
            operation = out._keras_history.operation
            assert isinstance(operation, layers.Activation)
            assert operation.get_config()['activation'] == 'sigmoid'
            assert operation.name == 'output'

    def test_fractal_node_without_inputs(self) -> None:
        """Без единого входа узел не может быть построен."""
        with pytest.raises(ValueError, match='хотябы один вход'):
            ku.fractal_unet_node()

    def test_resizing2dlike_layer(self) -> None:
        """Слой Resizing строится под размер образца и применяется к другому."""
        like = layers.Input((8, 8, 4))
        resizing = ku.Resizing2DLike(like, interpolation='nearest')
        assert isinstance(resizing, layers.Resizing)
        config = resizing.get_config()
        assert (config['height'], config['width']) == (8, 8)
        assert config['interpolation'] == 'nearest'

        small = layers.Input((4, 4, 4))
        assert resizing(small).shape == (None, 8, 8, 4)

    def test_resizing2dlike_undefined_dims(self) -> None:
        """Неопределённые размеры образца запрещены."""
        like = layers.Input((None, None, 4))
        with pytest.raises(ValueError, match='должны быть определены'):
            ku.Resizing2DLike(like)

    @pytest.mark.parametrize('mode', ['both', 'avg', 'max'])
    def test_global_pool_conv2d_modes(self, mode: str) -> None:
        """Все режимы дают карту исходного размера с filters каналами."""
        inp = layers.Input((8, 8, 4))
        out = ku.global_pool_conv2D(inp, mode=mode, filters=6)
        assert out.shape == (None, 8, 8, 6)

    def test_global_pool_conv2d_disabled(self) -> None:
        """При filters=0 или неизвестном режиме возвращается None."""
        inp = layers.Input((8, 8, 4))
        assert ku.global_pool_conv2D(inp, mode='both', filters=0) is None
        assert ku.global_pool_conv2D(inp, mode='both', filters=None) is None
        assert ku.global_pool_conv2D(inp, mode='bad', filters=6) is None

    def test_global_pool_conv2d_none_mode(self) -> None:
        """mode=None не проверяется и падает на .lower()."""
        inp = layers.Input((8, 8, 4))
        with pytest.raises(AttributeError, match='lower'):
            ku.global_pool_conv2D(inp, mode=None, filters=6)


# ---------------------------------------------------------------------------
# UNet
# ---------------------------------------------------------------------------


class TestUNet:
    """Тесты сборки UNet."""

    def test_unet_with_real_backbone_fails_in_keras3(self) -> None:
        """В Keras 3 encoder содержит полный вход, и UNet дублирует его."""
        backbone = _tiny_backbone((64, 64, 3), pools=5)
        with pytest.raises(ValueError, match='Concatenate'):
            ku.UNet(backbone, input_shape=(64, 64, 3))

    @pytest.fixture
    def patched_unet(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Подменяет backbone_with_preprop на готовый пятимасштабный encoder."""
        monkeypatch.setattr(
            ku,
            'backbone_with_preprop',
            lambda backbone, **kwargs: _five_scale_encoder(),
        )

    def test_unet_default_output(self, patched_unet: Any) -> None:
        """По умолчанию один канал и sigmoid, имя UNet."""
        model = ku.UNet('fake', input_shape=(64, 64, 3))
        assert model.name == 'UNet'
        assert model.output_shape == (None, 64, 64, 1)
        last = model.layers[-1]
        assert isinstance(last, layers.Activation)
        assert last.get_config()['activation'] == 'sigmoid'

    def test_unet_auto_activation_for_many_classes(self, patched_unet: Any) -> None:
        """При out_filters>2 auto выбирает softmax."""
        model = ku.UNet('fake', input_shape=(64, 64, 3), out_filters=4)
        assert model.output_shape == (None, 64, 64, 4)
        assert model.layers[-1].get_config()['activation'] == 'softmax'

    def test_unet_without_global_pool(self, patched_unet: Any) -> None:
        """pool_filters=0 отключает глобальный пулинг."""
        model = ku.UNet('fake', input_shape=(64, 64, 3), pool_filters=0)
        assert model.output_shape == (None, 64, 64, 1)

    def test_unet_use_submodels(self, patched_unet: Any) -> None:
        """use_submodels=True вызывает encoder как модель."""
        model = ku.UNet('fake', input_shape=(64, 64, 3), use_submodels=True)
        assert model.output_shape == (None, 64, 64, 1)

    def test_unet_spatial_dropout_and_no_dropout(self, patched_unet: Any) -> None:
        """spatial_dropout ставит SpatialDropout2D; dropout_rate=0 убирает его."""
        with_dropout = ku.UNet(
            'fake',
            input_shape=(64, 64, 3),
            spatial_dropout=True,
            dropout_rate=0.2,
        )
        assert any(
            isinstance(layer, layers.SpatialDropout2D) for layer in with_dropout.layers
        )

        without_dropout = ku.UNet('fake', input_shape=(64, 64, 3), dropout_rate=0)
        assert not any(
            isinstance(layer, (layers.Dropout, layers.SpatialDropout2D))
            for layer in without_dropout.layers
        )

    def test_unet_argmax(self, patched_unet: Any) -> None:
        """Argmax работает для одного и для многих классов."""
        many = ku.UNet(
            'fake',
            input_shape=(64, 64, 3),
            out_filters=4,
            activation='argmax',
        )
        assert many.output_shape == (None, 64, 64)

        one = ku.UNet(
            'fake',
            input_shape=(64, 64, 3),
            out_filters=1,
            activation='argmax',
        )
        assert one.output_shape == (None, 64, 64, 1)

    @pytest.mark.parametrize('activation', [None, 'linear'])
    def test_unet_without_output_activation(
        self,
        patched_unet: Any,
        activation: Any,
    ) -> None:
        """None/linear оставляют выход обычной свёрткой."""
        model = ku.UNet(
            'fake',
            input_shape=(64, 64, 3),
            out_filters=4,
            activation=activation,
        )
        assert model.output_shape == (None, 64, 64, 4)

    def test_unet_with_input_tensor(self, patched_unet: Any) -> None:
        """input_tensor используется как вход модели."""
        inp = layers.Input((64, 64, 3))
        model = ku.UNet('fake', input_tensor=inp)
        assert model.input_shape == (None, 64, 64, 3)
        assert model.output_shape == (None, 64, 64, 1)


# ---------------------------------------------------------------------------
# Deeplabv3Plus
# ---------------------------------------------------------------------------


class TestDeeplabv3Plus:
    """Тесты сборки Deeplabv3+."""

    def test_default_model(self) -> None:
        """По умолчанию один канал и sigmoid."""
        model = ku.Deeplabv3Plus(_five_scale_encoder(), input_shape=(128, 128, 3))
        assert model.name == 'deeplabv3plus'
        assert model.output_shape == (None, 64, 64, 1)
        assert model.layers[-1].get_config()['activation'] == 'sigmoid'

    def test_auto_softmax_for_many_classes(self) -> None:
        """При out_filters>2 auto выбирает softmax."""
        model = ku.Deeplabv3Plus(
            _five_scale_encoder(),
            input_shape=(128, 128, 3),
            out_filters=4,
        )
        assert model.output_shape == (None, 64, 64, 4)
        assert model.layers[-1].get_config()['activation'] == 'softmax'

    def test_without_low_level_skip(self) -> None:
        """en_lvl_4_dec=None повышает SPP сразу до размера входа."""
        model = ku.Deeplabv3Plus(
            _five_scale_encoder(),
            input_shape=(128, 128, 3),
            en_lvl_4_dec=None,
        )
        assert model.output_shape == (None, 64, 64, 1)

    def test_negative_level_means_no_skip(self) -> None:
        """Отрицательный уровень приводится к последнему и отключает skip."""
        model = ku.Deeplabv3Plus(
            _five_scale_encoder(),
            input_shape=(128, 128, 3),
            en_lvl_4_dec=-1,
        )
        assert model.output_shape == (None, 64, 64, 1)

    def test_low_level_skip_and_spatial_dropout(self) -> None:
        """Уровень 0 использует обходную карту и SpatialDropout2D."""
        model = ku.Deeplabv3Plus(
            _five_scale_encoder(),
            input_shape=(128, 128, 3),
            en_lvl_4_dec=0,
            spatial_dropout=True,
            out_dropout_rate=0.2,
            spp_dilations=[0, 2],
            spp_dropout=0.1,
        )
        assert model.output_shape == (None, 64, 64, 1)
        assert any(isinstance(layer, layers.SpatialDropout2D) for layer in model.layers)

    def test_without_output_dropout(self) -> None:
        """out_dropout_rate=0 не добавляет Dropout."""
        model = ku.Deeplabv3Plus(
            _five_scale_encoder(),
            input_shape=(128, 128, 3),
            out_dropout_rate=0,
        )
        assert not any(
            isinstance(layer, (layers.Dropout, layers.SpatialDropout2D))
            for layer in model.layers
        )

    def test_use_submodels(self) -> None:
        """use_submodels=True вызывает encoder как модель."""
        model = ku.Deeplabv3Plus(
            _five_scale_encoder(),
            input_shape=(128, 128, 3),
            use_submodels=True,
        )
        assert model.output_shape == (None, 64, 64, 1)

    def test_argmax(self) -> None:
        """Argmax работает для одного и для многих классов."""
        encoder = _five_scale_encoder()

        many = ku.Deeplabv3Plus(
            encoder,
            input_shape=(128, 128, 3),
            out_filters=4,
            activation='argmax',
        )
        assert many.output_shape == (None, 64, 64)

        one = ku.Deeplabv3Plus(
            encoder,
            input_shape=(128, 128, 3),
            out_filters=1,
            activation='argmax',
        )
        assert one.output_shape == (None, 64, 64, 1)

    def test_single_output_model_rejected(self) -> None:
        """Модель с одним выходом не годится для низкоуровневых признаков."""
        with pytest.raises(ValueError, match='нельзя извлечь низкоуровневые'):
            ku.Deeplabv3Plus(
                _tiny_backbone((32, 32, 3), pools=1),
                input_shape=(32, 32, 3),
            )

    def test_invalid_activation(self) -> None:
        """Неизвестная активация запрещена."""
        with pytest.raises(ValueError, match='Неожиданная ф-ия активации'):
            ku.Deeplabv3Plus(
                _five_scale_encoder(),
                input_shape=(128, 128, 3),
                activation='bad',
            )

    def test_string_backbone_and_kwargs_mutation(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Строковый backbone идёт через backbone_with_preprop с as_encoder."""
        calls = []
        encoder = _five_scale_encoder()

        def fake_backbone_with_preprop(backbone: Any, **kwargs: Any) -> Any:
            calls.append((backbone, dict(kwargs)))
            return encoder

        monkeypatch.setattr(ku, 'backbone_with_preprop', fake_backbone_with_preprop)
        preprop_kwargs = {'input_shape': (128, 128, 3)}
        model = ku.Deeplabv3Plus('FakeNet', bb_preprop_kwargs=preprop_kwargs)

        # bb_preprop_kwargs не задаёт вход самой сети, поэтому действует
        # input_shape по умолчанию (256, 256): выход получается 128x128.
        assert model.output_shape == (None, 128, 128, 1)
        assert calls == [
            (
                'FakeNet',
                {'input_shape': (128, 128, 3), 'as_encoder': True},
            ),
        ]
        # Словарь аргументов мутируется снаружи:
        assert preprop_kwargs['as_encoder'] is True

    def test_out_of_range_low_level_fails_after_scale_check(self) -> None:
        """Уровень за пределами списка не требует апсемплинга и падает на индексе."""
        with pytest.raises(IndexError):
            ku.Deeplabv3Plus(
                _five_scale_encoder(),
                input_shape=(128, 128, 3),
                en_lvl_4_dec=5,
            )

    def test_non_model_backbone_rejected(self) -> None:
        """Не строка и не Model — assert isinstance падает."""
        with pytest.raises(AssertionError):
            ku.Deeplabv3Plus(42)


# ---------------------------------------------------------------------------
# make_fractal_unet
# ---------------------------------------------------------------------------


class TestFractalUNet:
    """Тесты make_fractal_unet."""

    @staticmethod
    def _backbone() -> keras.Model:
        inp = layers.Input((64, 64, 3))
        x = inp
        for index in range(6):
            x = layers.Conv2D(4, 3, strides=2, padding='same', name=f'd{index}')(x)
        return models.Model(inp, x, name='bb')

    def test_builds_model(self) -> None:
        """Фрактальная U-Net собирается и заканчивается softmax-свёрткой."""
        model = ku.make_fractal_unet(
            self._backbone(),
            im_size=(64, 64),
            latent_filters=4,
            out_filters=4,
        )
        assert model.name == 'model'
        assert model.output_shape == (None, 64, 64, 3)
        last = model.layers[-1]
        assert isinstance(last, layers.Conv2D)
        assert last.filters == 3
        assert last.get_config()['activation'] == 'softmax'


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------


class TestMaxFscore:
    """Тесты метрики MaxFscore."""

    @pytest.mark.parametrize(
        ('mode', 'name', 'use_f', 'use_th'),
        [
            ('F', 'F1', True, False),
            ('TH', 'TH', False, True),
            ('f+th', 'F1TH', True, True),
            ('F+TH', 'F1TH', True, True),
        ],
    )
    def test_mode_parsing(
        self,
        mode: str,
        name: str,
        use_f: bool,
        use_th: bool,
    ) -> None:
        """Режим определяет имя метрики и запрошенные величины."""
        metric = ku.MaxFscore(mode)
        assert metric.name == name
        assert metric.use_f is use_f
        assert metric.use_th is use_th
        assert metric.bs == 1

    def test_beta_and_explicit_name(self) -> None:
        """Бетта попадает в имя и в квадрат веса, явное имя сохраняется."""
        metric = ku.MaxFscore('F', beta=2)
        assert metric.name == 'F2'
        assert metric.bs == 4

        named = ku.MaxFscore('F', name='custom')
        assert named.name == 'custom'

    def test_bad_mode(self) -> None:
        """Режим без F и TH запрещён."""
        with pytest.raises(ValueError, match='mode'):
            ku.MaxFscore('xx')

    def test_result_f_only(self) -> None:
        """Для идеального ранжирования maxF равен единице."""
        metric = ku.MaxFscore('F')
        metric.update_state(np.array([0, 1, 1, 0]), np.array([0.1, 0.9, 0.4, 0.2]))
        assert float(metric.result()) == pytest.approx(1.0, abs=1e-5)

    def test_result_th(self) -> None:
        """Режим TH возвращает оптимальный порог из [0, 1]."""
        metric = ku.MaxFscore('TH')
        metric.update_state(np.array([0, 1, 1, 0]), np.array([0.1, 0.9, 0.4, 0.2]))
        threshold = float(metric.result())
        assert 0.0 <= threshold <= 1.0

    def test_result_f_plus_th_fails_on_numpy_scalars(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """maxF.numpy() не работает: под Keras 3 это уже numpy-скаляры."""
        _patch_backend(monkeypatch, argmax=keras.ops.argmax)
        metric = ku.MaxFscore('F+TH')
        metric.update_state(np.array([0, 1, 1, 0]), np.array([0.1, 0.9, 0.4, 0.2]))
        with pytest.raises(AttributeError, match='numpy'):
            metric.result()


class TestFBetaScore:
    """Тесты метрики FBetaScore."""

    def test_update_state_flattens_inputs(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Перед родительским update_state тензоры разворачиваются в 2D."""
        recorded = []

        def recording_update_state(
            self: Any,
            y_true: Any,
            y_pred: Any,
            *args: Any,
            **kwargs: Any,
        ) -> None:
            recorded.append(
                (
                    tuple(y_true.shape),
                    tuple(y_pred.shape),
                    args,
                    sorted(kwargs),
                ),
            )

        monkeypatch.setattr(
            keras.metrics.FBetaScore,
            'update_state',
            recording_update_state,
        )
        metric = ku.FBetaScore()
        y_true: np.ndarray = np.zeros((2, 3, 4, 1), dtype='float32')
        y_pred: np.ndarray = np.ones((2, 3, 4, 1), dtype='float32')
        metric.update_state(y_true, y_pred, sample_weight=None)

        assert recorded == [((2, 12), (2, 12), (), ['sample_weight'])]

    def test_result_on_2d_input(self) -> None:
        """На идеальном предсказании F-мера равна единице для каждой строки."""
        metric = ku.FBetaScore()
        metric.update_state(
            np.array([[0, 1], [1, 0]], dtype='float32'),
            np.array([[0.1, 0.8], [0.7, 0.2]], dtype='float32'),
        )
        result: np.ndarray = np.asarray(metric.result())
        assert result.shape == (2,)
        assert np.allclose(result, 1.0, atol=1e-5)

    def test_update_state_accepts_4d_tensors(self) -> None:
        """Метрика не падает на 4D-входах (в отличие от родителя)."""
        metric = ku.FBetaScore()
        metric.update_state(
            np.zeros((2, 3, 4, 1), dtype='float32'),
            np.zeros((2, 3, 4, 1), dtype='float32'),
        )
        result: np.ndarray = np.asarray(metric.result())
        assert np.allclose(result, 0.0)


# ---------------------------------------------------------------------------
# TrainingMode
# ---------------------------------------------------------------------------


class TestTrainingMode:
    """Тесты контекста TrainingMode."""

    def test_learning_phase_inversion(self) -> None:
        """training_mode=True даёт learning_phase=0 (инверсия)."""
        assert ku.TrainingMode(True).learning_phase == 0
        assert ku.TrainingMode(False).learning_phase == 1

    def test_non_bool_rejected(self) -> None:
        """training_mode должен быть строго bool."""
        with pytest.raises(AssertionError):
            ku.TrainingMode('yes')

    def test_enters_and_restores_learning_phase(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Контекст ставит свой learning_phase и восстанавливает исходный."""
        calls: list[Any] = []
        _patch_backend(
            monkeypatch,
            learning_phase=lambda: 123,
            set_learning_phase=calls.append,
        )
        context = ku.TrainingMode(True)
        context.__enter__()
        assert calls == [0]
        context.__exit__(None, None, None)
        assert calls == [0, 123]

    def test_fails_in_keras3(self) -> None:
        """В Keras 3 у backend нет learning_phase — вход в контекст падает."""
        context = ku.TrainingMode(True)
        with pytest.raises(AttributeError, match='learning_phase'):
            context.__enter__()


# ---------------------------------------------------------------------------
# KerasHistory
# ---------------------------------------------------------------------------


class TestKerasHistory:
    """Тесты сохранения, загрузки и группировки истории обучения."""

    def test_accepts_dict_and_history(self) -> None:
        """Обычный dict и callbacks.History разворачиваются в dict истории."""
        history = {'loss': [1.0, 0.5]}
        assert ku.KerasHistory(history).hist is history

        keras_history = keras.callbacks.History()
        keras_history.history = {'loss': [2.0]}
        assert ku.KerasHistory(keras_history).hist == {'loss': [2.0]}

    def test_group_train_val_test(self) -> None:
        """Метрики группируются по train/val/test и базовому имени."""
        history = ku.KerasHistory(
            {
                'loss': [1.0, 0.5],
                'val_loss': [2.0, 0.7],
                'test_loss': [3.0, 0.8],
                'acc': [0.2, 0.4],
            },
        )
        assert history.group() == {
            'loss': {
                'train': [1.0, 0.5],
                'val': [2.0, 0.7],
                'test': [3.0, 0.8],
            },
            'acc': {'train': [0.2, 0.4]},
        }

    def test_group_merges_lr_and_learning_rate(self) -> None:
        """Lr и learning_rate сливаются; берётся первый истинный элемент."""
        history = ku.KerasHistory(
            {
                'lr': [0.0, 0.2],
                'learning_rate': [0.5, 0.3],
                'val_lr': [0.4, 0.6],
            },
        )
        assert history.group() == {
            'lr': {'train': [0.5, 0.3], 'val': [0.4, 0.6]},
        }

    def test_group_renames_learning_rate(self) -> None:
        """Один только learning_rate переименовывается в lr."""
        history = ku.KerasHistory({'learning_rate': [0.1, 0.01]})
        assert history.group() == {'lr': {'train': [0.1, 0.01]}}

    def test_group_merges_disjoint_lr_keys(self) -> None:
        """При слиянии lr/learning_rate берутся недостающие ключи обеих сторон."""
        history = ku.KerasHistory(
            {
                'learning_rate': [1.0, 0.5],
                'test_learning_rate': [0.3, 0.2],
                'val_lr': [0.4, 0.1],
            },
        )
        assert history.group() == {
            'lr': {
                'train': [1.0, 0.5],
                'test': [0.3, 0.2],
                'val': [0.4, 0.1],
            },
        }

    def test_save_and_load_roundtrip(self, tmp_path: Path) -> None:
        """История сохраняется в yaml и читается обратно числами."""
        path = tmp_path / 'hist.yaml'
        original = ku.KerasHistory(
            {
                'loss': [1.0, 0.5],
                'val_loss': [2.0, 0.7],
            },
        )
        original.save(str(path))

        text = path.read_text(encoding='utf-8')
        assert 'loss:' in text
        loaded = ku.KerasHistory.load(str(path))
        assert loaded.hist == {
            'loss': [1.0, 0.5],
            'val_loss': [2.0, 0.7],
        }

    def test_from_csv(self, tmp_path: Path) -> None:
        """CSV от CSVLogger читается, колонка epoch становится индексом."""
        path = tmp_path / 'hist.csv'
        path.write_text(
            'epoch,loss,val_loss\n0,1.0,2.0\n1,0.5,0.7\n',
            encoding='utf-8',
        )
        history = ku.KerasHistory.from_csv(str(path))
        assert history.hist == {
            'loss': [1.0, 0.5],
            'val_loss': [2.0, 0.7],
        }

    def test_show_draws_lr_background(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """При меняющемся lr show рисует фон с его значениями."""
        images = []
        monkeypatch.setattr(plt, 'imshow', lambda *args, **kwargs: images.append(args))
        history = ku.KerasHistory(
            {
                'loss': [1.0, 0.5],
                'lr': [0.1, 0.01],
            },
        )
        try:
            history.show()
        finally:
            plt.close('all')
        # Фон рисуется на каждом из двух подграфиков (loss и lr):
        assert len(images) == 2

    def test_show_without_changing_lr_has_no_background(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Если lr не менялся, фон не рисуется."""
        images = []
        monkeypatch.setattr(plt, 'imshow', lambda *args, **kwargs: images.append(args))
        history = ku.KerasHistory(
            {
                'loss': [1.0, 0.5],
                'lr': [0.01, 0.01],
            },
        )
        try:
            history.show()
        finally:
            plt.close('all')
        assert images == []

    def test_show_without_lr_does_not_touch_background(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Без метрики lr ветка подготовки фона пропускается."""
        images = []
        monkeypatch.setattr(plt, 'imshow', lambda *args, **kwargs: images.append(args))
        history = ku.KerasHistory({'loss': [1.0, 0.5], 'acc': [0.1, 0.2]})
        try:
            history.show()
            titles = [axis.get_title() for axis in plt.gcf().axes]
        finally:
            plt.close('all')
        assert images == []
        assert titles == ['loss', 'acc']

    def test_show_keeps_linear_scale_for_non_loss_metrics(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Логарифмическая шкала включается только для loss и lr."""
        scaled = []
        original = mpl.axes.Axes.set_yscale

        def recording_set_yscale(axis: Any, scale: Any, **kwargs: Any) -> Any:
            scaled.append((axis.get_title(), scale))
            return original(axis, scale, **kwargs)

        monkeypatch.setattr(mpl.axes.Axes, 'set_yscale', recording_set_yscale)
        history = ku.KerasHistory(
            {
                'loss': [1.0, 0.5],
                'acc': [0.1, 0.2],
                'lr': [0.1, 0.01],
            },
        )
        try:
            history.show()
        finally:
            plt.close('all')
        assert scaled == [('loss', 'log'), ('lr', 'log')]


# ---------------------------------------------------------------------------
# Колбеки
# ---------------------------------------------------------------------------


class TestWarmup:
    """Тесты колбека Warmup."""

    def test_first_step_sets_target_and_lowers_lr(self) -> None:
        """Первый шаг запоминает целевой lr и ставит target*step/steps."""
        model = _compiled_model(keras.optimizers.SGD(learning_rate=0.1))
        warmup = ku.Warmup(steps=4)
        warmup.set_model(model)
        assert warmup.target_lr is None
        assert warmup.step == 0

        warmup.on_train_batch_begin(0)
        assert warmup.target_lr == pytest.approx(0.1)
        assert warmup.step == 1
        assert model.optimizer.learning_rate.numpy() == pytest.approx(0.025)

        warmup.on_train_batch_begin(1)
        assert model.optimizer.learning_rate.numpy() == pytest.approx(0.05)

    def test_after_warmup_lr_stops_growing(self) -> None:
        """После steps шагов скорость обучения не меняется."""
        model = _compiled_model(keras.optimizers.SGD(learning_rate=0.1))
        warmup = ku.Warmup(steps=2)
        warmup.set_model(model)

        for batch in range(5):
            warmup.on_train_batch_begin(batch)
        assert warmup.step == 5
        assert model.optimizer.learning_rate.numpy() == pytest.approx(0.1)

    def test_on_epoch_end_writes_lr_to_logs(self) -> None:
        """on_epoch_end дописывает lr в непустой лог."""
        model = _compiled_model(keras.optimizers.SGD(learning_rate=0.1))
        warmup = ku.Warmup(steps=4)
        warmup.set_model(model)
        warmup.on_train_batch_begin(0)

        logs = {'loss': 1.0}
        warmup.on_epoch_end(0, logs)
        assert logs['lr'] == pytest.approx(0.025)

    def test_empty_logs_are_not_updated(self) -> None:
        """Пустой dict заменяется внутри функции, снаружи остаётся пустым."""
        model = _compiled_model(keras.optimizers.SGD(learning_rate=0.1))
        warmup = ku.Warmup(steps=4)
        warmup.set_model(model)
        warmup.on_train_batch_begin(0)

        logs: dict[str, Any] = {}
        warmup.on_epoch_end(0, logs)
        assert logs == {}

    def test_epoch_end_after_warmup_does_not_write_lr(self) -> None:
        """После завершения прогрева on_epoch_end не трогает логи."""
        model = _compiled_model(keras.optimizers.SGD(learning_rate=0.1))
        warmup = ku.Warmup(steps=1)
        warmup.set_model(model)
        warmup.on_train_batch_begin(0)
        warmup.on_train_batch_begin(1)
        assert warmup.step == 2

        logs = {'loss': 1.0}
        warmup.on_epoch_end(0, logs)
        assert logs == {'loss': 1.0}

    def test_batch_end_is_alias_and_restart_resets(self) -> None:
        """on_train_batch_end — алиас, restart сбрасывает состояние."""
        assert ku.Warmup.on_train_batch_end is ku.Warmup.on_epoch_end

        warmup = ku.Warmup(steps=2)
        warmup.set_model(_compiled_model())
        warmup.on_train_batch_begin(0)
        warmup.restart()
        assert warmup.target_lr is None
        assert warmup.step == 0


class TestTestCallback:
    """Тесты колбека TestCallback."""

    class _FakeModel:
        """Модель с записанными вызовами evaluate."""

        metrics_names = ['loss', 'acc']  # noqa: RUF012

        def __init__(self) -> None:
            self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        def evaluate(self, *args: Any, **kwargs: Any) -> Any:
            self.calls.append((args, kwargs))
            return [1.0, 0.5]

    def test_init_without_args_uses_model_data(self) -> None:
        """Без аргументов данные берутся из атрибута модели."""
        callback = ku.TestCallback()
        assert callback.data_from_model is True
        assert callback.name == 'test'
        assert callback.data_name == 'test_data'
        assert callback.kwargs == {'verbose': 0}

    def test_init_with_args(self) -> None:
        """При переданных аргументах data_from_model=False."""
        data = (np.zeros((2, 2)), np.zeros((2, 2)))
        callback = ku.TestCallback(data, name='validation')
        assert callback.data_from_model is False
        assert callback.args == (data,)
        assert callback.name == 'validation'

    def test_on_epoch_end_writes_metrics(self) -> None:
        """Метрики evaluate попадают в лог с префиксом имени."""
        model = self._FakeModel()
        data = (np.zeros((2, 2)), np.zeros((2, 2)))
        callback = ku.TestCallback(data)
        callback.set_model(model)

        logs: dict[str, Any] = {}
        callback.on_epoch_end(0, logs)
        assert logs == {'test_loss': 1.0, 'test_acc': 0.5}
        assert model.calls == [((data,), {'verbose': 0})]

    def test_data_from_model(self) -> None:
        """prepare_model вшивает данные, evaluate получает их из модели."""
        model = self._FakeModel()
        callback = ku.TestCallback()
        callback.set_model(model)
        ku.TestCallback.prepare_model(model, 'DATA')

        callback.on_epoch_end(0, {})
        assert model.calls == [(('DATA',), {'verbose': 0})]

    def test_prepare_model_rejects_existing_attribute(self) -> None:
        """Повторная вшивка данных запрещена."""
        model = self._FakeModel()
        ku.TestCallback.prepare_model(model, 'DATA')
        with pytest.raises(AssertionError):
            ku.TestCallback.prepare_model(model, 'DATA2')

    def test_kwargs_only_goes_to_evaluate(self) -> None:
        """Колбек с одними kwargs не считает себя model-режимом."""
        model = self._FakeModel()
        callback = ku.TestCallback(verbose=1)
        callback.set_model(model)

        assert callback.data_from_model is False
        assert callback.args == ()
        callback.on_epoch_end(0, {})
        assert model.calls == [((), {'verbose': 0})]


class TestPlotHistory:
    """Тесты колбека PlotHistory."""

    @staticmethod
    def _model() -> Any:
        return types.SimpleNamespace(
            history={'loss': [1.0, 0.5], 'val_loss': [2.0, 0.7]},
        )

    def test_saves_history_without_showing(self, tmp_path: Path) -> None:
        """При show=False история сохраняется, графики не рисуются."""
        path = tmp_path / 'hist.yaml'
        callback = ku.PlotHistory(file2save=str(path), show=False)
        callback.set_model(self._model())

        callback.on_epoch_end(0, {})
        loaded = ku.KerasHistory.load(str(path))
        assert loaded.hist == {
            'loss': [1.0, 0.5],
            'val_loss': [2.0, 0.7],
        }

    def test_show_true_clears_and_draws(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """При show=True вызываются очистка, отрисовка и plt.show."""
        calls = []
        monkeypatch.setattr(ku, 'cls', lambda: calls.append('cls'), raising=False)
        monkeypatch.setattr(ku.KerasHistory, 'show', lambda self: calls.append('show'))
        monkeypatch.setattr(plt, 'show', lambda: calls.append('plt.show'))

        callback = ku.PlotHistory(show=True)
        callback.set_model(self._model())
        callback.on_epoch_end(0, {})
        assert calls == ['cls', 'show', 'plt.show']


class TestAutoFinetune:
    """Тесты колбека AutoFinetune."""

    def test_defaults(self) -> None:
        """По умолчанию lr сохраняется, лучшие веса не восстанавливаются."""
        callback = ku.AutoFinetune()
        assert callback.is_pretrain is True
        assert callback.lr_on_finetune == 'same'
        assert callback.stop_on_lr_less_than == 1e-10
        assert callback.do_on_restart is None
        assert callback.restore_best_weights is False
        assert not hasattr(callback, 'restore_best_weights_after_finetune')

    def test_restore_best_weights_kwarg_is_moved(self) -> None:
        """restore_best_weights откладывается до конца тонкой настройки."""
        callback = ku.AutoFinetune(restore_best_weights=True)
        assert callback.restore_best_weights_after_finetune is True
        assert callback.restore_best_weights is False

    def test_seven_positional_args_raise_index_error(self) -> None:
        """Проверка len(args)>=7 обращается к args[7] и падает."""
        with pytest.raises(IndexError):
            ku.AutoFinetune(
                'same',
                1e-10,
                None,
                'loss',
                0.0,
                0,
                0,
                'min',
                None,
                True,
            )

    def test_eight_positional_args_use_wrong_index(self) -> None:
        """Попытка записать args[7] в tuple падает: позиционный путь сломан."""
        with pytest.raises(TypeError, match='tuple'):
            ku.AutoFinetune(
                'same',
                1e-10,
                None,
                'loss',
                0.0,
                2,
                0,
                'min',
                None,
                True,
                5,
            )

    def test_on_train_begin_resolves_same_lr(self) -> None:
        """'same' заменяется текущей скоростью обучения модели."""
        model = _compiled_model(keras.optimizers.Adam(learning_rate=0.001))
        callback = ku.AutoFinetune('same', monitor='loss')
        callback.set_model(model)

        callback.on_train_begin()
        assert callback.lr_on_finetune == pytest.approx(0.001)

    @pytest.mark.parametrize('lr_on_finetune', [0.5, None])
    def test_on_train_begin_keeps_explicit_lr(self, lr_on_finetune: Any) -> None:
        """Число или None не заменяются текущим lr."""
        callback = ku.AutoFinetune(lr_on_finetune, monitor='loss')
        callback.set_model(_compiled_model())
        callback.on_train_begin()
        assert callback.lr_on_finetune == lr_on_finetune

    def test_on_epoch_end_does_not_stop_on_good_metric(self) -> None:
        """При хорошей метрике обучение не останавливается."""
        model = _compiled_model()
        callback = ku.AutoFinetune('same', monitor='loss')
        callback.set_model(model)
        callback.on_train_begin()

        callback.on_epoch_end(0, {'loss': 1.0})
        assert callback.is_pretrain is True
        assert model.stop_training is False

    def test_transition_to_finetune_resumes_training(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """После перекомпиляции обучение продолжается с новым lr."""
        model = _compiled_model(keras.optimizers.Adam(learning_rate=0.001))
        recompiled = []
        restarted = []

        def fake_recompile(
            model_to_recompile: Any,
            make_train_function: Any = False,
        ) -> Any:
            recompiled.append(make_train_function)
            return model_to_recompile

        monkeypatch.setattr(ku, 'recompile_model', fake_recompile)
        callback = ku.AutoFinetune(
            lr_on_finetune=0.5,
            monitor='loss',
            do_on_restart=lambda: restarted.append(True),
        )
        callback.set_model(model)
        callback.on_train_begin()

        model.stop_training = True
        callback.on_epoch_end(0, {'loss': 1.0})

        assert callback.is_pretrain is False
        assert model.trainable is True
        assert recompiled == [True]
        assert model.stop_training is False
        assert restarted == [True]
        assert model.optimizer.learning_rate.numpy() == pytest.approx(0.5)

    def test_low_lr_transition_fails_on_recompile(self) -> None:
        """Низкий lr сразу включает второй этап, а recompile_model падает."""
        model = _compiled_model(keras.optimizers.Adam(learning_rate=1e-12))
        callback = ku.AutoFinetune('same', 1e-10, monitor='loss')
        callback.set_model(model)
        callback.on_train_begin()

        model.stop_training = True
        with pytest.raises(AttributeError, match='distribute_strategy'):
            callback.on_epoch_end(0, {'loss': 1.0})
        assert model.stop_training is True

    def test_on_train_begin_does_nothing_after_pretrain(self) -> None:
        """На втором этапе lr_on_finetune уже не пересчитывается."""
        callback = ku.AutoFinetune('same', monitor='loss')
        callback.set_model(_compiled_model())
        callback.is_pretrain = False

        callback.on_train_begin()
        assert callback.lr_on_finetune == 'same'

    def test_transition_without_lr_limit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """stop_on_lr_less_than=None: обучение продолжается без смены lr."""
        recompiled: list[dict[str, Any]] = []

        def fake_recompile(model: Any, **kwargs: Any) -> Any:
            recompiled.append(kwargs)
            return model

        monkeypatch.setattr(ku, 'recompile_model', fake_recompile)
        model = _compiled_model(keras.optimizers.SGD(learning_rate=0.1))
        callback = ku.AutoFinetune(
            lr_on_finetune=None,
            stop_on_lr_less_than=None,
            monitor='loss',
        )
        callback.set_model(model)
        callback.on_train_begin()

        model.stop_training = True
        callback.on_epoch_end(0, {'loss': 1.0})

        assert callback.is_pretrain is False
        assert recompiled == [{'make_train_function': True}]
        assert model.stop_training is False
        assert model.optimizer.learning_rate.numpy() == pytest.approx(0.1)

    def test_high_lr_limit_does_not_stop_after_restart(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """После restart порог stop_on_lr_less_than не проверяется повторно."""
        monkeypatch.setattr(ku, 'recompile_model', lambda model, **kwargs: model)
        model = _compiled_model(keras.optimizers.SGD(learning_rate=0.1))
        callback = ku.AutoFinetune(
            'same',
            stop_on_lr_less_than=1.0,
            monitor='loss',
        )
        callback.set_model(model)
        callback.on_train_begin()
        assert callback.lr_on_finetune == pytest.approx(0.1)

        model.stop_training = True
        callback.on_epoch_end(0, {'loss': 1.0})

        assert callback.is_pretrain is False
        assert model.stop_training is False


class TestEndToEndEarlyStopping:
    """Тесты EndToEndEarlyStopping."""

    def test_restores_best_values_on_train_begin(self) -> None:
        """Лучшие значения и веса переживают повторный on_train_begin."""
        callback = ku.EndToEndEarlyStopping(patience=1)
        callback.best = 0.3
        callback.best_weights = [1, 2]
        callback.set_model(object())

        callback.on_train_begin()
        assert callback.best == 0.3
        assert callback.best_weights == [1, 2]

    def test_new_callback_gets_none_best(self) -> None:
        """Если лучших значений ещё не было, они остаются None."""
        callback = ku.EndToEndEarlyStopping(patience=1)
        callback.set_model(object())

        callback.on_train_begin()
        assert callback.best is None
        assert callback.best_weights is None


# ---------------------------------------------------------------------------
# Остановка по сигналу и TensorBoard
# ---------------------------------------------------------------------------


class TestSoftExit:
    """Тесты мягкого выхода."""

    def test_soft_exit_raises_system_exit(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """soft_exit печатает сообщение и завершает программу с кодом 0."""
        with pytest.raises(SystemExit) as exc:
            ku.soft_exit()
        assert exc.value.code == 0
        output = capsys.readouterr().out
        assert 'Получен сигнал завершения работы программы' in output
        assert 'Обучение завершается' in output


class TestDoOnKill:
    """Тесты колбека DoOnKill."""

    @staticmethod
    def _patch_signal(monkeypatch: pytest.MonkeyPatch) -> Any:
        seen = []
        monkeypatch.setattr(
            signal,
            'signal',
            lambda signum, handler: seen.append((signum, handler)),
        )
        return seen

    def test_default_binds_sigterm(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """По умолчанию перехватывается SIGTERM и on_train_end."""
        monkeypatch.setattr(ku.DoOnKill, 'stop', False)
        seen = self._patch_signal(monkeypatch)
        callback = ku.DoOnKill()

        assert seen[0][0] is signal.SIGTERM
        assert callback.on_train_end == callback.do_on_event
        assert callback.exit_func is ku.soft_exit

    def test_set_stop_and_do_on_event(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """set_stop ставит флаг, do_on_event вызывает exit_func и сбрасывает его."""
        monkeypatch.setattr(ku.DoOnKill, 'stop', False)
        self._patch_signal(monkeypatch)
        calls = []
        callback = ku.DoOnKill(exit_func=lambda *args: calls.append(args))

        callback.do_on_event()
        assert calls == []

        callback.set_stop(signal.SIGTERM, None)
        assert ku.DoOnKill.stop is True
        callback.do_on_event()
        # exit_func получает сам колбек первым аргументом:
        assert calls == [(callback,)]
        assert ku.DoOnKill.stop is False

    def test_multiple_events_and_signal_instance(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Список событий привязывается целиком, Signals оборачивается в список."""
        monkeypatch.setattr(ku.DoOnKill, 'stop', False)
        seen = self._patch_signal(monkeypatch)
        callback = ku.DoOnKill(
            ['on_train_begin', 'on_epoch_end'],
            exit_func=lambda *args: None,
            stop_signals=signal.SIGINT,
        )
        assert callback.on_train_begin == callback.do_on_event
        assert callback.on_epoch_end == callback.do_on_event
        assert [item[0] for item in seen] == [signal.SIGINT]

    def test_string_signal_is_iterated_by_characters(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Строка проходит проверку на iterable и перебирается по символам."""
        monkeypatch.setattr(ku.DoOnKill, 'stop', False)
        seen = self._patch_signal(monkeypatch)
        ku.DoOnKill(stop_signals='AB')
        assert [item[0] for item in seen] == ['A', 'B']

    def test_invalid_signal_type(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Не сигнал и не iterable — ValueError."""
        self._patch_signal(monkeypatch)
        with pytest.raises(ValueError, match='stop_signals'):
            ku.DoOnKill(stop_signals=42)

    @pytest.mark.parametrize('method_name', ['bad_method', 'on_train'])
    def test_invalid_event_name(
        self,
        monkeypatch: pytest.MonkeyPatch,
        method_name: str,
    ) -> None:
        """Имя события должно соответствовать шаблону on_*_{begin,end}."""
        self._patch_signal(monkeypatch)
        with pytest.raises(ValueError, match='Некорректный метод'):
            ku.DoOnKill(stop_on=method_name)

    def test_unknown_event_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Правильное по шаблону, но несуществующее событие запрещено."""
        self._patch_signal(monkeypatch)
        with pytest.raises(ValueError, match='Неизвестный метод'):
            ku.DoOnKill(stop_on='on_foo_end')

    def test_exit_func_none_does_not_bind_events(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """При exit_func=None обработчики событий не подменяются."""
        monkeypatch.setattr(ku.DoOnKill, 'stop', False)
        self._patch_signal(monkeypatch)
        callback = ku.DoOnKill(exit_func=None)
        assert callback.on_train_end.__func__ is not ku.DoOnKill.do_on_event


class TestCarefulStopping:
    """Тесты CarefulStopping."""

    def test_do_on_kill_raises_error(self) -> None:
        """do_on_kill поднимает заданный тип ошибки с описанием."""
        stopping = ku.CarefulStopping(ValueError, 'desc')
        with pytest.raises(ValueError, match='desc'):
            stopping.do_on_kill()

    def test_default_error_class(self) -> None:
        """По умолчанию используется RuntimeError."""
        stopping = ku.CarefulStopping()
        with pytest.raises(RuntimeError):
            stopping.do_on_kill()

    def test_context_swallows_only_its_error(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Контекст печатает описание и не пропускает чужие ошибки."""
        stopping = ku.CarefulStopping(ValueError, 'desc')
        with stopping.context():
            msg = 'boom'
            raise ValueError(msg)
        assert 'desc' in capsys.readouterr().out

        with pytest.raises(TypeError), stopping.context():  # noqa: PT012
            msg = 'other'
            raise TypeError(msg)

    def test_callback_raises_and_keeps_stop_flag(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Ошибка из колбека не доходит до сброса флага остановки."""
        monkeypatch.setattr(ku.DoOnKill, 'stop', False)
        monkeypatch.setattr(signal, 'signal', lambda signum, handler: None)
        stopping = ku.CarefulStopping(ValueError, 'desc')
        callback = stopping.get_callback('on_epoch_end')

        assert isinstance(callback, ku.DoOnKill)
        callback.set_stop(signal.SIGTERM, None)
        with pytest.raises(ValueError, match='desc'):
            callback.do_on_event()
        assert ku.DoOnKill.stop is True


class TestTensorBoardContext:
    """Тесты TensorBoardContext."""

    def test_init_with_log_dir(self, tmp_path: Path) -> None:
        """Колбек TensorBoard создаётся из аргументов, порт по умолчанию."""
        context = ku.TensorBoardContext(log_dir=str(tmp_path))
        assert isinstance(context.tb_cbk, keras.callbacks.TensorBoard)
        assert context.tb_cbk.log_dir == str(tmp_path)
        assert context.port == 6006

    def test_init_with_callback_and_port(self, tmp_path: Path) -> None:
        """Готовый колбек и порт принимаются без передачи port в TensorBoard."""
        callback = keras.callbacks.TensorBoard(log_dir=str(tmp_path))
        context = ku.TensorBoardContext(callback, port=6007)
        assert context.tb_cbk is callback
        assert context.port == 6007

    def test_init_with_callback_kwarg(self, tmp_path: Path) -> None:
        """Колбек можно передать через tensor_board_callback."""
        callback = keras.callbacks.TensorBoard(log_dir=str(tmp_path))
        context = ku.TensorBoardContext(tensor_board_callback=callback)
        assert context.tb_cbk is callback
        assert context.port == 6006

    def test_port_kwarg_without_callback_fails(self, tmp_path: Path) -> None:
        """Keras 3 TensorBoard не принимает port — старый вызов падает."""
        with pytest.raises(TypeError, match='port'):
            ku.TensorBoardContext(log_dir=str(tmp_path), port=6007)

    def test_run_service_configures_and_launches(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """run_service настраивает демон и возвращает URL."""
        configured = []

        class FakeTensorBoard:
            def configure(self, **kwargs: Any) -> None:
                configured.append(kwargs)

            def launch(self) -> Any:
                return 'http://host:6010/'

        # tensorboard.program — LazyModule, поэтому подменяем модуль tb целиком:
        fake_tb = types.SimpleNamespace(
            program=types.SimpleNamespace(TensorBoard=FakeTensorBoard),
        )
        monkeypatch.setattr(ku, 'tb', fake_tb)
        url = ku.TensorBoardContext.run_service(str(tmp_path))

        assert url == 'http://host:6010/'
        assert configured == [
            {
                'bind_all': True,
                'load_fast': False,
                'logdir': str(tmp_path),
            },
        ]

    def test_run_default_port_and_enter_exit(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """run() разбирает порт из URL, __enter__ отдаёт колбек, __exit__ печатает."""
        calls: list[str] = []

        def run_service(log_dir: str) -> str:
            calls.append(log_dir)
            return 'http://host:6010/'

        monkeypatch.setattr(
            ku.TensorBoardContext,
            'run_service',
            staticmethod(run_service),
        )
        context = ku.TensorBoardContext(log_dir=str(tmp_path))
        context.show_info = lambda: calls.append('show_info')

        returned = context.__enter__()
        assert returned is context.tb_cbk
        assert context.port == '6010'

        context.__exit__(None, None, None)
        assert calls == [str(tmp_path), 'show_info']

    def test_run_non_default_port_fails_in_real_method(self, tmp_path: Path) -> None:
        """Реальный run_service принимает только log_dir — порт ломает вызов."""
        context = ku.TensorBoardContext(log_dir=str(tmp_path))
        context.port = 6007
        with pytest.raises(TypeError, match='run_service'):
            context.run()

    def test_run_non_default_port_with_patched_service(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """С подменой run_service порт передаётся и снова читается из URL."""
        calls: list[tuple[str, int]] = []

        def run_service(log_dir: str, port: int) -> str:
            calls.append((log_dir, port))
            return 'http://host:6011/'

        monkeypatch.setattr(
            ku.TensorBoardContext,
            'run_service',
            staticmethod(run_service),
        )
        context = ku.TensorBoardContext(log_dir=str(tmp_path))
        context.port = 6007
        context.run()

        assert calls == [(str(tmp_path), 6007)]
        assert context.port == '6011'

    def test_show_info_delegates(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """show_info передаёт log_dir и текущий порт в classmethod."""
        recorded = []
        monkeypatch.setattr(
            ku.TensorBoardContext,
            'show_tensor_board_info',
            classmethod(
                lambda cls, log_dir, port=6006: recorded.append((log_dir, port)),
            ),
        )
        context = ku.TensorBoardContext(
            log_dir=str(tmp_path),
        )
        context.port = 6007
        context.show_info()
        assert recorded == [(str(tmp_path), 6007)]

    def test_show_tensor_board_info_command(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Для стандартного порта --port не выводится, для другого — выводится."""
        path = str(tmp_path)
        ku.TensorBoardContext.show_tensor_board_info(path)
        default_output = capsys.readouterr().out
        assert os.path.abspath(path) in default_output
        assert '--port=' not in default_output

        ku.TensorBoardContext.show_tensor_board_info(path, 6007)
        custom_output = capsys.readouterr().out
        assert '--port=6007' in custom_output

    def test_default_ports_set(self) -> None:
        """Стандартными считаются None, 6006 и строка '6006'."""
        assert ku.TensorBoardContext.default_ports == {None, 6006, '6006'}


# ---------------------------------------------------------------------------
# Перекомпиляция и дистилляция
# ---------------------------------------------------------------------------


class TestRecompileModel:
    """Тесты recompile_model."""

    def test_fails_on_real_model_in_keras3(self) -> None:
        """У Functional-модели Keras 3 нет distribute_strategy."""
        with pytest.raises(AttributeError, match='distribute_strategy'):
            ku.recompile_model(_compiled_model())

    def test_recompiles_with_same_config(self) -> None:
        """Конфигурация компиляции копируется, train-функция — по флагу."""

        class Strategy:
            def scope(self) -> Any:
                return contextlib.nullcontext()

        class FakeModel:
            def __init__(self) -> None:
                self.distribute_strategy = Strategy()
                self.configs: list[Any] = []
                self.train_functions = 0

            def get_compile_config(self) -> Any:
                return {'loss': 'mse'}

            def compile_from_config(self, config: Any) -> None:
                self.configs.append(config)

            def make_train_function(self) -> None:
                self.train_functions += 1

        model = FakeModel()
        assert ku.recompile_model(model) is model
        assert model.configs == [{'loss': 'mse'}]
        assert model.train_functions == 0

        ku.recompile_model(model, make_train_function=True)
        assert model.configs == [{'loss': 'mse'}, {'loss': 'mse'}]
        assert model.train_functions == 1


class TestDistiller:
    """Тесты дистилляции Distiller."""

    @staticmethod
    def _student() -> keras.Model:
        inp = layers.Input((4, 4, 3))
        out = layers.Dense(2, activation='softmax')(layers.Flatten()(inp))
        return models.Model(inp, out)

    def test_init(self) -> None:
        """Ученик и учитель сохраняются, loss_tracker создаётся."""
        student, teacher = self._student(), self._student()
        distiller = ku.Distiller(student, teacher)

        assert distiller.student is student
        assert distiller.teacher is teacher
        assert distiller.loss_tracker.name == 'loss'
        assert distiller.gc == 0

    def test_call_delegates_to_student(self) -> None:
        """Call просто вызывает ученика."""
        student, teacher = self._student(), self._student()
        distiller = ku.Distiller(student, teacher)
        data: np.ndarray = np.zeros((2, 4, 4, 3), dtype='float32')

        assert np.allclose(distiller.call(data), student(data))

    def test_compile_resolves_string_losses(self) -> None:
        """Строковые имена потерь заменяются функциями."""
        distiller = ku.Distiller(self._student(), self._student())
        distiller.compile(
            optimizer='adam',
            metrics=[],
            student_loss_fn='mse',
            distillation_loss_fn='kld',
            alpha=0.2,
            temperature=4,
        )
        assert callable(distiller.student_loss_fn)
        assert callable(distiller.distillation_loss_fn)
        assert distiller.alpha == 0.2
        assert distiller.temperature == 4
        assert isinstance(distiller.optimizer, keras.optimizers.Optimizer)

    def test_compile_keeps_callable_losses(self) -> None:
        """Готовые объекты потерь сохраняются как есть."""
        student_loss = keras.losses.MeanSquaredError()
        distillation_loss = keras.losses.KLDivergence()
        distiller = ku.Distiller(self._student(), self._student())
        distiller.compile(
            optimizer='adam',
            metrics=[],
            student_loss_fn=student_loss,
            distillation_loss_fn=distillation_loss,
        )
        assert distiller.student_loss_fn is student_loss
        assert distiller.distillation_loss_fn is distillation_loss

    def test_compile_invalid_loss(self) -> None:
        """Неизвестное имя потери даёт ValueError."""
        distiller = ku.Distiller(self._student(), self._student())
        with pytest.raises(ValueError, match='Could not interpret loss'):
            distiller.compile(
                optimizer='adam',
                metrics=[],
                student_loss_fn='not_a_loss',
            )

    def test_compute_loss(self) -> None:
        """При одинаковых учителе и ученике остаётся только student loss."""
        model = self._student()
        distiller = ku.Distiller(model, model)
        distiller.compile(
            optimizer='adam',
            metrics=[],
            student_loss_fn='mse',
            distillation_loss_fn='kld',
            alpha=0.2,
            temperature=4,
        )
        data: np.ndarray = np.zeros((2, 4, 4, 3), dtype='float32')
        target: np.ndarray = np.zeros((2, 2), dtype='float32')
        y_pred = distiller.call(data)

        student_loss = float(np.mean(np.square(target - y_pred)))
        loss = distiller.compute_loss(x=data, y=target, y_pred=y_pred)

        assert np.allclose(loss, 0.2 * student_loss, atol=1e-6)
        assert np.allclose(distiller.loss_tracker.result(), np.mean(loss), atol=1e-6)

    def test_fit_not_implemented_for_numpy_backend(self) -> None:
        """Метод fit в numpy backend не реализован."""
        distiller = ku.Distiller(self._student(), self._student())
        distiller.compile(optimizer='adam', metrics=[], student_loss_fn='mse')
        data: np.ndarray = np.zeros((2, 4, 4, 3), dtype='float32')
        target: np.ndarray = np.zeros((2, 2), dtype='float32')
        with pytest.raises(NotImplementedError, match='NumPy backend'):
            distiller.fit(data, target, epochs=1, verbose=0)


# ---------------------------------------------------------------------------
# Выбор реализации keras через KERAS_MODULE
# ---------------------------------------------------------------------------


class TestKerasModuleSelection:
    """Проверки ветвления импорта keras по переменной KERAS_MODULE.

    Модуль исполняется заново с подставленными в sys.modules реализациями,
    чтобы пройти все ветки выбора, не устанавливая tf_keras и tfmot.
    """

    @staticmethod
    def _load(
        monkeypatch: pytest.MonkeyPatch,
        keras_module: str,
        modules: Any = (),
    ) -> Any:
        """Исполняет исходник keras_utils.py с заданным KERAS_MODULE."""
        source_path = ku.__file__
        with open(source_path, encoding='utf-8') as stream:
            source = stream.read()

        for name, module in modules:
            monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setenv('KERAS_MODULE', keras_module)

        variant = types.ModuleType(
            'keras_utils_variant_' + keras_module.replace('.', '_'),
        )
        variant.__file__ = source_path
        exec(compile(source, source_path, 'exec'), variant.__dict__)  # noqa: S102
        return variant

    @staticmethod
    def _package(name: str, **attributes: Any) -> Any:
        """Создаёт модуль-заглушку с заданными атрибутами."""
        module = types.ModuleType(name)
        for key, value in attributes.items():
            setattr(module, key, value)
        return module

    @pytest.mark.parametrize('value', ['tf_keras', 'TF_KERAS'])
    def test_tf_keras_variant(
        self,
        monkeypatch: pytest.MonkeyPatch,
        value: str,
    ) -> None:
        """Ветка tf_keras импортирует одноимённый модуль."""
        variant = self._load(monkeypatch, value, [('tf_keras', keras)])
        assert variant.keras is keras
        assert variant.layers is keras.layers

    def test_tf_keras_variant_in_keras3(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """From tensorflow import keras берёт keras из tensorflow."""
        tensorflow = self._package('tensorflow', keras=keras)
        variant = self._load(monkeypatch, 'tf.keras', [('tensorflow', tensorflow)])
        assert variant.keras is keras

    def test_tfmot_variant(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Ветка tfmot берёт compat-keras из tensorflow_model_optimization."""
        compat = self._package(
            'tensorflow_model_optimization.python.core.keras.compat',
            keras=keras,
        )
        keras_package = self._package(
            'tensorflow_model_optimization.python.core.keras',
            compat=compat,
        )
        core = self._package(
            'tensorflow_model_optimization.python.core',
            keras=keras_package,
        )
        python = self._package('tensorflow_model_optimization.python', core=core)
        root = self._package('tensorflow_model_optimization', python=python)
        modules = [
            ('tensorflow_model_optimization', root),
            ('tensorflow_model_optimization.python', python),
            ('tensorflow_model_optimization.python.core', core),
            ('tensorflow_model_optimization.python.core.keras', keras_package),
            (
                'tensorflow_model_optimization.python.core.keras.compat',
                compat,
            ),
        ]
        variant = self._load(monkeypatch, 'tfmot', modules)
        assert variant.keras is keras

    def test_unknown_value_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Неизвестное значение KERAS_MODULE даёт ValueError."""
        with pytest.raises(ValueError, match='Неожиданное значение'):
            self._load(monkeypatch, 'theano')
