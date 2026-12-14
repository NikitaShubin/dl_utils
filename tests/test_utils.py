"""Тесты utils.py: изображения, файлы, логирование и служебные утилиты.

Тесты закрепляют публичное поведение модуля и отдельные известные
ограничения, которые пока остаются в коде.
"""

# Тесты намеренно обращаются к приватным функциям, используют временные пути
# и упрощённые заглушки с неиспользуемыми аргументами.
# ruff: noqa: ANN401, ARG001, ARG002, ARG005, B018, FBT003, N802, PTH100, PTH110, PTH112, PTH123, PT011, S311, SIM115, SLF001

import logging
import os
import random
import sys
import types
import zipfile
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import utils

# ============================================================================
# Вспомогательные функции и классы (должны быть importable для multiprocessing)
# ============================================================================


def _mp_double(x: Any) -> Any:
    """Удваивает значение — для тестов mpmap."""
    return x * 2


def _mp_add(a: Any, b: Any) -> Any:
    """Складывает два значения — для тестов mpmap."""
    return a + b


def _mp_pow(a: Any, b: Any) -> Any:
    """Возводит a в степень b — для тестов mpmap."""
    return a**b


class _Functor:
    """Функтер с методом __call__ — для теста exec_Functor."""

    def __call__(self, x: Any) -> Any:
        return x + 1


def _write_video(
    path: Any,
    num_frames: Any = 3,
    size: Any = (8, 6),
    fps: Any = 5,
) -> Any:
    """Записывает маленькое MJPG-видео и возвращает путь."""
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    for ind in range(num_frames):
        frame: np.ndarray = np.full((size[1], size[0], 3), ind * 80, np.uint8)
        writer.write(frame)
    writer.release()
    return str(path)


def _write_image(path: Any, color: Any, size: Any = (24, 32)) -> Any:
    """Записывает однотонное BGR-изображение и возвращает путь."""
    img: np.ndarray = np.full((size[0], size[1], 3), color, np.uint8)
    cv2.imwrite(str(path), img)
    return str(path)


# ============================================================================
# Работа с изображениями
# ============================================================================


class TestImageBasics:
    """Обрезка, цвета, маски и текстовые спрайты."""

    def test_autocrop_uniform_image_returns_none(self) -> None:
        """Полностью однотонное изображение обрезается в None."""
        assert utils.autocrop(np.zeros((10, 10, 3), np.uint8)) is None
        assert utils.autocrop(np.full((5, 7), 42, np.uint8)) is None

    def test_autocrop_removes_monotone_border(self) -> None:
        """Обрезка убирает однотонную рамку вокруг объекта."""
        img: np.ndarray = np.zeros((10, 10, 3), np.uint8)
        img[2:8, 3:7] = 200
        cropped = utils.autocrop(img)
        assert cropped.shape == (6, 4, 3)
        assert np.all(cropped == 200)

    def test_autocrop_grayscale(self) -> None:
        """Обрезка работает и для двумерных изображений."""
        img: np.ndarray = np.zeros((6, 6), np.uint8)
        img[1:5, 2:4] = 7
        assert utils.autocrop(img).shape == (4, 2)

    def test_dtype_like(self) -> None:
        """dtype_like берёт dtype массива, первого элемента или тип значения."""
        assert utils.dtype_like(np.zeros(2, np.uint8)) == np.uint8
        assert utils.dtype_like([1.0, 2.0]) is float
        assert utils.dtype_like((np.int16(1),)) == np.int16
        assert utils.dtype_like(5) is int

    def test_color2img_scalar_int_gives_uint8(self) -> None:
        """Целочисленный скалярный цвет даёт uint8-изображение."""
        img = utils.color2img(3, (2, 4))
        assert img.shape == (2, 4)
        assert img.dtype == np.uint8
        assert np.all(img == 3)

    def test_color2img_variants(self) -> None:
        """Различные формы цвета и размера поддерживаются."""
        assert utils.color2img([7], (2, 2)).shape == (2, 2)
        assert utils.color2img((1, 2, 3), (2, 2)).shape == (2, 2, 3)
        assert utils.color2img((1, 2, 3), (2, 2, 1)).shape == (2, 2, 3)
        assert utils.color2img((1, 2, 3), (2, 2, 3)).shape == (2, 2, 3)
        assert utils.color2img((1.0, 2.0, 3.0), (2, 2, 3)).dtype == np.float64

    def test_color2img_channel_mismatch_raises(self) -> None:
        """Несовпадение числа каналов цвета и изображения — ValueError."""
        with pytest.raises(ValueError, match='Несовпадение числа каналов'):
            utils.color2img((1, 2), (2, 2, 3))

    def test_overlap_with_alpha_rgb_rgba(self) -> None:
        """Наложение RGBA-водяного знака на RGB-изображение."""
        image: np.ndarray = np.full((4, 4, 3), 100, np.uint8)
        watermark: np.ndarray = np.zeros((4, 4, 4), np.uint8)
        watermark[..., 0] = 200
        watermark[..., 3] = 128
        result = utils.overlap_with_alpha(image, watermark)
        assert result.shape == (4, 4, 3)
        assert result.dtype == np.uint8
        assert not np.array_equal(result, image)

    @pytest.mark.parametrize(
        ('image_shape', 'expected_shape'),
        [((4, 4), (4, 4)), ((4, 4, 1), (4, 4, 1)), ((4, 4, 4), (4, 4, 4))],
    )
    def test_overlap_with_alpha_other_image_kinds(
        self,
        image_shape: Any,
        expected_shape: Any,
    ) -> None:
        """Наложение работает для серого, одноканального и RGBA-изображения."""
        image: np.ndarray = np.full(image_shape, 100, np.uint8)
        watermark: np.ndarray = np.zeros((4, 4, 4), np.uint8)
        watermark[..., 3] = 128
        result = utils.overlap_with_alpha(image, watermark)
        assert result.shape == expected_shape
        assert result.dtype == np.uint8

    def test_overlap_with_alpha_float_and_watermark_return(self) -> None:
        """Вещественные изображения не нормализуются повторно."""
        image: np.ndarray = np.full((4, 4, 3), 0.5, np.float32)
        watermark: np.ndarray = np.zeros((4, 4, 4), np.float32)
        watermark[..., 0] = 0.8
        watermark[..., 3] = 0.5
        result, used_watermark = utils.overlap_with_alpha(
            image,
            watermark,
            return_with_watermark=True,
        )
        assert result.dtype == np.float32
        assert result.shape == (4, 4, 3)
        assert used_watermark.shape == (4, 4, 4)
        assert used_watermark.dtype == np.float32

        # float64 нормализуется к float32 и возвращается обратно:
        image64: np.ndarray = np.full((4, 4, 3), 0.5, np.float64)
        watermark64: np.ndarray = np.zeros((4, 4, 4), np.float64)
        watermark64[..., 3] = 0.5
        result64 = utils.overlap_with_alpha(image64, watermark64)
        assert result64.dtype == np.float64

    def test_overlap_with_alpha_channel_assertions(self) -> None:
        """Водяной знак без альфаканала и другой размер — AssertionError."""
        image: np.ndarray = np.zeros((4, 4, 3), np.uint8)
        with pytest.raises(AssertionError):
            utils.overlap_with_alpha(image, np.zeros((4, 4, 3), np.uint8))
        with pytest.raises(AssertionError):
            utils.overlap_with_alpha(image, np.zeros((5, 5, 4), np.uint8))

    def test_overlap_with_alpha_bad_channel_count(self) -> None:
        """Некорректное число каналов исходного изображения — ValueError."""
        image: np.ndarray = np.zeros((4, 4, 5), np.uint8)
        watermark: np.ndarray = np.zeros((4, 4, 4), np.uint8)
        with pytest.raises(ValueError, match='Некорректный размер'):
            utils.overlap_with_alpha(image, watermark)

    def test_draw_mask_simple_alpha_one(self) -> None:
        """Без изображения и цвета маска возвращается копией."""
        mask: np.ndarray = np.zeros((5, 5), np.uint8)
        mask[1:3, 1:3] = 255
        result = utils.draw_mask_on_image(mask)
        assert np.array_equal(result, mask)
        result[0, 0] = 1
        assert mask[0, 0] == 0

    def test_draw_mask_alpha_not_one(self) -> None:
        """При alpha != 1 маска масштабируется с сохранением dtype."""
        mask: np.ndarray = np.zeros((5, 5), np.uint8)
        mask[1:3, 1:3] = 255
        result = utils.draw_mask_on_image(mask, alpha=0.5)
        assert result.dtype == np.uint8
        assert result.shape == mask.shape
        assert result[1, 1] == 127
        assert mask[1, 1] == 255

    def test_draw_mask_on_black_canvas_with_color(self) -> None:
        """Цветная маска на чёрном полотне создаёт трёхканальное изображение."""
        mask: np.ndarray = np.zeros((5, 5), np.uint8)
        mask[1:3, 1:3] = 255
        result = utils.draw_mask_on_image(mask, color=(255, 0, 0))
        assert result.shape == (5, 5, 3)
        assert result.dtype == np.uint8
        assert result.max() > 0

    def test_draw_mask_scalar_color(self) -> None:
        """Скалярный цвет даёт монохромный результат."""
        mask: np.ndarray = np.zeros((5, 5), np.uint8)
        result = utils.draw_mask_on_image(mask, color=255)
        assert result.shape == (5, 5)
        assert result.dtype == np.uint8

    def test_draw_mask_over_image(self) -> None:
        """Маска накладывается на заданное изображение."""
        mask: np.ndarray = np.zeros((5, 5), np.uint8)
        mask[1:3, 1:3] = 255
        image: np.ndarray = np.zeros((5, 5, 3), np.uint8)
        assert utils.draw_mask_on_image(mask, image).shape == (5, 5, 3)
        gray: np.ndarray = np.zeros((5, 5), np.uint8)
        assert utils.draw_mask_on_image(mask, gray).shape == (5, 5)
        assert utils.draw_mask_on_image(mask, gray, color=(255, 0, 0)).shape == (
            5,
            5,
            3,
        )

    def test_draw_mask_bool_and_float(self) -> None:
        """Булева и вещественная маски переводятся в float."""
        bool_mask: np.ndarray = np.zeros((5, 5), bool)
        bool_mask[1:3, 1:3] = True
        image: np.ndarray = np.zeros((5, 5, 3), np.uint8)
        result = utils.draw_mask_on_image(bool_mask, image, color=(1, 2, 3), alpha=0.5)
        assert result.shape == (5, 5, 3)

        float_mask: np.ndarray = bool_mask.astype(float)
        float_image: np.ndarray = np.zeros((5, 5, 3), np.float32)
        result = utils.draw_mask_on_image(
            float_mask,
            float_image,
            color=(0.1, 0.2, 0.3),
        )
        assert result.shape == (5, 5, 3)

    def test_put_text_carefully_on_ndarray(self) -> None:
        """Текст наносится на изображение и не выходит за его границы."""
        image: np.ndarray = np.zeros((40, 80, 3), np.uint8)
        result = utils.put_text_carefully('hello', image, (20, 40))
        assert result.shape == image.shape
        assert result is not image

    def test_put_text_carefully_shrinks_large_text(self) -> None:
        """Слишком крупный текст масштабируется под размер изображения."""
        image: np.ndarray = np.zeros((10, 10, 3), np.uint8)
        result = utils.put_text_carefully('hello world', image, (5, 5))
        assert result.shape == (10, 10, 3)

    def test_put_text_carefully_with_size_tuple_raises(self) -> None:
        """БАГ: imsize берётся как img[:2], сравнение с массивом падает."""
        with pytest.raises(ValueError, match='truth value'):
            utils.put_text_carefully('x', (50, 50), (25, 25))

    def test_put_text_carefully_invalid_arg_raises_unbound(self) -> None:
        """БАГ: в сообщении об ошибке используется ещё не созданная img."""
        with pytest.raises(UnboundLocalError):
            utils.put_text_carefully('x', 5)

    def test_text2img_auto(self) -> None:
        """Автоматический размер изображения подстраивается под текст."""
        single = utils.text2img('abc')
        multi = utils.text2img('a\nbb')
        assert single.ndim == 2
        assert single.dtype == np.uint8
        assert multi.shape[0] > single.shape[0]

    def test_text2img_given_image_and_sizes(self) -> None:
        """Текст можно наносить на массив или создавать по размеру."""
        image: np.ndarray = np.zeros((20, 30), np.uint8)
        assert utils.text2img('a', image).shape == (20, 30)
        assert utils.text2img('a', (20, 30)).shape == (20, 30)
        assert utils.text2img('a', (20, 30, 3)).shape == (20, 30, 3)

    def test_text2img_empty_text_returns_none(self) -> None:
        """БАГ: пустой текст полностью обрезается autocrop в None."""
        assert utils.text2img('') is None

    def test_text2img_invalid_img_raises(self) -> None:
        """Некорректный параметр img — ValueError."""
        with pytest.raises(ValueError, match='параметра "img"'):
            utils.text2img('a', 5)

    @pytest.mark.parametrize('hue', [0.0, 0.2, 0.35, 0.5, 0.7, 0.9, 1.0])
    def test_color_float_hsv_to_uint8_rgb(self, hue: Any) -> None:
        """Все сектора HSV переводятся в целые RGB-кортежи."""
        result = utils.color_float_hsv_to_uint8_rgb(hue)
        assert len(result) == 3
        assert all(isinstance(channel, int) for channel in result)

    def test_color_float_hsv_grayscale_and_alpha(self) -> None:
        """Отсутствие насыщенности даёт серый, альфа добавляется в конец."""
        assert utils.color_float_hsv_to_uint8_rgb(0.5, s=0) == (255,) * 3
        result = utils.color_float_hsv_to_uint8_rgb(0.5, a=0.5)
        assert len(result) == 4
        assert result[-1] == 127

    def test_color_float_hsv_out_of_range_returns_none(self) -> None:
        """БАГ: при h > 1 сектор не находится и функция возвращает None."""
        assert utils.color_float_hsv_to_uint8_rgb(1.2) is None

    def test_get_n_colors(self) -> None:
        """Палитра содержит n различных цветов по тону."""
        colors = utils.get_n_colors(3)
        assert colors == [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
        assert utils.get_n_colors(0) == []

    def test_draw_contrast_text(self) -> None:
        """Контрастный текст многострочный и не меняет входной массив."""
        image: np.ndarray = np.zeros((50, 100, 3), np.uint8)
        result = utils.draw_contrast_text(image, 'a\nb')
        assert result.shape == image.shape
        assert result.max() == 255
        assert image.max() == 0

    def test_resize_with_pad(self) -> None:
        """Масштабирование с паддингом сохраняет итоговый размер."""
        image: np.ndarray = np.zeros((10, 20, 3), np.uint8)
        result = utils.resize_with_pad(image, (20, 20))
        assert result.shape == (20, 20, 3)
        assert np.all(result[0, 0] == (0, 0, 0))
        colored = utils.resize_with_pad(image, (20, 20), (1, 2, 3))
        assert np.all(colored[0, 0] == (1, 2, 3))

    @pytest.mark.parametrize(
        ('radius', 'thickness'),
        [(1, -1), (0, -1), (0, 1), (2, 1), (1, 1)],
    )
    def test_rounded_rectangle_variants(
        self,
        radius: Any,
        thickness: Any,
    ) -> None:
        """Скруглённый прямоугольник рисуется контуром и заливкой."""
        image: np.ndarray = np.zeros((20, 20), np.uint8)
        result = utils.rounded_rectangle(
            image,
            (2, 2),
            (15, 15),
            radius,
            255,
            thickness,
        )
        assert result.sum() > 0

    def test_rounded_rectangle_swaps_corners(self) -> None:
        """Перевёрнутые координаты углов корректно нормализуются."""
        image: np.ndarray = np.zeros((20, 20), np.uint8)
        result = utils.rounded_rectangle(image, (15, 15), (2, 2), 1, 255, -1)
        assert result.sum() > 0


class TestImg2Film:
    """Обрамление изображений кадром фотоплёнки."""

    @pytest.fixture
    def film(self) -> Any:
        """Небольшой кадр плёнки для тестов."""
        return utils.Img2Film(
            dpmm=1,
            inner_size=(24, 36),
            outer_size=(35, 37),
            num_holes=2,
        )

    def test_apply2img_rgb(self, film: Any) -> None:
        """Цветное изображение вписывается в кадр нужного размера."""
        result = film.apply2img(np.zeros((24, 36, 3), np.uint8))
        assert result.shape == (35, 37, 3)
        assert result.dtype == np.uint8
        assert result.max() > 0
        # Повторный вызов с тем же dtype использует готовый шаблон:
        assert film.apply2img(np.zeros((24, 36, 3), np.uint8)).shape == (35, 37, 3)

    def test_apply2img_grayscale(self, film: Any) -> None:
        """Полутоновое изображение даёт двумерный кадр."""
        result = film.apply2img(np.zeros((24, 36), np.uint8))
        assert result.shape == (35, 37)
        assert result.dtype == np.uint8

    def test_apply2img_float_reinitializes_film(self, film: Any) -> None:
        """Смена dtype пересоздаёт шаблон плёнки."""
        film.apply2img(np.zeros((24, 36, 3), np.uint8))
        result = film.apply2img(np.zeros((24, 36, 3), np.float32))
        assert result.dtype == np.float32
        assert result.shape == (35, 37, 3)

    def test_reset(self, film: Any) -> None:
        """Reset очищает созданный шаблон."""
        film.apply2img(np.zeros((24, 36, 3), np.uint8))
        film.reset()
        assert film.target_size is None
        assert film.dtype is None
        assert film.film is None

    def test_outer_not_larger_than_inner_raises(self) -> None:
        """Внешний размер должен быть больше внутреннего."""
        with pytest.raises(ValueError, match='помещаться'):
            utils.Img2Film(dpmm=1, inner_size=(35, 37), outer_size=(35, 37))

    def test_call_with_ndarray(self, film: Any) -> None:
        """__call__ для массива эквивалентен apply2img."""
        result = film(np.zeros((24, 36, 3), np.uint8))
        assert result.shape == (35, 37, 3)

    def test_call_with_filename_raises(self, film: Any, tmp_path: Path) -> None:
        """БАГ: используется несуществующий атрибут ndims вместо ndim."""
        path = _write_image(tmp_path / 'frame.png', 10)
        with pytest.raises(AttributeError, match='ndims'):
            film(path)


class TestFigureAndDataFrame:
    """Преобразование фигур и датафреймов в изображения."""

    def test_fig2nparray_raises_with_new_matplotlib(self) -> None:
        """БАГ: tostring_rgb удалён в matplotlib 3.11."""
        fig = plt.figure()
        fig.add_subplot(111).plot([0, 1], [0, 1])
        with pytest.raises(AttributeError, match='tostring_rgb'):
            utils.fig2nparray(fig)

    def test_fig2nparray_with_emulated_old_canvas(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """При наличии tostring_rgb функция возвращает RGB-массив."""
        fig = plt.figure()
        fig.add_subplot(111).plot([0, 1], [0, 1])
        width, height = fig.canvas.get_width_height()
        monkeypatch.setattr(
            fig.canvas,
            'tostring_rgb',
            lambda: bytes(width * height * 3),
            raising=False,
        )
        monkeypatch.setattr(utils.plt, 'show', lambda: None)
        result = utils.fig2nparray(fig)
        assert result.shape == (height, width, 3)
        assert result.dtype == np.uint8

    def test_fig2nparray_uses_current_figure(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Без аргумента берётся текущая фигура matplotlib."""
        fig = plt.figure()
        fig.add_subplot(111).plot([0, 1], [1, 0])
        width, height = fig.canvas.get_width_height()
        monkeypatch.setattr(
            fig.canvas,
            'tostring_rgb',
            lambda: bytes(width * height * 3),
            raising=False,
        )
        monkeypatch.setattr(utils.plt, 'show', lambda: None)
        assert utils.fig2nparray().shape == (height, width, 3)

    def test_df2img_to_file(self, tmp_path: Path) -> None:
        """Датафрейм сохраняется как изображение, файл создаётся."""
        df = pd.DataFrame({'a': [1, 2]}, index=['x', 'y'])
        path = tmp_path / 'table.png'
        image = utils.df2img(df, file=str(path))
        assert path.exists()
        assert image.ndim == 3
        assert image.shape[2] == 4

    def test_df2img_default_temp_file_and_titles(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Без file используется временный файл; заголовки варьируются."""
        monkeypatch.setattr(utils.tempfile, 'gettempdir', lambda: str(tmp_path))
        df = pd.DataFrame({'a': [1, 2]}, index=['x', 'y'])
        df.index.name = 'idx'
        assert utils.df2img(df).ndim == 3
        assert not (tmp_path / 'tmp.png').exists()
        assert utils.df2img(df, file=str(tmp_path / 'none.png'), title=None).ndim == 3
        assert utils.df2img(df, file=str(tmp_path / 'custom.png'), title='T').ndim == 3

    def test_df2img_show(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """show=True вызывает plt.show, а не только закрывает фигуру."""
        shown = []
        monkeypatch.setattr(utils.plt, 'show', lambda: shown.append(True))
        df = pd.DataFrame({'a': [1]}, index=['x'])
        utils.df2img(df, file=str(tmp_path / 'show.png'), show=True)
        assert shown == [True]


# ============================================================================
# Работа с видео
# ============================================================================


class TestVideo:
    """Сборка видео, информация о видео и буферизация чтения кадров."""

    def test_img_dir2video_empty_dir_returns_none(self, tmp_path: Path) -> None:
        """Пустая папка не даёт видео."""
        assert utils.img_dir2video(str(tmp_path)) is None

    def test_img_dir2video_intra_frame_only(self, tmp_path: Path) -> None:
        """Сборка видео без перекодирования и с паддингом разных размеров."""
        _write_image(tmp_path / '0.png', 0, (24, 32))
        _write_image(tmp_path / '1.png', 100, (12, 16))
        video = tmp_path / 'preview.avi'
        result = utils.img_dir2video(
            str(tmp_path),
            str(video),
            imsize=(24, 32),
            intra_frame_compression_only=True,
        )
        assert result == os.path.abspath(str(video))
        assert video.exists()
        info = utils.get_video_info(str(video))
        assert info['width'] == 32
        assert info['height'] == 24
        assert info['length'] == 2

    def test_img_dir2video_skips_broken_frame_and_removes_source(
        self,
        tmp_path: Path,
    ) -> None:
        """Битый кадр пропускается, а записанные исходники удаляются."""
        good = _write_image(tmp_path / '0.png', 0, (16, 16))
        bad = tmp_path / '1.png'
        bad.write_text('not an image')
        video = tmp_path / 'out.avi'
        utils.img_dir2video(
            str(tmp_path),
            str(video),
            imsize=(16, 16),
            intra_frame_compression_only=True,
            rm_after_add=True,
        )
        assert video.exists()
        assert not os.path.exists(good)
        # Битый кадр не был записан, поэтому rm_after_add его не трогает:
        assert bad.exists()

    def test_img_dir2video_ffmpeg_branch(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Без intra-frame выполняется ffmpeg, временный файл удаляется."""
        _write_image(tmp_path / '0.png', 0)
        video = tmp_path / 'final.avi'
        tmp_file = tmp_path / 'tmp.avi'
        commands: list[str] = []
        monkeypatch.setattr(utils.os, 'system', commands.append)
        result = utils.img_dir2video(str(tmp_path), str(video), tmp_file=str(tmp_file))
        assert result == os.path.abspath(str(video))
        assert len(commands) == 1
        assert 'ffmpeg' in commands[0]
        assert str(tmp_file) in commands[0]
        assert not tmp_file.exists()

    def test_get_video_info_roundtrip(self, tmp_path: Path) -> None:
        """Основные параметры реального видео извлекаются."""
        video = _write_video(tmp_path / 'v.avi', num_frames=2)
        info = utils.get_video_info(video)
        assert info == {'width': 8, 'height': 6, 'length': 2, 'fps': 5.0}

    def test_get_video_info_errors(self, tmp_path: Path) -> None:
        """Неподдерживаемое расширение и отсутствующий файл — ValueError."""
        with pytest.raises(ValueError, match='Непоодерживаемый'):
            utils.get_video_info('file.txt')
        with pytest.raises(ValueError, match='Не удалось открыть'):
            utils.get_video_info(str(tmp_path / 'missing.mp4'))


class TestImReadBuffer:
    """Буферизация чтения кадров из изображений и видео."""

    @pytest.fixture
    def images(self, tmp_path: Path) -> Any:
        """Набор изображений с разной яркостью."""
        paths = [_write_image(tmp_path / f'{ind}.png', ind * 50) for ind in range(3)]
        return tmp_path, paths

    def test_bgr2rgb(self) -> None:
        """BGR переводится в RGB только для трёхканальных изображений."""
        gray: np.ndarray = np.zeros((2, 2), np.uint8)
        assert utils.ImReadBuffer.bgr2rgb(gray) is gray
        bgr: np.ndarray = np.array([[[1, 2, 3]]], np.uint8)
        rgb = utils.ImReadBuffer.bgr2rgb(bgr)
        assert rgb[0, 0].tolist() == [3, 2, 1]

    def test_read_image_from_file_and_dir(self, images: Any) -> None:
        """Чтение изображения по пути, из папки и из списка."""
        folder, paths = images
        buffer = utils.ImReadBuffer()
        frame = buffer(paths[0])
        assert frame.shape == (24, 32, 3)
        assert frame[0, 0, 0] == 0
        # Повторное чтение того же файла использует кеш:
        assert buffer(paths[0])[0, 0, 0] == 0
        assert buffer(str(folder), 2)[0, 0, 0] == 100
        assert buffer(paths, 1)[0, 0, 0] == 50

    def test_save_image_copy_and_recompress(
        self,
        images: Any,
        tmp_path: Path,
    ) -> None:
        """Сохранение с тем же расширением копирует, с другим — пересжимает."""
        _, paths = images
        buffer = utils.ImReadBuffer()
        same = tmp_path / 'copy.png'
        buffer(paths[0], save2file=str(same))
        assert same.read_bytes() == Path(paths[0]).read_bytes()
        other = tmp_path / 'saved.jpg'
        buffer(paths[1], save2file=str(other))
        assert other.exists()

    def test_read_video_frames_forward_and_backward(self, tmp_path: Path) -> None:
        """Чтение кадров вперёд и назад переоткрывает видео при необходимости."""
        video = _write_video(tmp_path / 'v.avi', num_frames=3)
        buffer = utils.ImReadBuffer()
        assert buffer(video, 0)[0, 0, 0] == 0
        assert buffer(video, 2)[0, 0, 0] == 160
        assert buffer(video, 1)[0, 0, 0] == 80
        saved = tmp_path / 'frame.png'
        buffer(video, 2, save2file=str(saved))
        assert saved.exists()
        buffer.close()
        assert buffer.vcap is None
        assert buffer.file is None

    def test_context_manager(self, tmp_path: Path) -> None:
        """Контекстный менеджер закрывает видео при выходе."""
        video = _write_video(tmp_path / 'v.avi', num_frames=2)
        with utils.ImReadBuffer() as buffer:
            buffer(video, 0)
        assert buffer.file is None
        assert buffer.vcap is None

    def test_close_after_image_keeps_state(self, images: Any) -> None:
        """БАГ: close() после изображения не сбрасывает состояние.

        Сброс выполняется только при открытом видео (if self.vcap).
        """
        folder, _ = images
        buffer = utils.ImReadBuffer()
        buffer(str(folder), 0)
        buffer.close()
        assert buffer.file is not None

    def test_unknown_extension_raises(self, tmp_path: Path) -> None:
        """Файл не изображение и не видео — TypeError."""
        path = tmp_path / 'x.txt'
        path.write_text('x')
        with pytest.raises(TypeError, match='не является'):
            utils.ImReadBuffer()(str(path))

    def test_broken_video_raises(self, tmp_path: Path) -> None:
        """Битый видеофайл не открывается — ValueError."""
        path = tmp_path / 'broken.mp4'
        path.write_bytes(b'not a video')
        with pytest.raises(ValueError, match='Невозможно открыть'):
            utils.ImReadBuffer()(str(path), 0)

    def test_none_frame_returns_none(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Если видеопоток не отдал кадр, возвращается None."""

        class FakeCapture:
            def isOpened(self) -> Any:
                return True

            def read(self) -> Any:
                return False, None

            def release(self) -> None:
                pass

        monkeypatch.setattr(utils.cv2, 'VideoCapture', lambda _: FakeCapture())
        assert utils.ImReadBuffer()(str(tmp_path / 'fake.mp4')) is None


# ============================================================================
# Работа с файловой системой
# ============================================================================


class TestFilesystem:
    """Создание, удаление и поиск файлов и папок."""

    def test_mkdirs(self, tmp_path: Path) -> None:
        """Пустой путь не создаётся, новые папки создаются один раз."""
        assert utils.mkdirs('') is False
        path = tmp_path / 'a' / 'b'
        assert utils.mkdirs(str(path)) is True
        assert utils.mkdirs(str(path)) is False
        assert path.is_dir()

    def test_mkdirs_existing_file_raises(self, tmp_path: Path) -> None:
        """Существующий файл на месте папки приводит к FileExistsError."""
        path = tmp_path / 'file'
        path.write_text('x')
        with pytest.raises(FileExistsError):
            utils.mkdirs(str(path))

    def test_mkdirs_permission_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """PermissionError переоформляется в понятное сообщение."""
        monkeypatch.setattr(
            utils.os,
            'makedirs',
            lambda *a, **k: (_ for _ in ()).throw(PermissionError()),
        )
        with pytest.raises(PermissionError, match='Недостаточно прав создать'):
            utils.mkdirs(str(tmp_path / 'new'))

    def test_rmpath(self, tmp_path: Path) -> None:
        """Удаление файла, папки, списка путей и несуществующего пути."""
        assert utils.rmpath(str(tmp_path / 'missing')) is False
        file = tmp_path / 'f.txt'
        file.write_text('x')
        assert utils.rmpath(str(file)) is True
        assert not file.exists()
        folder = tmp_path / 'dir' / 'sub'
        folder.mkdir(parents=True)
        assert utils.rmpath(str(tmp_path / 'dir')) is True
        file1 = tmp_path / 'a.txt'
        file2 = tmp_path / 'b.txt'
        file1.write_text('a')
        file2.write_text('b')
        assert utils.rmpath([str(file1), str(file2)]) == [True, True]

    def test_rmpath_with_desc(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Описание выводится через AnnotateIt."""
        file = tmp_path / 'f.txt'
        file.write_text('x')
        utils.rmpath(str(file), desc='удаление')
        assert 'удаление' in capsys.readouterr().out

    def test_rmpath_permission_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """PermissionError при удалении переоформляется."""
        folder = tmp_path / 'dir'
        folder.mkdir()
        monkeypatch.setattr(
            utils,
            'rmtree',
            lambda *a, **k: (_ for _ in ()).throw(PermissionError()),
        )
        with pytest.raises(PermissionError, match='Недостаточно прав удалить'):
            utils.rmpath(str(folder))

    def test_rmpath_not_file_not_dir(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Путь, который не файл и не папка, — ValueError."""
        file = tmp_path / 'f.txt'
        file.write_text('x')
        monkeypatch.setattr(utils.os.path, 'isdir', lambda _: False)
        monkeypatch.setattr(utils.os.path, 'isfile', lambda _: False)
        with pytest.raises(ValueError, match='Не файл и не папка'):
            utils.rmpath(str(file))

    def test_emptydir(self, tmp_path: Path) -> None:
        """Emptydir создаёт папку и очищает существующую."""
        path = tmp_path / 'empty'
        utils.emptydir(str(path))
        assert path.is_dir()
        assert list(path.iterdir()) == []
        (path / 'file').write_text('x')
        utils.emptydir(str(path))
        assert list(path.iterdir()) == []

    def test_get_empty_dir(self, tmp_path: Path) -> None:
        """Пустой путь возвращается, непустой очищается или даёт ошибку."""
        auto = utils.get_empty_dir()
        assert os.path.isdir(auto)
        new = utils.get_empty_dir(str(tmp_path / 'new'))
        assert os.path.isdir(new)
        already_empty = tmp_path / 'already_empty'
        already_empty.mkdir()
        assert utils.get_empty_dir(str(already_empty)) == str(already_empty)
        full = tmp_path / 'full'
        full.mkdir()
        (full / 'x').write_text('x')
        with pytest.raises(ValueError, match='не пуста'):
            utils.get_empty_dir(str(full))
        assert utils.get_empty_dir(str(full), clear=True) == str(full)
        assert list(full.iterdir()) == []

    def test_first_existed_path(self, tmp_path: Path) -> None:
        """Возвращается первый существующий путь или None."""
        existing = tmp_path / 'exists'
        existing.mkdir()
        assert utils.first_existed_path([str(tmp_path / 'no'), str(existing)]) == str(
            existing,
        )
        assert utils.first_existed_path([str(tmp_path / 'no')]) is None

    def test_unzip_file_and_dir(self, tmp_path: Path) -> None:
        """Распаковка одного архива и папки с архивами (последовательно)."""
        zips = tmp_path / 'zips'
        zips.mkdir()
        for name in ('a', 'b'):
            with zipfile.ZipFile(zips / f'{name}.zip', 'w') as archive:
                archive.writestr(f'{name}.txt', name)
        (zips / 'ignore.txt').write_text('x')
        out = tmp_path / 'out'
        result = utils.unzip_dir(
            str(zips),
            str(out),
            use_multiprocessing=False,
            desc=None,
        )
        assert sorted(result) == sorted([str(out / 'a'), str(out / 'b')])
        assert (out / 'a' / 'a.txt').read_text() == 'a'
        single = utils.unzip_file(str(zips / 'a.zip'), str(tmp_path / 'single'))
        assert single == str(tmp_path / 'single')
        assert (tmp_path / 'single' / 'a.txt').exists()

    def test_unzip_dir_parallel_and_empty(self, tmp_path: Path) -> None:
        """Многопроцессорный режим и пустая папка дают список путей."""
        zips = tmp_path / 'zips'
        zips.mkdir()
        with zipfile.ZipFile(zips / 'a.zip', 'w') as archive:
            archive.writestr('a.txt', 'a')
        result = utils.unzip_dir(
            str(zips),
            str(tmp_path / 'out'),
            use_multiprocessing=True,
            desc=None,
        )
        assert len(result) == 1
        assert (tmp_path / 'out' / 'a' / 'a.txt').exists()
        empty = tmp_path / 'empty'
        empty.mkdir()
        assert (
            utils.unzip_dir(
                str(empty),
                str(tmp_path / 'none'),
                use_multiprocessing=False,
                desc=None,
            )
            == []
        )


class TestZipper:
    """Сжатие и распаковка ZIP-архивов."""

    def test_flag(self) -> None:
        """Flag возвращает значение или значение по умолчанию."""
        assert utils.Zipper.flag(True, False) is True
        assert utils.Zipper.flag(False, True) is False
        assert utils.Zipper.flag(None, True) is True

    def test_init_requires_source_or_target(self) -> None:
        """Нужно задать хотя бы один из путей."""
        with pytest.raises(ValueError, match='хотя бы один'):
            utils.Zipper()

    def test_init_resolves_flags(self, tmp_path: Path) -> None:
        """Флаги по умолчанию наследуются от общих remove_source/rewrite."""
        file = tmp_path / 'f.txt'
        file.write_text('x')
        zipper = utils.Zipper(
            unzipped=str(file),
            zipped=str(tmp_path / 'f.zip'),
            remove_source=True,
            rewrite_target=True,
            desc='оп',
        )
        assert zipper.remove_unzipped is True
        assert zipper.rewrtie_unzipped is True
        assert zipper.remove_zipped is True
        assert zipper.rewrtie_zipped is True
        # БАГ: пустая строка compress_desc/extract_desc не заменяется на desc,
        # потому что flag проверяет только None.
        assert zipper.compress_desc == ''
        assert zipper.extract_desc == ''
        with_desc = utils.Zipper(
            unzipped=str(file),
            compress_desc=None,
            extract_desc=None,
            desc='оп',
        )
        assert with_desc.compress_desc == 'оп'
        assert with_desc.extract_desc == 'оп'
        explicit = utils.Zipper(
            unzipped=str(file),
            remove_unzipped=False,
            rewrtie_unzipped=False,
        )
        assert explicit.remove_unzipped is False
        assert explicit.rewrtie_unzipped is False

    def test_source_to_list(self, tmp_path: Path) -> None:
        """Строка, маска и итератор преобразуются в список путей."""
        file = tmp_path / 'a.txt'
        file.write_text('a')
        assert utils.Zipper._source_to_list(str(file)) == [str(file)]
        assert utils.Zipper._source_to_list(str(tmp_path / '*.txt')) == [str(file)]
        assert utils.Zipper._source_to_list([str(file)]) == [str(file)]
        with pytest.raises(ValueError, match='Список файлов пуст'):
            utils.Zipper._source_to_list([])
        with pytest.raises(FileNotFoundError, match='Маска'):
            utils.Zipper._source_to_list(str(tmp_path / '*.none'))

    def test_get_base_and_default_paths(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Базовый путь и путь архива по умолчанию вычисляются корректно."""
        file = tmp_path / 'a.txt'
        file.write_text('a')
        folder = tmp_path / 'dir'
        folder.mkdir()
        assert utils.Zipper._get_base_path([str(file)]) == str(tmp_path)
        assert utils.Zipper._get_base_path([str(folder)]) == str(folder)
        assert utils.Zipper._get_default_archive_path([str(file)]) == str(file) + '.zip'
        assert (
            utils.Zipper._get_default_archive_path([str(file), str(folder)])
            == str(tmp_path) + '.zip'
        )

        # Имитируем пути на разных дисках:
        monkeypatch.setattr(
            utils.os.path,
            'commonpath',
            lambda _: (_ for _ in ()).throw(ValueError()),
        )
        assert utils.Zipper._get_base_path([str(file)]) == str(tmp_path)

    def test_compress_single_file_and_wildcard(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Сжатие файла, маски и списка файлов."""
        file = tmp_path / 'a.txt'
        file.write_text('a')
        result = utils.Zipper.compress(str(file))
        assert result == str(file) + '.zip'
        assert os.path.exists(result)

        second = tmp_path / 'b.txt'
        second.write_text('b')
        result = utils.Zipper.compress(str(tmp_path / '*.txt'))
        assert result == str(tmp_path) + '.zip'
        with zipfile.ZipFile(result) as archive:
            assert sorted(archive.namelist()) == ['a.txt', 'b.txt']

        result2 = utils.Zipper.compress(
            [str(file), str(second)],
            str(tmp_path / 'list.zip'),
        )
        assert result2 == str(tmp_path / 'list.zip')

    def test_compress_directory_and_list_with_directory(self, tmp_path: Path) -> None:
        """Одиночная папка сохраняется целиком, папка в списке — относительно."""
        folder = tmp_path / 'dir'
        (folder / 'sub').mkdir(parents=True)
        (folder / 'sub' / 'a.txt').write_text('a')
        result = utils.Zipper.compress(str(folder))
        assert result == str(folder) + '.zip'
        with zipfile.ZipFile(result) as archive:
            assert archive.namelist() == ['dir/sub/a.txt']

        file = tmp_path / 'b.txt'
        file.write_text('b')
        result2 = utils.Zipper.compress(
            [str(file), str(folder)],
            str(tmp_path / 'mixed.zip'),
        )
        with zipfile.ZipFile(result2) as archive:
            names = sorted(archive.namelist())
        assert names == ['b.txt', 'dir/sub/a.txt']

    def test_compress_errors_and_remove_source(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Ошибки сжатия возвращают False, remove_source удаляет исходники."""
        missing = tmp_path / 'missing.txt'
        assert utils.Zipper.compress(str(missing)) is False
        assert 'не найден' in capsys.readouterr().out

        file = tmp_path / 'a.txt'
        file.write_text('a')
        target = tmp_path / 'a.zip'
        assert utils.Zipper.compress([str(file)], str(target)) == str(target)
        # Повторная запись без rewrite_target запрещена:
        assert utils.Zipper.compress([str(file)], str(target)) is False
        assert 'уже существует' in capsys.readouterr().out
        # Перезапись разрешена:
        assert utils.Zipper.compress(
            [str(file)],
            str(target),
            rewrite_target=True,
        ) == str(target)

        folder = tmp_path / 'dir'
        folder.mkdir()
        (folder / 'x.txt').write_text('x')
        assert utils.Zipper.compress(
            str(folder),
            str(tmp_path / 'dir.zip'),
            remove_source=True,
        ) == str(tmp_path / 'dir.zip')
        assert not folder.exists()

        file1 = tmp_path / 'one.txt'
        file2 = tmp_path / 'two.txt'
        file1.write_text('1')
        file2.write_text('2')
        files_zip = tmp_path / 'files.zip'
        assert utils.Zipper.compress(
            [str(file1), str(file2)],
            str(files_zip),
            remove_source=True,
        ) == str(files_zip)
        assert not file1.exists()
        assert not file2.exists()

    def test_extract_single_file_and_multi(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Один файл в корне архива возвращается путём, несколько — папкой."""
        file = tmp_path / 'a.txt'
        file.write_text('a')
        one = tmp_path / 'one.zip'
        with zipfile.ZipFile(one, 'w') as archive:
            archive.write(file, 'a.txt')
        target = tmp_path / 'one'
        result = utils.Zipper.extract(str(one), str(target))
        assert result == str(target / 'a.txt')
        assert (target / 'a.txt').read_text() == 'a'

        multi = tmp_path / 'multi.zip'
        with zipfile.ZipFile(multi, 'w') as archive:
            archive.writestr('dir/a.txt', 'a')
            archive.writestr('dir/b.txt', 'b')
        target2 = tmp_path / 'multi'
        result = utils.Zipper.extract(str(multi), str(target2))
        assert result == str(target2)
        assert (target2 / 'dir' / 'a.txt').exists()

        nested = tmp_path / 'nested.zip'
        with zipfile.ZipFile(nested, 'w') as archive:
            archive.writestr('sub/only.txt', 'x')
        target3 = tmp_path / 'nested'
        assert utils.Zipper.extract(str(nested), str(target3)) == str(target3)
        assert (target3 / 'sub' / 'only.txt').exists()

        missing = tmp_path / 'missing.zip'
        assert utils.Zipper.extract(str(missing), str(tmp_path / 'x')) is False
        assert 'не найден' in capsys.readouterr().out

    def test_extract_default_and_wildcard_target(self, tmp_path: Path) -> None:
        """Цель по умолчанию — папка архива; маска в target обрезается."""
        file = tmp_path / 'only.txt'
        file.write_text('only')
        archive = tmp_path / 'default.zip'
        with zipfile.ZipFile(archive, 'w') as zf:
            zf.write(file, 'only.txt')
        file.unlink()
        assert utils.Zipper.extract(str(archive)) == str(tmp_path / 'only.txt')
        assert (tmp_path / 'only.txt').read_text() == 'only'

        archive2 = tmp_path / 'other.zip'
        with zipfile.ZipFile(archive2, 'w') as zf:
            zf.write(tmp_path / 'only.txt', 'other.txt')
        target = str(tmp_path / 'wild' / '*')
        assert utils.Zipper.extract(str(archive2), target) == str(
            tmp_path / 'wild' / 'other.txt',
        )
        assert (tmp_path / 'wild' / 'other.txt').exists()

    def test_instance_compress_and_extract(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Методы экземпляра сжимают и распаковывают с учётом флагов."""
        file = tmp_path / 'a.txt'
        file.write_text('a')
        zipper = utils.Zipper(
            unzipped=str(file),
            zipped=str(tmp_path / 'a.zip'),
            compress_desc='сжатие',
        )
        assert zipper.compress() == str(tmp_path / 'a.zip')
        assert 'сжатие' in capsys.readouterr().out
        assert file.exists()

        extractor = utils.Zipper(
            zipped=str(tmp_path / 'a.zip'),
            unzipped=str(tmp_path / 'out'),
            extract_desc='распаковка',
        )
        assert extractor.extract() == str(tmp_path / 'out' / 'a.txt')
        assert 'распаковка' in capsys.readouterr().out
        assert (tmp_path / 'out' / 'a.txt').read_text() == 'a'

        # remove_zipped удаляет исходный архив:
        remover = utils.Zipper(
            zipped=str(tmp_path / 'a.zip'),
            unzipped=str(tmp_path / 'out2'),
            remove_zipped=True,
        )
        assert remover.extract() == str(tmp_path / 'out2' / 'a.txt')
        assert not (tmp_path / 'a.zip').exists()

    def test_extract_target_is_file_returns_false(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Если цель существует файлом, распаковка возвращает False."""
        file = tmp_path / 'a.txt'
        file.write_text('a')
        archive = tmp_path / 'a.zip'
        with zipfile.ZipFile(archive, 'w') as zf:
            zf.write(file, 'a.txt')
        target = tmp_path / 'target'
        target.write_text('x')
        assert utils.Zipper.extract(str(archive), str(target)) is False
        assert 'Ошибка распаковки' in capsys.readouterr().out


# ============================================================================
# YAML / JSON / ManyToOne
# ============================================================================


class TestYamlJson:
    """Запись и чтение YAML/JSON/JSONL/JSONC."""

    def test_yaml_roundtrip_unicode(self, tmp_path: Path) -> None:
        """YAML сохраняет кириллицу и читается обратно."""
        path = tmp_path / 'cfg.yaml'
        data = {'ключ': 'значение', 'число': 3}
        assert utils.obj2yaml(data, str(path)) == str(path)
        assert utils.yaml2obj(str(path)) == data
        assert 'ключ' in path.read_text(encoding='utf-8')

    def test_obj2json_numpy_types(self, tmp_path: Path) -> None:
        """NpEncoder поддерживает numpy-целые, вещественные, bool и массивы."""
        path = tmp_path / 'cfg.json'
        data = {
            'i': np.int64(1),
            'f': np.float32(2),
            'b': np.bool_(True),
            'a': np.array([1, 2]),
        }
        assert utils.obj2json(data, str(path)) == str(path)
        assert utils.json2obj(str(path)) == {'i': 1, 'f': 2.0, 'b': True, 'a': [1, 2]}

    def test_obj2json_compact_and_jsonc(self, tmp_path: Path) -> None:
        """Компактная запись и чтение jsonc с комментариями."""
        path = tmp_path / 'cfg.jsonc'
        utils.obj2json({'a': 1}, str(path), compact=True)
        assert utils.json2obj(str(path)) == {'a': 1}
        path.write_text('{\n/* комментарий */\n"a": 2\n}', encoding='utf-8')
        assert utils.json2obj(str(path)) == {'a': 2}

    def test_jsonl_roundtrip(self, tmp_path: Path) -> None:
        """JSONL пишется по одному объекту на строку и читается списком."""
        path = tmp_path / 'rows.jsonl'
        data = [{'a': np.int64(1)}, {'b': 2}]
        assert utils.obj2json(data, str(path)) == str(path)
        assert len(path.read_text().splitlines()) == 2
        assert utils.json2obj(str(path)) == [{'a': 1}, {'b': 2}]

        tuple_path = tmp_path / 'tuple.jsonl'
        utils.obj2json(({'a': 1}, {'b': 2}), str(tuple_path), compact=True)
        assert utils.json2obj(str(tuple_path)) == [{'a': 1}, {'b': 2}]

    def test_obj2json_bad_extension(self, tmp_path: Path) -> None:
        """Неподдерживаемое расширение — AssertionError."""
        with pytest.raises(AssertionError):
            utils.obj2json({}, str(tmp_path / 'cfg.txt'))

    def test_obj2json_unsupported_object(self, tmp_path: Path) -> None:
        """Неподдерживаемый JSON-объект даёт TypeError из NpEncoder."""
        with pytest.raises(TypeError):
            utils.obj2json({'x': object()}, str(tmp_path / 'x.json'))

    def test_json2obj_bad_extension(self, tmp_path: Path) -> None:
        """Неподдерживаемое расширение при чтении — ValueError."""
        path = tmp_path / 'cfg.txt'
        path.write_text('{}')
        with pytest.raises(ValueError, match='Неподдерживаемый'):
            utils.json2obj(str(path))


class TestManyToOne:
    """Словарь-классификатор many-to-one."""

    def test_many2one_init_and_one2many(self) -> None:
        """Прямой словарь и обратный индекс строятся корректно."""
        mapper = utils.ManyToOne({'a': 'X', 'b': 'X', 'c': 'Y'})
        assert dict(mapper) == {'a': 'X', 'b': 'X', 'c': 'Y'}
        assert mapper.one2many == {'X': ['a', 'b'], 'Y': ['c']}
        assert mapper.asdict() == dict(mapper)
        # Повторное обращение использует кеш:
        assert mapper.one2many is mapper.one2many

    def test_auto_and_explicit_one2many(self) -> None:
        """Автоопределение и явный one2many дают одинаковое отображение."""
        auto = utils.ManyToOne({'X': ['a', 'b'], 'Y': ['c']})
        explicit = utils.ManyToOne({'X': ['a', 'b'], 'Y': ['c']}, type='one2many')
        assert dict(auto) == dict(explicit) == {'a': 'X', 'b': 'X', 'c': 'Y'}

    def test_duplicate_key_raises(self) -> None:
        """Один ключ в двух группах — KeyError."""
        with pytest.raises(KeyError, match='одновременно'):
            utils.ManyToOne({'X': ['a'], 'Y': ['a']}, type='one2many')

    def test_bad_type_raises(self) -> None:
        """Неподдерживаемый type — ValueError."""
        with pytest.raises(ValueError, match='Оижаемые типы'):
            utils.ManyToOne({}, type='bad')

    def test_load_from_files(self, tmp_path: Path) -> None:
        """Загрузка из JSON/YAML и Path, проверка неподдерживаемых данных."""
        json_path = tmp_path / 'm.json'
        utils.obj2json({'a': 'X', 'b': 'Y'}, str(json_path))
        assert dict(utils.ManyToOne(str(json_path))) == {'a': 'X', 'b': 'Y'}
        assert dict(utils.ManyToOne(json_path)) == {'a': 'X', 'b': 'Y'}

        yaml_path = tmp_path / 'm.yaml'
        utils.obj2yaml({'X': ['a', 'b']}, str(yaml_path))
        assert dict(utils.ManyToOne(str(yaml_path))) == {'a': 'X', 'b': 'X'}

        with pytest.raises(ValueError, match='Неподдерживаемый тип файла'):
            utils.ManyToOne(str(tmp_path / 'm.unknown'))

        list_path = tmp_path / 'list.json'
        utils.obj2json([1, 2], str(list_path))
        with pytest.raises(ValueError, match='Неподдерживаемый тип данных'):
            utils.ManyToOne(str(list_path))

    def test_save(self, tmp_path: Path) -> None:
        """Сохранение в one2many и many2one, ошибки типа и расширения."""
        mapper = utils.ManyToOne({'a': 'X', 'b': 'X', 'c': 'Y'})
        yaml_path = tmp_path / 'o.yaml'
        assert mapper.save(str(yaml_path)) == yaml_path
        assert utils.yaml2obj(str(yaml_path)) == {'X': ['a', 'b'], 'Y': ['c']}
        json_path = tmp_path / 'm.json'
        assert mapper.save(str(json_path), type='many2one') == json_path
        assert utils.json2obj(str(json_path)) == dict(mapper)
        with pytest.raises(ValueError, match='Оижаемые типы'):
            mapper.save(str(tmp_path / 'x.yaml'), type='auto')
        with pytest.raises(ValueError, match='Неподдерживаемый тип файла'):
            mapper.save(str(tmp_path / 'x.txt'))

    def test_to_mermaid(self, tmp_path: Path) -> None:
        """Mermaid-диаграмма возвращается строкой и пишется в файл."""
        mapper = utils.ManyToOne({'a': 'X', 'b': 'Y'})
        diagram = mapper.to_mermaid()
        assert diagram.startswith('graph LR')
        assert '"a" --> "X"' in diagram
        path = tmp_path / 'm.mmd'
        assert mapper.to_mermaid(str(path)) == diagram
        assert path.read_text(encoding='utf-8') == diagram

    def test_to_mermaid_escapes(self) -> None:
        """Кавычки и переводы строк экранируются."""
        diagram = utils.ManyToOne({'a"b': 'c\nd'}).to_mermaid()
        assert '"a\'b" --> "c d"' in diagram

    def test_empty(self) -> None:
        """Пустой словарь даёт пустые отображения."""
        mapper = utils.ManyToOne({})
        assert dict(mapper) == {}
        assert mapper.one2many == {}


# ============================================================================
# Анализ импортов и графы зависимостей
# ============================================================================


class TestImportVisitor:
    """Разбор импортов, построение и визуализация графа зависимостей."""

    @pytest.fixture
    def project(self, tmp_path: Path) -> Any:
        """Мини-проект с ациклическими зависимостями."""
        (tmp_path / 'a.py').write_text(
            'import b\nimport c\nimport os\ndef f():\n    import b\n    import os\n',
        )
        (tmp_path / 'b.py').write_text('import c\n')
        (tmp_path / 'c.py').write_text('x = 1\n')
        (tmp_path / 'bad.py').write_text('def (\n')
        (tmp_path / 'plain').write_text('import a\n')
        return tmp_path

    def test_analyze_string(self) -> None:
        """Импорты верхнего уровня и вложенные в функции различаются."""
        visitor = utils.ImportVisitor()
        source = (
            'import os, sys\n'
            'from a.b import c\n'
            'def f():\n'
            '    import numpy\n'
            '    from x import y\n'
            'from .rel import z\n'
            'from . import q\n'
        )
        unconditional, conditional = visitor.analyze_string(source)
        assert unconditional == {'os', 'sys', 'a'}
        assert conditional == {'numpy', 'x'}
        assert visitor.get_combined_imports() == {'os', 'sys', 'a', 'numpy', 'x'}
        assert visitor.get_stats()['total_combined'] == 5

    def test_analyze_string_syntax_error(self) -> None:
        """Синтаксическая ошибка переоформляется в SyntaxError."""
        with pytest.raises(SyntaxError, match='Синтаксическая ошибка'):
            utils.ImportVisitor().analyze_string('def (')

    def test_analyze_file(self, project: Any) -> None:
        """Анализ файла и ошибки отсутствия/нечитаемости."""
        visitor = utils.ImportVisitor()
        unconditional, conditional = visitor.analyze_file(str(project / 'a.py'))
        assert unconditional == {'b', 'c', 'os'}
        assert conditional == {'b', 'os'}
        with pytest.raises(FileNotFoundError, match='Файл не найден'):
            visitor.analyze_file(str(project / 'missing.py'))

        broken = project / 'broken.py'
        broken.write_bytes(b'\xff\xfe\x00')
        # БАГ: UnicodeDecodeError создаётся с одним аргументом.
        with pytest.raises(TypeError):
            visitor.analyze_file(str(broken))

    def test_build_dependency_graph(self, project: Any) -> None:
        """Граф содержит только модули проекта, битые файлы пропускаются."""
        files = [
            str(project / name) for name in ('a.py', 'b.py', 'c.py', 'bad.py', 'plain')
        ]
        graph = utils.ImportVisitor().build_dependency_graph(files)
        assert set(graph) == {'a', 'b', 'c', 'bad', 'plain'}
        assert graph['a']['unconditional'] == {'b', 'c'}
        assert graph['a']['conditional'] == {'b'}
        assert graph['b']['unconditional'] == {'c'}
        assert graph['bad']['unconditional'] == set()
        assert graph['plain']['unconditional'] == {'a'}

    def test_filter_longest_paths(self) -> None:
        """Прямое ребро удаляется, если есть более длинный путь."""
        graph = {
            'a': {'unconditional': {'b', 'c'}, 'conditional': set()},
            'b': {'unconditional': {'c'}, 'conditional': set()},
            'c': {'unconditional': set(), 'conditional': set()},
        }
        filtered = utils.ImportVisitor().filter_longest_paths(graph)
        assert filtered['a']['unconditional'] == {'b'}
        assert filtered['b']['unconditional'] == {'c'}

        assert utils.ImportVisitor._filter_edges_by_longest_paths([('x', 'y')]) == {
            ('x', 'y'),
        }

        diamond = [('a', 'b'), ('a', 'c'), ('b', 'd'), ('c', 'd'), ('d', 'e')]
        assert utils.ImportVisitor._filter_edges_by_longest_paths(diamond) == set(
            diamond,
        )
        # БАГ: петля ('x', 'x') заставляет BFS бесконечно увеличивать путь,
        # поэтому такие рёбра нельзя передавать в функцию.

        conditional = {
            'a': {'unconditional': set(), 'conditional': {'b', 'c'}},
            'b': {'unconditional': set(), 'conditional': {'c'}},
            'c': {'unconditional': set(), 'conditional': set()},
        }
        filtered = utils.ImportVisitor().filter_longest_paths(conditional)
        assert filtered['a']['conditional'] == {'b'}

    def test_dependency_levels_and_order(self) -> None:
        """Уровни зависимостей и порядок узлов, включая цикл."""
        graph = {
            'a': {'unconditional': {'b'}, 'conditional': set()},
            'b': {'unconditional': {'c'}, 'conditional': set()},
            'c': {'unconditional': set(), 'conditional': set()},
        }
        visitor = utils.ImportVisitor()
        levels = visitor._dependency_levels(graph)
        assert levels == {'a': 2, 'b': 1, 'c': 0}
        ordered = visitor._order_nodes_by_levels(graph, levels)
        assert ordered == [['c'], ['b'], ['a']]

        cyclic = {
            'a': {'unconditional': {'b'}, 'conditional': set()},
            'b': {'unconditional': {'a'}, 'conditional': set()},
        }
        assert visitor._dependency_levels(cyclic) == {'a': 2, 'b': 1}

    def test_reorder_and_sort_edges(self) -> None:
        """Ручные приоритеты и сортировка рёбер по важности узлов."""
        visitor = utils.ImportVisitor()
        graph: dict[str, dict[str, set[str]]] = {
            name: {'unconditional': set(), 'conditional': set()}
            for name in ('cvat', 'utils', 'zzz', 'aaa')
        }
        order = visitor._reorder_nodes_by_importance(graph, None)
        assert order['cvat'] == 0
        assert order['utils'] == 1

        big_graph: dict[str, dict[str, set[str]]] = {
            name: {'unconditional': set(), 'conditional': set()}
            for name in list('abcdefghij')
        }
        safe_names = {name: f'node_{ind}' for ind, name in enumerate(sorted(big_graph))}
        edges = [
            ('-->', 'a', 'b'),
            ('-->', 'a', 'j'),
            ('-->', 'j', 'a'),
            ('-.->', 'a', 'i'),
            ('-->', 'i', 'j'),
            ('-->', 'j', 'i'),
        ]
        sorted_edges = visitor._sort_edges_for_minimal_crossings(
            edges,
            safe_names,
            {'i', 'j'},
            big_graph,
        )
        assert sorted(sorted_edges) == sorted(edges)

    def test_to_mermaid_variants(self, project: Any, tmp_path: Path) -> None:
        """Mermaid: сортировка, внешний сортировщик и файл."""
        visitor = utils.ImportVisitor()
        files = [str(project / name) for name in ('a.py', 'b.py', 'c.py')]
        graph = visitor.build_dependency_graph(files)

        plain = visitor.to_mermaid(graph)
        assert 'graph RL' in plain
        assert '-->' in plain
        assert visitor.to_mermaid(graph, sort=True)

        def external(graph_: Any) -> Any:
            return (['c', 'b', 'zzz'], [('-->', 'a', 'b'), ('-->', 'zzz', 'a')])

        external_result = visitor.to_mermaid(graph, sort=external)
        assert 'node_' in external_result
        assert 'zzz' not in external_result

        def failing(graph_: Any) -> None:
            msg = 'сломался'
            raise RuntimeError(msg)

        assert visitor.to_mermaid(graph, sort=failing)

        # БАГ: при внешнем сортировщике, вернувшем None, edges остаётся None.
        with pytest.raises(TypeError):
            visitor.to_mermaid(graph, sort=lambda _: (None, None))

        path = tmp_path / 'graph.mmd'
        assert visitor.to_mermaid(graph, filename=str(path)) is None
        assert path.exists()
        assert 'graph RL' in path.read_text(encoding='utf-8')

    def test_to_mermaid_conditional_and_duplicates(self) -> None:
        """Условные рёбра рисуются пунктиром, дубликаты не повторяются."""
        graph = {
            'a': {'unconditional': {'b'}, 'conditional': {'b', 'c'}},
            'b': {'unconditional': set(), 'conditional': set()},
            'c': {'unconditional': set(), 'conditional': set()},
        }
        text = utils.ImportVisitor().to_mermaid(graph)
        assert '-.->' in text
        edges = [
            line
            for line in text.splitlines()
            if ' --> ' in line and line.strip().endswith(';')
        ]
        assert len(edges) == 1

    def test_to_mermaid_dangling_dependency_raises(self) -> None:
        """БАГ: зависимость на модуль вне графа роняет расчёт уровней."""
        graph = {
            'a': {'unconditional': set(), 'conditional': {'zzz'}},
        }
        with pytest.raises(KeyError, match='zzz'):
            utils.ImportVisitor().to_mermaid(graph)

    def test_to_dot_variants(self, tmp_path: Path) -> None:
        """DOT: сортировка, sink-узлы, условные рёбра и файл."""
        visitor = utils.ImportVisitor()
        graph = {
            'a': {'unconditional': {'b'}, 'conditional': {'c', 'b', 'zzz'}},
            'b': {'unconditional': set(), 'conditional': set()},
            'c': {'unconditional': set(), 'conditional': set()},
        }
        plain = visitor.to_dot(graph)
        assert plain.startswith('digraph dependencies')
        assert 'rank=same' in plain
        assert 'style=dashed' in plain
        assert 'zzz' not in plain
        assert plain.count(' -> ') == 2
        assert visitor.to_dot(graph, sort=True)

        no_sinks = {
            'a': {'unconditional': {'b'}, 'conditional': set()},
            'b': {'unconditional': {'a'}, 'conditional': set()},
        }
        assert 'rank=same' not in visitor.to_dot(no_sinks)

        broken = {'a': {'unconditional': {'zzz'}, 'conditional': set()}}
        assert 'zzz' not in visitor.to_dot(broken)

        path = tmp_path / 'graph.dot'
        assert visitor.to_dot(graph, filename=str(path)) is None
        assert path.exists()

    def test_draw_dependency_methods(self, project: Any, tmp_path: Path) -> None:
        """Обе функции отрисовки поддерживают фильтрацию и файл."""
        visitor = utils.ImportVisitor()
        files = [str(project / name) for name in ('a.py', 'b.py', 'c.py')]
        mmd = tmp_path / 'dep.mmd'
        result = visitor.draw_dependency_in_mermaid(
            files,
            filter_short_paths=True,
            output_file=str(mmd),
            sort=False,
        )
        assert result is None
        assert mmd.exists()

        dot = tmp_path / 'dep.dot'
        result = visitor.draw_dependency_in_dot(
            files,
            filter_short_paths=False,
            output_file=str(dot),
            sort=True,
        )
        assert result is None
        assert dot.exists()

        assert visitor.draw_dependency_in_mermaid(files, sort=True)
        assert visitor.draw_dependency_in_dot(files, sort=False)

    def test_draw_repo_dependency_graphs(self, project: Any) -> None:
        """Графы репозитория пишутся в папку и пропускают файлы на '_'."""
        mmd = utils.draw_repo_dependency_graph(str(project), sort=False)
        assert mmd == str(project / 'dependency_graph.mmd')
        assert os.path.exists(mmd)
        text = Path(mmd).read_text(encoding='utf-8')
        assert '_skip' not in text

        dot = utils.draw_repo_dependency_graph_dot(str(project), sort=True)
        assert dot == str(project / 'dependency_graph.dot')
        assert os.path.exists(dot)


# ============================================================================
# Списки файлов и имена файлов
# ============================================================================


class TestFileListAndNames:
    """Списки файлов, разбор путей и кодирование имён."""

    @pytest.fixture
    def tree(self, tmp_path: Path) -> Any:
        """Дерево с файлами разных расширений."""
        (tmp_path / 'sub').mkdir()
        (tmp_path / 'a.py').write_text('')
        (tmp_path / 'b.txt').write_text('')
        (tmp_path / 'sub' / 'c.py').write_text('')
        return tmp_path

    def test_get_file_list_all_and_extensions(self, tree: Any) -> None:
        """Все файлы, фильтр по расширению и рекурсия."""

        def rel(paths: Any) -> list[str]:
            return sorted(os.path.relpath(path, tree) for path in paths)

        assert rel(utils.get_file_list(str(tree))) == ['a.py', 'b.txt', 'sub/c.py']
        assert rel(utils.get_file_list(str(tree), '.py')) == ['a.py', 'sub/c.py']
        assert rel(utils.get_file_list(str(tree), '.py', False)) == ['a.py']
        assert rel(utils.get_file_list(str(tree), ('.PY',), False)) == ['a.py']
        assert rel(utils.get_file_list(str(tree), '.*', False)) == ['a.py', 'b.txt']

    def test_get_file_list_dirs(self, tree: Any) -> None:
        """Режим 'dir': папки добавляются с рекурсией и без."""

        def rel(paths: Any) -> list[str]:
            return sorted(os.path.relpath(path, tree) for path in paths)

        assert rel(utils.get_file_list(str(tree), 'dir')) == ['.', 'sub']
        assert rel(utils.get_file_list(str(tree), ['dir', '.py'], False)) == [
            '.',
            'a.py',
            'sub',
        ]

    def test_get_file_list_bad_path(self, tmp_path: Path) -> None:
        """Несуществующая папка — FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match='существующей папки'):
            utils.get_file_list(str(tmp_path / 'missing'))

    def test_split_dir_name_ext(self) -> None:
        """Путь разделяется на папку, имя и расширение."""
        assert utils.split_dir_name_ext('/a/b/c.txt') == ('/a/b', 'c', '.txt')
        assert utils.split_dir_name_ext('c') == ('', 'c', '')

    def test_str2filename_roundtrip(self) -> None:
        """Кодирование обратимо, включая кириллицу и спецсимволы."""
        for original in ('abc', 'Привет мир!', 'a/b', ''):
            encoded = utils.str2filename(original)
            assert encoded.startswith('f_')
            assert utils.filename2str(encoded) == original
        assert utils.str2filename('a/b') == 'f_a%2Fb'

    def test_filename2str_errors(self) -> None:
        """Некорректные закодированные имена дают ValueError."""
        with pytest.raises(ValueError, match='отсутствует префикс'):
            utils.filename2str('abc')
        with pytest.raises(ValueError, match='Неполная'):
            utils.filename2str('f_%')
        with pytest.raises(ValueError, match='Неполная'):
            utils.filename2str('f_%4')
        with pytest.raises(ValueError, match='Неверный'):
            utils.filename2str('f_%zz')


# ============================================================================
# Параллельная обработка и преобразования
# ============================================================================


class TestParallel:
    """mpmap, пакетная обработка и вспомогательные обёртки."""

    def test_batch_helpers(self) -> None:
        """Группировка функций и аргументов для mpmap."""
        assert utils.batch_mpmap_func([max, min], [1, 5], [3, 0]) == [3, 0]
        batches = utils.batch_mpmap_args(max, ([1, 2, 3],), batch_size=2)
        assert batches[0] == [[max, max], [max]]
        assert batches[1] == [[1, 2], [3]]

    def test_mpmap_single_process(self) -> None:
        """num_procs=1 выполняет всё в текущем процессе."""
        assert utils.mpmap(_mp_double, [1, 2, 3], num_procs=1) == [2, 4, 6]
        assert utils.mpmap(_mp_add, [1, 2], [10, 20], num_procs=1) == [11, 22]
        # batch_size=0 приводится к 1:
        assert utils.mpmap(_mp_double, [1, 2], num_procs=1, batch_size=0) == [2, 4]

    def test_mpmap_requires_args(self) -> None:
        """Без списков аргументов — ValueError."""
        with pytest.raises(ValueError, match='хотя бы один'):
            utils.mpmap(_mp_double)

    def test_mpmap_multiprocessing(self) -> None:
        """Параллельный режим, несколько аргументов и группировка задач."""
        assert utils.mpmap(_mp_double, [1, 2, 3], num_procs=2) == [2, 4, 6]
        assert utils.mpmap(_mp_pow, [2, 3], [3, 2], num_procs=2) == [8, 9]
        assert utils.mpmap(_mp_double, [1, 2, 3], num_procs=2, batch_size=2) == [
            2,
            4,
            6,
        ]
        # Вещественное num_procs интерпретируется как доля ядер:
        assert utils.mpmap(_mp_double, [1, 2], num_procs=1e-9) == [2, 4]

    def test_istarmap_bad_chunksize(self) -> None:
        """Нулевой chunksize запрещён."""
        with Pool(1) as pool, pytest.raises(ValueError, match='Chunksize'):
            pool.istarmap(_mp_double, [(1,)], 0)  # type: ignore[attr-defined]

    def test_invzip(self) -> None:
        """Invzip переразбивает список кортежей по аргументам."""
        source = [(1, 2, 3), (4, 5, 6)]
        result = utils.invzip(source)
        assert result == [[1, 4], [2, 5], [3, 6]]
        assert list(zip(*result, strict=False)) == source

    def test_exec_wrappers(self) -> None:
        """exec_function и exec_Functor вызывают переданный объект."""
        assert utils.exec_function(int, '3') == 3
        assert utils.exec_Functor(_Functor, 1) == 2


# ============================================================================
# Разные утилиты
# ============================================================================


class TestScalarUtils:
    """Простые преобразования значений, индексов и списков."""

    def test_a2hw(self) -> None:
        """Одиночные значения дублируются, пары сохраняются."""
        assert utils.a2hw(5) == (5, 5)
        assert utils.a2hw([5]) == (5, 5)
        assert utils.a2hw((1, 2)) == (1, 2)
        assert utils.a2hw((1, 2, 3), drop_tail=True) == (1, 2)
        with pytest.raises(ValueError, match='1 или 2'):
            utils.a2hw((1, 2, 3))

    def test_rim2arabic(self) -> None:
        """Римские числа переводятся в арабские в любом регистре."""
        assert utils.rim2arabic('XIV') == 14
        assert utils.rim2arabic('mcmxcix') == 1999
        assert utils.rim2arabic('I') == 1

    def test_invert_index_vector(self) -> None:
        """Инверсия вектора индексов и двойная инверсия."""
        vector = [1, 3, 0, 2]
        inverted = utils.invert_index_vector(vector)
        assert inverted == [2, 0, 3, 1]
        assert utils.invert_index_vector(inverted) == vector
        assert utils.invert_index_vector([1, 5, 0, 4]) == [2, 0, None, None, 3, 1]

    def test_flatten_list(self) -> None:
        """Различные глубины уплощения списков."""
        source = [[[], [1], 2], [3, [4, 5]]]
        assert utils.flatten_list(source, 0) == source
        assert utils.flatten_list(source, 1) == [[], [1], 2, 3, [4, 5]]
        assert utils.flatten_list(source, 2) == [1, 2, 3, 4, 5]
        assert utils.flatten_list(source) == [1, 2, 3, 4, 5]

    def test_unflatten_list(self) -> None:
        """Обратное разбиение плоского списка по форме."""
        assert utils.unflatten_list([1, 2, 3, 4], [2, 2]) == [[1, 2], [3, 4]]
        assert utils.unflatten_list([1, 2, 3, 4], [-1, 2]) == [[1, 2], [3, 4]]
        assert utils.unflatten_list([], [0, 2]) == []
        assert utils.unflatten_list([1, 2], [2]) == [1, 2]

    def test_reorder_lists(self) -> None:
        """Несколько списков переставляются по общему шаблону."""
        assert utils.reorder_lists([2, 0, 1], ['a', 'b', 'c'], [1, 2, 3]) == [
            ['c', 'a', 'b'],
            [3, 1, 2],
        ]

    def test_isint_isfloat(self) -> None:
        """Целочисленные и вещественные типы распознаются."""
        assert utils.isint(1)
        assert utils.isint(np.int64(2))
        assert utils.isint(np.dtype('int32'))
        assert utils.isint(np.array([1, 2]))
        assert not utils.isint(1.0)
        assert not utils.isint([1])
        assert utils.isfloat(1.0)
        assert utils.isfloat(np.float32(1))
        assert utils.isfloat(np.dtype('float64'))
        assert utils.isfloat(np.array([1.0]))
        assert not utils.isfloat(1)

    def test_obj_diff(self) -> None:
        """Поиск различий в структурах всех поддерживаемых видов."""
        assert utils.obj_diff([1, 2], [1, 2]) == ''
        assert utils.obj_diff([1, 2], [2, 1]) == ''
        assert 'Несовпадение типов' in utils.obj_diff(1, '1')
        assert 'Несовпадение размеров' in utils.obj_diff([1], [1, 2])
        assert 'Ненайденные ключи' in utils.obj_diff({'a': 1}, {'b': 1})
        dict_diff = utils.obj_diff({'a': 1, 'b': 2}, {'a': 3, 'b': 4})
        assert dict_diff.count('\n') == 1
        assert 'Несовпадение значений' in dict_diff
        list_diff = utils.obj_diff([1, 2], [3, 4])
        assert list_diff.count('\n') == 1
        dict_list_diff = utils.obj_diff([{'a': 1}], [{'a': 2}])
        assert '[0][a]' in dict_list_diff
        assert 'Несовпадение значений' in utils.obj_diff('ab', 'ac')
        # Частичное совпадение списка: различия только по второму элементу.
        partial = utils.obj_diff([1, 2], [1, 3])
        assert partial.startswith('Несовпадение значений [1]')
        # Несортируемые списки сравниваются в исходном порядке.
        assert 'Несовпадение значений' in utils.obj_diff([1, 'a'], [1, 'b'])


class TestCircleInd:
    """Замкнутый целочисленный индекс."""

    def test_inc_dec_and_conversion(self) -> None:
        """Инкремент и декремент замыкаются по кругу."""
        index = utils.CircleInd(3)
        assert int(index) == 0
        assert index() == 0
        assert index.inc() == 1
        assert index.inc() == 2
        assert index.inc() == 0
        assert index.dec() == 2
        assert index.dec() == 1
        assert index == 1
        assert index != 2

    def test_invalid_start(self) -> None:
        """Начальный индекс должен лежать в круге."""
        with pytest.raises(AssertionError):
            utils.CircleInd(3, 5)


class TestInternalRandomSeed:
    """Внутренний генератор случайных чисел."""

    def test_decorator_is_reproducible_and_isolated(self) -> None:
        """Декоратор продолжает внутренний ГПСЧ и не трогает внешний."""
        internal = utils.InternalRandomSeed()
        draw = internal(random.randint)

        random.seed(99)
        expected = [random.random() for _ in range(2)]

        random.seed(99)
        first = draw(0, 100)
        second = draw(0, 100)
        actual = [random.random(), random.random()]

        assert (first, second) == (81, 14)
        assert actual == expected

        draw.reset_seed()
        assert draw(0, 100) == 81

    def test_context_manager(self) -> None:
        """Контекстный менеджер подменяет и возвращает состояние ГПСЧ."""
        internal = utils.InternalRandomSeed()
        random.seed(5)
        expected = random.random()

        random.seed(5)
        with internal:
            random.randint(0, 100)
        assert random.random() == expected

    def test_swap_random_python(self) -> None:
        """swap_random_python возвращает предыдущее состояние."""
        old = random.getstate()
        new = random.Random(1).getstate()
        returned = utils.InternalRandomSeed.swap_random_python(new)
        assert returned == old
        assert random.getstate() == new
        random.setstate(old)


class TestJupyterContexts:
    """Контексты TimeIt, AnnotateIt, Beep, подавление логов."""

    def test_cls(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Cls вызывает системную очистку и очистку вывода."""
        commands: list[Any] = []
        monkeypatch.setattr(utils.os, 'system', commands.append)
        monkeypatch.setattr(
            utils,
            'clear_output',
            lambda wait: commands.append(('clear', wait)),
        )
        utils.cls()
        assert commands[0] in {'clear', 'cls'}
        assert commands[1] == ('clear', True)

    def test_timeit(self, capsys: pytest.CaptureFixture[str]) -> None:
        """TimeIt измеряет время и печатает заголовок при наличии."""
        with utils.TimeIt() as timer:
            pass
        assert timer() >= 0
        with utils.TimeIt('работу') as timer:
            pass
        assert 'На работу потрачено' in capsys.readouterr().out
        assert timer() >= 0

    def test_annotate_it(self, capsys: pytest.CaptureFixture[str]) -> None:
        """AnnotateIt выводит начало и конец, если включён."""
        with utils.AnnotateIt():
            pass
        assert capsys.readouterr().out == ''

        with utils.AnnotateIt('start', 'end'):
            pass
        out = capsys.readouterr().out
        assert 'start' in out
        assert 'end  ' in out

        annotation = utils.AnnotateIt('start')
        annotation.__enter__()
        assert annotation.start_annotation == '⏳ start'
        assert annotation.end_annotation == '✅start'
        annotation.__exit__(None, None, None)

    def test_beep_outside_notebook(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Вне Jupyter Beep не создаёт beeper и не падает."""
        with utils.Beep() as beeper:
            assert not hasattr(beeper, 'beeper')
        assert 'не в ноутбуке' in capsys.readouterr().out
        with utils.Beep(1, 2):
            pass
        assert 'не в ноутбуке' in capsys.readouterr().out

    def test_beep_in_fake_notebook(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """В Jupyter число гудков определяется паузами."""
        calls = []

        class FakeBeeper:
            def beep(self, **kwargs: Any) -> None:
                calls.append(kwargs)

        module = types.ModuleType('jupyter_beeper')
        module.Beeper = FakeBeeper  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, 'jupyter_beeper', module)
        monkeypatch.setattr(
            'IPython.get_ipython',
            lambda: types.SimpleNamespace(kernel=object()),
        )
        times = iter([0.0, 100.0])
        monkeypatch.setattr(utils.time, 'time', lambda: next(times))

        with utils.Beep(1, 2, 3) as beeper:
            pass
        assert len(calls) == 6
        assert beeper.pauses == [1, 2, 3]

    def test_beep_stops_on_large_pause(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Гудки прекращаются, когда очередная пауза не пройдена."""
        calls = []

        class FakeBeeper:
            def beep(self, **kwargs: Any) -> None:
                calls.append(kwargs)

        module = types.ModuleType('jupyter_beeper')
        module.Beeper = FakeBeeper  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, 'jupyter_beeper', module)
        monkeypatch.setattr(
            'IPython.get_ipython',
            lambda: types.SimpleNamespace(kernel=object()),
        )
        times = iter([0.0, 100.0])
        monkeypatch.setattr(utils.time, 'time', lambda: next(times))

        with utils.Beep(50, 200):
            pass
        assert len(calls) == 2

    def test_beep_default_single_interval(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Без аргументов используется одна пауза [0]."""
        calls = []

        class FakeBeeper:
            def beep(self, **kwargs: Any) -> None:
                calls.append(kwargs)

        module = types.ModuleType('jupyter_beeper')
        module.Beeper = FakeBeeper  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, 'jupyter_beeper', module)
        monkeypatch.setattr(
            'IPython.get_ipython',
            lambda: types.SimpleNamespace(kernel=object()),
        )
        times = iter([0.0, 0.0])
        monkeypatch.setattr(utils.time, 'time', lambda: next(times))

        with utils.Beep() as beeper:
            pass
        assert beeper.pauses == [0]
        assert len(calls) == 2

    def test_beep_without_jupyter_beeper(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Без установленного jupyter_beeper звук отключается."""
        monkeypatch.setitem(sys.modules, 'jupyter_beeper', None)
        monkeypatch.setattr(
            'IPython.get_ipython',
            lambda: types.SimpleNamespace(kernel=object()),
        )
        with utils.Beep() as beeper:
            assert not hasattr(beeper, 'beeper')
        assert 'jupyter_beeper' in capsys.readouterr().out

    def test_suppress_module_logs(self, caplog: pytest.LogCaptureFixture) -> None:
        """Логи указанного модуля подавляются внутри контекста."""
        module_name = 'utils_behavior_suppress'
        logger = logging.getLogger(module_name)
        handler = logging.StreamHandler()
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)

        with utils.SuppressModuleLogs(module_name, logging.ERROR) as holder:
            assert logger.level == logging.ERROR
            assert handler.level == logging.ERROR
            assert holder._is_our_module(module_name)
            assert holder._is_our_module(module_name + '.child')
            assert not holder._is_our_module('other_module')

            new_logger = logging.getLogger(module_name + '.new')
            assert new_logger.level == logging.ERROR
            new_logger.addHandler(logging.NullHandler())

            other = logging.getLogger('utils_behavior_other')
            assert other.level == logging.NOTSET
            foreign_handler = logging.NullHandler()
            other.addHandler(foreign_handler)
            assert foreign_handler.level == logging.NOTSET
            other.removeHandler(foreign_handler)
            root = logging.getLogger()
            assert root is logging.root

        assert logging.getLogger is holder._orig_getLogger
        assert logging.Logger.addHandler is holder._orig_addHandler
        logger.removeHandler(handler)

    def test_suppress_without_module_name_matches_all(self) -> None:
        """Пустое имя модуля подавляет все логгеры."""
        holder = utils.SuppressModuleLogs()
        assert holder._is_our_module('anything')
        assert holder._is_our_module('')


class TestDelayedInit:
    """Отложенная инициализация объектов."""

    def test_ordinary_class_is_initialized(self) -> None:
        """Обычный класс создаётся при первом обращении к атрибуту."""

        class Plain:
            def __init__(self, value: Any = 1) -> None:
                self.value = value

        delayed = utils.DelayedInit(Plain)
        assert isinstance(delayed, utils.DelayedInit)
        assert delayed.value == 1
        assert isinstance(delayed, Plain)

    def test_call_initializes_before_first_attribute(self) -> None:
        """Вызов до чтения атрибутов идёт через __call__ DelayedInit."""

        class Box:
            def __init__(self, x: Any = 1) -> None:
                self.x = x

            def __call__(self, z: Any = 0) -> Any:
                return self.x + z

        delayed = utils.DelayedInit(Box, args=[5])
        assert delayed(2) == 7
        assert isinstance(delayed, Box)

    def test_args_and_kwargs_funcs(self) -> None:
        """Аргументы конструктора дополняются результатами функций."""

        class Box:
            def __init__(self, x: Any = 1, y: Any = 2) -> None:
                self.x = x
                self.y = y

        delayed = utils.DelayedInit(
            Box,
            args_func=lambda: [7],
            kwargs_func=lambda: {'y': 8},
        )
        assert delayed.x == 7
        assert delayed.y == 8

    def test_explicit_init_method(self) -> None:
        """Не-__init__ конструктор вызывается как метод класса."""

        class Box:
            def __init__(self) -> None:
                self.x = 1

            @classmethod
            def create(cls, x: Any) -> Any:
                obj = cls()
                obj.x = x
                return obj

        delayed = utils.DelayedInit(Box, init_method='create', args=[5])
        assert delayed.x == 5
        assert isinstance(delayed, Box)

    def test_missing_attribute(self) -> None:
        """Отсутствующий атрибут даёт AttributeError."""

        class Box:
            def __init__(self) -> None:
                self.x = 1

        delayed = utils.DelayedInit(Box)
        with pytest.raises(AttributeError, match='не найден'):
            delayed.missing


def test_disable_methods() -> None:
    """Отключённые методы кидают AttributeError, остальные работают."""

    class Parent:
        def method1(self) -> Any:
            return 1

        def method2(self) -> Any:
            return 2

    @utils.disable_methods('method1')
    class Child(Parent):
        pass

    child = Child()
    assert child.method2() == 2
    with pytest.raises(AttributeError, match='отключен'):
        child.method1()


class TestCartesianProduct:
    """Матрица применения функции к декартову произведению."""

    def test_with_second_values(self) -> None:
        """Прямое декартово произведение двух списков."""
        result = utils.apply_on_cartesian_product(
            _mp_add,
            [1, 2],
            [10, 20],
            num_procs=1,
        )
        assert result.tolist() == [[11, 21], [12, 22]]

    def test_diagonal_value(self) -> None:
        """diag_val сразу записывается на диагональ."""
        result = utils.apply_on_cartesian_product(
            _mp_add,
            [1, 2],
            diag_val=0,
            num_procs=1,
        )
        assert result.tolist() == [[0, 3], [3, 0]]

    def test_symmetric(self) -> None:
        """Симметричная функция считается один раз на пару."""
        result = utils.apply_on_cartesian_product(
            _mp_add,
            [1, 2, 3],
            symmetric=True,
            num_procs=1,
        )
        assert result.tolist() == [[2, 3, 4], [3, 4, 5], [4, 5, 6]]

    def test_asymmetric_without_diag(self) -> None:
        """Несимметричная функция заполняет обе половины матрицы."""
        result = utils.apply_on_cartesian_product(_mp_pow, [1, 2], num_procs=1)
        assert result.tolist() == [[1, 1], [2, 4]]


class TestRetry:
    """Декоратор повторного выполнения при исключениях."""

    def test_success_first_attempt(self) -> None:
        """Успешный вызов выполняется ровно один раз."""
        calls = []

        @utils.Retry(max_attempts=3)
        def function() -> Any:
            calls.append(1)
            return 'ok'

        assert function() == 'ok'
        assert calls == [1]

    def test_retries_then_succeeds(self) -> None:
        """После допустимого исключения выполнение повторяется."""
        calls = []

        @utils.Retry(max_attempts=3, exception=ValueError)
        def function() -> Any:
            calls.append(1)
            if len(calls) < 3:
                msg = 'ещё раз'
                raise ValueError(msg)
            return 'ok'

        assert function() == 'ok'
        assert len(calls) == 3

    def test_unacceptable_exception_raised_immediately(self) -> None:
        """Недопустимое исключение не повторяется."""
        calls = []

        @utils.Retry(max_attempts=3, exception=ValueError)
        def function() -> None:
            calls.append(1)
            msg = 'не то'
            raise TypeError(msg)

        with pytest.raises(TypeError, match='не то'):
            function()
        assert len(calls) == 1

    def test_exhausted_single_exception(self) -> None:
        """Исчерпание попыток с одним исключением пробрасывает его."""
        calls = []

        @utils.Retry(max_attempts=2, exception=ValueError)
        def function() -> None:
            calls.append(1)
            msg = 'всегда'
            raise ValueError(msg)

        with pytest.raises(ValueError, match='всегда'):
            function()
        assert len(calls) == 2

    def test_exhausted_multiple_exceptions_raise_group(self) -> None:
        """Разные исключения объединяются в ExceptionGroup."""
        calls: list[int] = []

        @utils.Retry(max_attempts=3, exception=ValueError)
        def function() -> None:
            number = len(calls)
            calls.append(1)
            raise ValueError(str(number))

        with pytest.raises(ExceptionGroup) as error:
            function()
        assert len(error.value.exceptions) == 3

    def test_sleep_and_backoff(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Пауза между попытками растёт с backoff и ограничена 5 секундами."""
        sleeps: list[float] = []
        monkeypatch.setattr(utils.time, 'sleep', sleeps.append)

        @utils.Retry(max_attempts=3, exception=ValueError, sleep_s=3, backoff=2)
        def function() -> None:
            msg = 'x'
            raise ValueError(msg)

        with pytest.raises(ValueError):
            function()
        assert sleeps == [3, 5]

    def test_is_acceptable_exception_variants(self) -> None:
        """Проверка типа, экземпляра и строкового сообщения."""
        assert utils.Retry(exception=ValueError).is_acceptable_exception(
            ValueError('x'),
        )
        assert utils.Retry(exception='boom').is_acceptable_exception(ValueError('boom'))
        assert utils.Retry(exception=ValueError('boom')).is_acceptable_exception(
            ValueError('boom'),
        )
        assert not utils.Retry(exception='boom').is_acceptable_exception(
            ValueError('other'),
        )
        assert utils.Retry(exception=[TypeError, ValueError]).is_acceptable_exception(
            ValueError('x'),
        )

    def test_invalid_exception_member(self) -> None:
        """Некорректный элемент списка исключений — TypeError."""
        retry = utils.Retry(exception=[42])
        with pytest.raises(TypeError):
            retry.is_acceptable_exception(ValueError('x'))

        # Класс, не являющийся исключением, тоже отвергается:
        retry = utils.Retry(exception=[int])
        with pytest.raises(TypeError, match='Неожиданное исключение'):
            retry.is_acceptable_exception(ValueError('x'))

    def test_invalid_exception_value(self) -> None:
        """Некорректное значение exception — TypeError при проверке."""
        retry = utils.Retry(exception=42)
        with pytest.raises(TypeError):
            retry.is_acceptable_exception(ValueError('x'))


def test_restart_kernel_and_run_all_cells() -> None:
    """БАГ: функция использует неимпортированный display."""
    with pytest.raises(NameError, match='display'):
        utils.restart_kernel_and_run_all_cells()


class TestAdditionalBranches:
    """Дополнительные ветки, закрепляющие поведение старой версии."""

    def test_fig2nparray_uses_current_figure(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Без аргумента захватывается текущая фигура matplotlib."""
        fig = plt.figure()
        fig.add_subplot(111).plot([0, 1], [0, 1])
        width, height = fig.canvas.get_width_height()
        monkeypatch.setattr(utils.plt, 'gcf', lambda: fig)
        monkeypatch.setattr(
            fig.canvas,
            'tostring_rgb',
            lambda: bytes(width * height * 3),
            raising=False,
        )
        monkeypatch.setattr(utils.plt, 'show', lambda: None)
        result = utils.fig2nparray()
        assert result.shape == (height, width, 3)

    def test_overlap_with_alpha_float64_restores_dtype(self) -> None:
        """Изображение float64 после наложения снова становится float64."""
        image: np.ndarray = np.full((4, 4, 3), 0.5, np.float64)
        watermark: np.ndarray = np.zeros((4, 4, 4), np.float64)
        watermark[..., 3] = 0.5
        result = utils.overlap_with_alpha(image, watermark)
        assert result.dtype == np.float64
        assert result.shape == (4, 4, 3)

    def test_color_hsv_out_of_range_returns_none(self) -> None:
        """БАГ: при h > 1 не срабатывает ни один сектор — возвращается None."""
        assert utils.color_float_hsv_to_uint8_rgb(1.2) is None

    def test_img2film_reuses_ready_template(self) -> None:
        """Повторное изображение того же типа использует готовый шаблон."""
        film = utils.Img2Film(
            dpmm=1,
            inner_size=(24, 36),
            outer_size=(35, 37),
            num_holes=2,
        )
        first = film.apply2img(np.zeros((24, 36, 3), np.uint8))
        second = film.apply2img(np.full((24, 36, 3), 200, np.uint8))
        assert first.shape == second.shape == (35, 37, 3)
        assert not np.array_equal(first, second)

    def test_img2film_call_with_mocked_ndims(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """__call__ при моке imread проверяет несуществующий атрибут ndims."""
        film = utils.Img2Film(
            dpmm=1,
            inner_size=(24, 36),
            outer_size=(35, 37),
            num_holes=2,
        )

        class ColorImage(np.ndarray):
            ndims = 3

        color: np.ndarray = np.full((24, 36, 3), 100, np.uint8).view(
            ColorImage,
        )
        monkeypatch.setattr(utils.cv2, 'imread', lambda _: color)
        assert film('color.png').shape == (35, 37, 3)

        class GrayImage(np.ndarray):
            ndims = 2

        gray: np.ndarray = np.full((24, 36), 100, np.uint8).view(
            GrayImage,
        )
        monkeypatch.setattr(utils.cv2, 'imread', lambda _: gray)
        assert film('gray.png').shape == (35, 37)

    def test_imread_buffer_unopened_video(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Если VideoCapture не открылся, буфер кидает ValueError."""

        class ClosedCapture:
            def isOpened(self) -> Any:
                return False

            def release(self) -> None:
                pass

        monkeypatch.setattr(utils.cv2, 'VideoCapture', lambda _: ClosedCapture())
        with pytest.raises(ValueError, match='Невозможно открыть'):
            utils.ImReadBuffer()(str(tmp_path / 'broken.mp4'))

    def test_get_empty_dir_existing_empty(self, tmp_path: Path) -> None:
        """Существующая пустая папка возвращается без изменений."""
        path = tmp_path / 'already_empty'
        path.mkdir()
        assert utils.get_empty_dir(str(path)) == str(path)

    def test_zipper_remove_source_file(self, tmp_path: Path) -> None:
        """remove_source удаляет и одиночный файл после сжатия."""
        file = tmp_path / 'x.txt'
        file.write_text('x')
        target = tmp_path / 'x.zip'
        assert utils.Zipper.compress(str(file), str(target), remove_source=True) == str(
            target,
        )
        assert not file.exists()

    def test_build_dependency_graph_skips_external_and_tracks_conditional(
        self,
        tmp_path: Path,
    ) -> None:
        """Внешние импорты игнорируются, условные зависимости сохраняются."""
        (tmp_path / 'a.py').write_text('import os\nimport b\n')
        (tmp_path / 'b.py').write_text('def f():\n    import a\n')
        graph = utils.ImportVisitor().build_dependency_graph(
            [str(tmp_path / 'a.py'), str(tmp_path / 'b.py')],
        )
        assert graph['a']['unconditional'] == {'b'}
        assert graph['a']['conditional'] == set()
        assert graph['b']['conditional'] == {'a'}

    def test_filter_edges_diamond(self) -> None:
        """В ромбе все рёбра сохраняются, повторный длинный путь не растёт."""
        edges = [('a', 'b'), ('a', 'c'), ('b', 'd'), ('c', 'd')]
        kept = utils.ImportVisitor._filter_edges_by_longest_paths(edges)
        assert kept == set(edges)

    def test_sort_edges_between_peripheral_nodes(self) -> None:
        """Рёбра между периферийными узлами попадают в последнюю группу."""
        graph: dict[str, dict[str, set[str]]] = {
            name: {'unconditional': set(), 'conditional': set()}
            for name in 'abcdefghij'
        }
        visitor = utils.ImportVisitor()
        safe_names = {name: f'node_{ind}' for ind, name in enumerate(sorted(graph))}
        edges = [('-->', 'i', 'j')]
        assert (
            visitor._sort_edges_for_minimal_crossings(edges, safe_names, set(), graph)
            == edges
        )

    def test_to_mermaid_external_unknown_edge_skipped(self) -> None:
        """Внешний сортировщик может вернуть ребро на отсутствующий узел."""
        graph = {
            'a': {'unconditional': {'b'}, 'conditional': set()},
            'b': {'unconditional': set(), 'conditional': set()},
        }

        def external(_: Any) -> Any:
            return (['a', 'b'], [('-->', 'a', 'b'), ('-->', 'a', 'zzz')])

        text = utils.ImportVisitor().to_mermaid(graph, sort=external)
        assert 'zzz' not in text
        assert 'node_1 --> node_0;' in text

    def test_to_dot_skips_unknown_unconditional_target(self) -> None:
        """DOT пропускает безусловные рёбра на модули вне графа."""
        graph = {
            'a': {'unconditional': {'b', 'zzz'}, 'conditional': set()},
            'b': {'unconditional': set(), 'conditional': set()},
        }
        text = utils.ImportVisitor().to_dot(graph)
        assert '"zzz"' not in text
        assert '"a" -> "b";' in text

    def test_obj2json_unsupported_object(self, tmp_path: Path) -> None:
        """Объект без поддержки NpEncoder даёт TypeError."""
        with pytest.raises(TypeError):
            utils.obj2json({'x': object()}, str(tmp_path / 'unsupported.json'))

    def test_retry_non_exception_class(self) -> None:
        """Класс, не являющийся исключением, даёт TypeError."""

        class NotException:
            pass

        retry = utils.Retry(exception=[NotException])
        with pytest.raises(TypeError, match='Неожиданное'):
            retry.is_acceptable_exception(ValueError('x'))

    def test_beep_without_beeper_module(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """В ноутбуке без jupyter_beeper выводится предупреждение."""
        monkeypatch.setattr(
            'IPython.get_ipython',
            lambda: types.SimpleNamespace(kernel=object()),
        )
        monkeypatch.setitem(sys.modules, 'jupyter_beeper', None)
        with utils.Beep(1) as beeper:
            pass
        assert 'не установлен' in capsys.readouterr().out
        assert not hasattr(beeper, 'beeper')

    def test_beep_default_single_pause(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Без пауз Beep использует одну паузу [0] и два гудка."""
        calls = []

        class FakeBeeper:
            def beep(self, **kwargs: Any) -> None:
                calls.append(kwargs)

        module = types.ModuleType('jupyter_beeper')
        module.Beeper = FakeBeeper  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, 'jupyter_beeper', module)
        monkeypatch.setattr(
            'IPython.get_ipython',
            lambda: types.SimpleNamespace(kernel=object()),
        )
        times = iter([0.0, 100.0])
        monkeypatch.setattr(utils.time, 'time', lambda: next(times))
        with utils.Beep() as beeper:
            pass
        assert beeper.pauses == [0]
        assert len(calls) == 2

    def test_suppress_add_handler_for_other_module(self) -> None:
        """Обработчик чужого логгера не трогается, но добавляется."""
        own_name = 'utils_behavior_suppress_own'
        other_name = 'utils_behavior_suppress_other'
        with utils.SuppressModuleLogs(own_name, logging.ERROR):
            other = logging.getLogger(other_name)
            handler = logging.StreamHandler()
            other.addHandler(handler)
            assert handler.level == logging.NOTSET
            other.removeHandler(handler)

    def test_delayed_init_call_before_attribute_access(self) -> None:
        """__call__ сам запускает отложенную инициализацию."""

        class Box:
            def __init__(self, x: Any = 1) -> None:
                self.x = x

            def __call__(self, z: Any = 0) -> Any:
                return self.x + z

        delayed = utils.DelayedInit(Box, args=[5])
        assert delayed(2) == 7
        assert isinstance(delayed, Box)

    def test_obj_diff_partial_and_unorderable_lists(self) -> None:
        """Различия находятся при частичном совпадении и несортируемых списках."""
        assert utils.obj_diff({'a': 1, 'b': 2}, {'a': 1, 'b': 3}) == (
            'Несовпадение значений [b]: 2 != 3!'
        )
        diff = utils.obj_diff([1, 'a'], [1, 'b'])
        assert '[1]' in diff

    def test_main_guard_builds_dependency_graph(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """При запуске utils.py как скрипта создаётся dependency_graph.mmd."""
        real_dirname = os.path.dirname
        monkeypatch.setattr(
            utils.os.path,
            'dirname',
            lambda path: (
                str(tmp_path) if path == utils.__file__ else real_dirname(path)
            ),
        )
        source = Path(utils.__file__).read_text(encoding='utf-8')
        namespace = {'__name__': '__main__', '__file__': utils.__file__}
        exec(compile(source, utils.__file__, 'exec'), namespace)  # noqa: S102
        graph = tmp_path / 'dependency_graph.mmd'
        assert graph.exists()
        assert 'graph RL' in graph.read_text(encoding='utf-8')
