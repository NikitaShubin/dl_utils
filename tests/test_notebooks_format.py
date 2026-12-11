"""Проверка формата `.ipynb`: `source` — список строк, как пишет Jupyter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {'.git', '.ipynb_checkpoints', '.venv', 'node_modules', 'venv'}


def _find_notebooks() -> list[Path]:
    """Возвращает все ноутбуки репозитория, кроме служебных папок."""
    return sorted(
        path
        for path in ROOT.rglob('*.ipynb')
        if not SKIP_DIRS.intersection(path.relative_to(ROOT).parts)
    )


def _check_source(path: Path, source: object, cell_index: int) -> None:
    """Проверяет представление `source` одной кодовой ячейки."""
    where = f'{path.relative_to(ROOT)}: ячейка {cell_index}'

    assert isinstance(source, list), f'{where}: source должен быть списком строк'
    assert all(isinstance(line, str) for line in source), (
        f'{where}: каждый элемент source должен быть строкой'
    )
    if not source:
        return

    for line_index, line in enumerate(source[:-1]):
        assert line.endswith('\n'), (
            f'{where}, строка {line_index}: нужен перевод строки в конце'
        )
    assert source[-1] != '', f'{where}: последняя строка не должна быть пустой'
    assert not source[-1].endswith('\n'), (
        f'{where}: последняя строка не должна оканчиваться переводом строки'
    )


NOTEBOOKS = _find_notebooks()


@pytest.mark.parametrize(
    'path',
    NOTEBOOKS,
    ids=[str(path.relative_to(ROOT)) for path in NOTEBOOKS],
)
def test_notebook_source_format(path: Path) -> None:
    """Проверяет, что ноутбук сохранён в каноническом формате Jupyter."""
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        pytest.fail(f'{path.relative_to(ROOT)}: некорректный JSON: {exc}')

    for cell_index, cell in enumerate(data.get('cells', [])):
        if cell.get('cell_type') == 'code':
            _check_source(path, cell.get('source'), cell_index)
