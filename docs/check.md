# ✅ check.sh: проверка Python и инфраструктуры

Проверка Python и инфраструктуры: [`check-py.sh`](check-py.md) и
[`check-infra.sh`](check-infra.md) подряд; аргументы — обоим скриптам.

## 🚀 Примеры

Проверить текущую папку:

```bash
/path/to/dl_utils/check.sh
```

Проверить конкретный проект:

```bash
/path/to/dl_utils/check.sh ~/my_project
```

Проверить отдельные файлы и папки из корня проекта:

```bash
cd ~/my_project
/path/to/dl_utils/check.sh src module.py docker/Dockerfile README.md
```

Включить автофиксы по правилам проекта:

```bash
cd ~/my_project
/path/to/dl_utils/check.sh -f -p .
```

`check.sh` — часть набора из трёх чекеров с единым стилем вызова. Общие
цели, режимы, флаги, тесты и коды возврата описаны в
[«Общих правилах чекеров»](check-common.md); здесь — только комбинирование
двух этапов.

## 🔧 Что происходит внутри

`check.sh` передаёт цели обоим подскриптам. Каждый берёт только свои типы
файлов:

- `.py`, `.ipynb` → `check-py.sh`;
- `Dockerfile`, `*.Dockerfile`, `docker-compose*.yml`,
  `docker-compose*.yaml`, `compose*.yml`, `compose*.yaml`, `*.sh`, `*.md` →
  `check-infra.sh`.

Этапы идут последовательно: сначала Python, затем инфраструктура. Падение
одного этапа не отменяет второй, но итоговый код будет `1`. Python-часть
выполняет [`check-py.sh`](check-py.md) (`pytest` с покрытием, `ruff`, `mypy`),
инфраструктурную — [`check-infra.sh`](check-infra.md) (Docker, shell и
Markdown).

## ⚠️ Ограничения

- `check.sh` не умеет запускать только один этап. Для этого вызывайте
  `check-py.sh` или `check-infra.sh` напрямую.
