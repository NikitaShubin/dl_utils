# 💬 ollm_utils.py — Ollama и локальные LLM

Чат с моделями Ollama, классификация моделей по имени и автоматическая
настройка Jupyter AI и OpenCode на локальный сервер.

**Зависимости:** `requests`, `beautifulsoup4`, [`utils.py`](utils/README.md);
опционально `jupyter-ai` и бинарник `opencode`.

## 🚀 Примеры

Для первого примера нужен запущенный Ollama-сервер с моделью
`qwen2.5-coder:7b`; для остальных — сервер с любыми моделями.

```python
# Спросить модель на локальном сервере
from ollm_utils import Chat

chat = Chat(host='http://localhost:11434', model='qwen2.5-coder:7b')
print(chat('Объясни, что делает функция mpmap.'))
```

```python
# Разделить модели на диалоговые, эмбеддинговые и кодогенерирующие
from ollm_utils import hosts2chat_embd_cmpl_models

chat_models, embd_models, cmpl_models = hosts2chat_embd_cmpl_models(
    ['http://localhost:11434'],
)
print(list(chat_models))
print(list(embd_models))
print(list(cmpl_models))
```

```python
# Настроить Jupyter AI и OpenCode
from ollm_utils import set_jupyter_ai_settings, set_opencode_settings

print(set_jupyter_ai_settings())
print(set_opencode_settings())
```

Обе функции возвращают путь к записанному конфигу; пустая строка означает,
что интеграция не настроена: нет пакета или бинарника, а для Jupyter AI —
ещё и неподдерживаемая мажорная версия.

## 💬 Запросы

`Chat(host='', model='', temperature=0.0, timeout=300, seed=42)`. Без `host`
адрес берётся из `OLLAMA_HOST`: модуль читает переменную при импорте, поэтому
задайте её до импорта или передайте `host` явно. Без адреса
`Chat` бросает `ValueError`. Без `model` выбирается первая доступная
диалоговая или кодогенерирующая модель; если моделей нет, тоже
`ValueError`.

`Chat` хранит историю в `messages`, поэтому следующий вызов помнит
предыдущие реплики. `chat.reset()` очищает историю. При `temperature=0`
каждый вызов сначала делает прогрев модели, поэтому ответы приходят
медленнее.

Файлы передаются в `file`; `file2context` добавляет их содержимое к
сообщению с заголовками. Для одного файла можно передать строку или `Path`.
Замените пути в примере на существующие текстовые файлы проекта.

```python
from ollm_utils import Chat

chat = Chat(host='http://localhost:11434', model='qwen2.5-coder:7b')
answer = chat(
    'Найди ошибку в этом модуле.',
    file=['src/train.py', 'src/model.py'],
)
print(answer)
```

## 🏷️ Классификация моделей

`hosts2chat_embd_cmpl_models(hosts=None)` опрашивает `/api/tags` на каждом
сервере и возвращает три словаря вида `{имя модели: {'base_url': адрес}}`:
диалоговые, эмбеддинговые и кодогенерирующие модели. `hosts` — множество,
список или кортеж; без аргумента используется `OLLAMA_HOST`. Одинаковые
имена с разных серверов остаются за первым сервером.

`model_name2type(name)` определяет тип по тегам страницы
`https://ollama.com/library/<name>`, затем по эвристикам имени (`embed`,
`code`, `chat`); если тип не найден, возвращается `unknown`. Модели с типом
`unknown` в словари не попадают. `url2tags(url)` собирает теги со страницы
модели, а `host2models_info(host)` возвращает исходный список моделей
сервера.

Посмотреть модели сервера и классификацию одной из них:

```python
from ollm_utils import host2models_info, model_name2type, url2tags

model = host2models_info('http://localhost:11434')[0]['name']
print(model_name2type(model))
print(url2tags(f'https://ollama.com/library/{model.split(":")[0]}'))
```

## ⚙️ Настройка

### Настроить Jupyter AI

`set_jupyter_ai_settings(hosts=None)` определяет мажорную версию
`jupyter-ai` и вызывает `set_jupyter_ai_v2_settings` или
`set_jupyter_ai_v3_settings`. Версия 2 пишет конфиг по
`jupyter_ai.config_manager.DEFAULT_CONFIG_PATH`, версия 3 — в
`~/.jupyter/jupyter_ai_config.json`. Если пакет не установлен или его
мажорная версия не 2 и не 3, возвращается пустая строка. В конфиг попадают
модели с `temperature=0.0`; для версии 3 дополнительно задаётся `api_base`.

### Настроить OpenCode

`set_opencode_settings(hosts=None)` дополняет
`~/.config/opencode/opencode.jsonc`: создаёт провайдеры `ollama0`,
`ollama1`, ... с `baseURL` вида `<адрес>/v1` и отключает генерацию
заголовков (`agent.title`) и sharing сессий (`share`). Если бинарник
`opencode` не найден, возвращается пустая строка.

При запуске как скрипта модуль вызывает обе настройки. Так `docker/cmd.sh`
настраивает Jupyter AI и OpenCode при старте контейнера. Запустите модуль
напрямую:

```bash
# Настроить Jupyter AI и OpenCode по OLLAMA_HOST.
python ollm_utils.py
```

## 🔗 Адрес

`normalize_host(host)` добавляет схему `http://` и порт `11434`, если их
нет; пустая строка или `None` означают, что сервер не задан. Адрес без
порта получает `:11434` даже при `https://`.

```python
from ollm_utils import normalize_host

print(normalize_host('localhost'))  # http://localhost:11434
print(normalize_host('https://llm.example.com'))  # https://llm.example.com:11434
```

`DEFAULT_OLLAMA_HOST` — нормализованный `OLLAMA_HOST`, прочитанный при
импорте; его используют `Chat` и функции настройки по умолчанию.
`env_var_host` хранит имя переменной (`'OLLAMA_HOST'`).

## ⚠️ Ограничения

- `model_name2type` ходит на `ollama.com`; без сети тип определяется только
  по эвристикам имени и может быть `unknown`.
- `host2models_info`, `Chat` и функции настройки не перехватывают ошибки
  сети: `requests` бросает исключение, если сервер недоступен.
- `set_opencode_settings` меняет `agent.title` и `share` в конфиге OpenCode;
  остальные настройки сохраняются.
- `Chat` не поддерживает потоковый ответ и не ограничивает длину истории:
  долгий диалог может упереться в контекст модели.
- `file2context` читает файлы в UTF-8; файл в другой кодировке вызовет
  `UnicodeDecodeError`.
