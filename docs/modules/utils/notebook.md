# 📓 utils: ноутбуки, тайминг и повторные попытки

[← Индекс utils](README.md)

Контексты для замеров и подписей в Jupyter, звуковое уведомление, отложенная
инициализация и декоратор `Retry`.

## 🚀 Примеры

```python
import time
from utils import AnnotateIt, TimeIt

# Подписать и замерить длинную операцию
with AnnotateIt('Подготовка...', 'Готово.'), TimeIt('подготовку') as timer:
    time.sleep(0.1)

print(timer())
```

```python
from utils import Beep

# Просигналить после любой операции
with Beep():
    sum(range(1_000_000))
```

## ⏱️ Тайминг

### Замерить время

```python
import time
from utils import TimeIt

with TimeIt('загрузку модели') as timer:
    time.sleep(0.1)

print(timer())  # время в секундах
```

Если заголовок не нужен, создавайте `TimeIt()` без аргумента — контекст всё
равно сохранит время в `timer.time_spent`.

### Подписать начало и конец

```python
import time
from utils import AnnotateIt

with AnnotateIt('Обработка кадров...', 'Кадры обработаны.'):
    time.sleep(0.1)
```

`AnnotateIt` печатает первую строку перед блоком и заменяет её второй после
завершения. Используйте его в долгих ноутбуках. Если передан только начальный
текст, `AnnotateIt` дополняет его символами песочных часов и галочки.

## 🔔 Уведомления

### Звук по завершении

```python
import time
from utils import Beep

with Beep(60, 300):
    time.sleep(0.1)
```

Аргументы — пороги в секундах: если операция шла меньше 60 секунд, звука не
будет; от 60 до 300 (не включая 300) — один гудок; 300 и больше — два. Без
аргументов звук издаётся при любой длительности. Требуется пакет
`jupyter_beeper`; вне Jupyter или без пакета контекст печатает предупреждение
и не издаёт звук.

## ⏳ Отложенная инициализация

### Создать отложенный объект

```python
from dataclasses import make_dataclass
from utils import DelayedInit


def create(cls, device):
    return cls(device)


Model = make_dataclass('Model', ['device'])
Model.create = classmethod(create)

model = DelayedInit(Model, init_method='create', kwargs={'device': 'cpu'})
# Экземпляр Model ещё не создан.

print(model.device)  # cpu
```

`DelayedInit` вызывает `init_method` (по умолчанию `__init__`) и подменяет
обёртку готовым экземпляром. Для `__init__` экземпляр создаётся обычным
вызовом класса; другой метод должен сам возвращать экземпляр, поэтому для
фабрики подходит classmethod, как в примере.
Дополнительно можно передать `args_func` и `kwargs_func` — функции, которые
вычислят аргументы в момент инициализации.

## ♻️ Повтор

### Повторить операцию при ошибке

```python
from utils import Retry

attempts = 0


@Retry(max_attempts=3, exception=ConnectionError, sleep_s=0)
def download():
    global attempts
    attempts += 1
    if attempts < 2:
        raise ConnectionError('нет сети')
    return 'готово'


print(download())  # готово
```

`exception` может быть типом, экземпляром исключения, строкой с текстом ошибки
или коллекцией таких значений. Строка сравнивается с текстом ошибки целиком.
`sleep_s` задаёт паузу между попытками, `backoff` — множитель её роста (не
более 5 секунд). Когда попытки исчерпаны, декоратор печатает сообщение и
пробрасывает первое уникальное перехваченное исключение; если уникальных
исключений несколько, бросается `ExceptionGroup` с ними.

## ⚠️ Ограничения

- `TimeIt` использует `time.time()`, а не монотонные часы; в бенчмарках
  используйте `time.perf_counter()`.
- `Beep` работает только в Jupyter и только при установленном
  `jupyter_beeper`; в остальных случаях он лишь печатает предупреждение.
- `DelayedInit` подменяет класс экземпляра при первом обращении; не
  используйте его для объектов, которые проверяются через `isinstance` до
  инициализации.
- `Retry` повторяет только те исключения, которые перечислены в `exception`;
  остальные пробрасываются сразу.
