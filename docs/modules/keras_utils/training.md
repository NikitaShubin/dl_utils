# 🎓 keras_utils: обучение

[← Индекс keras_utils](README.md)

Метрики для сегментации, работа с историей, колбеки для прогрева, тонкой
настройки и остановки по сигналу, дистилляция.

## 🚀 Примеры

В примерах функции принимают уже созданные `model`, `train_ds`, `val_ds`,
`test_ds` и `history` — Keras-совместимые модели, датасеты и историю обучения.

```python
# Добавить F-меру в метрики обучения
from keras_utils import MaxFscore

def compile_with_fscore(model):
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=[MaxFscore('F+TH', beta=1)],
    )
```

```python
# Включить прогрев скорости обучения
from keras_utils import Warmup

def fit_with_warmup(model, train_ds):
    model.fit(train_ds, epochs=10, callbacks=[Warmup(steps=1000)])
```

```python
# Сохранить историю и показать графики
from pathlib import Path

from matplotlib import pyplot as plt

from keras_utils import KerasHistory

def save_history(history, path='logs/hist.yaml'):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    kh = KerasHistory(history)
    kh.save(path)
    kh.show()
    plt.show()
```

```python
# Перейти к тонкой настройке после срабатывания EarlyStopping
from keras_utils import AutoFinetune

def fit_with_finetune(model, train_ds, val_ds):
    # Заморозить всё, кроме выходной свёртки и активации
    for layer in model.layers[:-2]:
        layer.trainable = False
    finetune = AutoFinetune(
        monitor='val_loss',
        patience=3,
        lr_on_finetune=1e-5,
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=50,
        callbacks=[finetune],
    )
```

```python
# Сохранить лучшие веса между вызовами fit
from keras_utils import EndToEndEarlyStopping

def fit_in_parts(model, train_ds, val_ds):
    stopper = EndToEndEarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
    )
    model.fit(train_ds, validation_data=val_ds, epochs=20,
              callbacks=[stopper])
    model.fit(train_ds, validation_data=val_ds, epochs=20,
              callbacks=[stopper])
```

```python
# Собрать дистиллятор по логитам учителя
from keras_utils import Distiller

def make_distiller(student, teacher):
    distiller = Distiller(student=student, teacher=teacher)
    distiller.compile(
        optimizer='adam',
        metrics=['accuracy'],
        student_loss_fn='sparse_categorical_crossentropy',
        distillation_loss_fn='kld',
        alpha=0.1,
        temperature=3,
    )
    return distiller
```

Модели описаны в разделе [«Модели»](models.md), загрузчик `inp`/`out` — в
[«Данные»](data.md).

## 📏 Метрики

### Измерить максимальную F-меру

`mode='F'` возвращает только максимальную F-меру, `'TH'` — оптимальный порог,
`'F+TH'` — оба значения в виде комплексного числа. Последний режим удобен для
анализа, но не для штатного `ModelCheckpoint`: Keras не умеет сравнивать
комплексные метрики.

### F-мера для любых размерностей

```python
from keras_utils import FBetaScore

def compile_with_fbeta(model):
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=[FBetaScore(beta=1.0, average='macro')],
    )
```

`FBetaScore` сначала выравнивает тензоры в вектор, поэтому работает с
`(N, H, W)` и `(N, H, W, C)`, в отличие от `keras.metrics.FBetaScore`.

`categorical_crossentropy` выбран потому, что [`SegDataLoader`](data.md) с
`num_classes` отдаёт one-hot маску. Если вы используете свой загрузчик с
целочисленными масками без one-hot, замените лосс на
`sparse_categorical_crossentropy`.

### Метрики на тестовой выборке

```python
from keras_utils import TestCallback

def fit_with_test(model, train_ds, val_ds, test_ds):
    test_cb = TestCallback(test_ds)
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        callbacks=[test_cb],
    )
```

В лог каждой эпохи добавляются `test_loss` и остальные метрики с префиксом
`test_`. Для KerasTuner используйте `TestCallback.prepare_model(model, test_ds)`
и `TestCallback()` без аргументов.

## 🎓 Обучение

### Переключить режим обучения

```python
from keras_utils import TrainingMode

def predict_without_training(model, x):
    # training_mode=True выставляет learning_phase=0 — режим инференса
    with TrainingMode(training_mode=True):
        return model(x)
```

Контекст подменяет `learning_phase`. Параметр `training_mode` инвертирован
относительно Keras: `True` выставляет `learning_phase=0` (инференс), `False` —
`1` (обучение). В Keras 3 `learning_phase` отсутствует — используйте
`training=False` в вызове модели.

### Тонкая настройка в два этапа

`AutoFinetune` не замораживает слои сам: перед `fit` заморозьте нужные слои.
После первой остановки он размораживает всю модель, перекомпилирует граф и
продолжает обучение с `lr_on_finetune`; `do_on_restart` вызывается при
переходе. Второй этап останавливается по обычным условиям `EarlyStopping`. На
первом этапе `stop_on_lr_less_than` не завершает обучение, а запускает
второй; окончательно он останавливает обучение только на втором этапе.
Пример есть в разделе [«Примеры»](#-примеры).

### Остановка без потери истории

`EndToEndEarlyStopping` сохраняет `best` и `best_weights` между вызовами
`fit`: родительский `on_train_begin` не сбрасывает уже найденные значения.
Обучение можно прерывать и продолжать частями, не теряя точку остановки.
Пример есть в разделе [«Примеры»](#-примеры).

### Завершить по сигналу

```python
from keras_utils import CarefulStopping

def fit_with_careful_stopping(model, train_ds):
    stopper = CarefulStopping()
    with stopper.context():
        model.fit(
            train_ds,
            epochs=100,
            callbacks=[stopper.get_callback('on_epoch_end')],
        )
```

`CarefulStopping` перехватывает `SIGTERM`, дожидается указанного события и
завершает обучение без трейсбека. Для `Ctrl+C` добавьте `signal.SIGINT` через
`DoOnKill`.

Прямое использование колбека:

```python
import signal

from keras_utils import DoOnKill

def fit_with_kill_handler(model, train_ds):
    callback = DoOnKill(
        stop_on='on_epoch_end',
        stop_signals=[signal.SIGTERM, signal.SIGINT],
    )
    model.fit(train_ds, epochs=100, callbacks=[callback])
```

### Перекомпилировать после разморозки

```python
from keras_utils import recompile_model

def unfreeze_and_recompile(model):
    model.trainable = True
    recompile_model(model, make_train_function=True)
```

Функция повторно применяет сохранённую конфигурацию компиляции. Это нужно
после изменения `trainable`, иначе Keras может продолжить использовать старый
граф обучения.

### Сохранить модель и получить маску

```python
from keras_utils import models

def save_and_predict(model, batch):
    model.save('unet.keras')
    loaded = models.load_model('unet.keras', compile=False)
    probabilities = loaded.predict(batch)
    return probabilities.argmax(axis=-1)
```

Для модели с `out_filters=1` порог применяется к единственному каналу:

```python
def binary_masks(model, batch):
    return (model.predict(batch)[..., 0] > 0.5).astype('uint8')
```

`.keras` — родной формат Keras 3; для старого `tf_keras` можно использовать
`.h5`. При загрузке без `compile=False` Keras попытается восстановить лосс и
метрики. Для инференса передайте `compile=False`.

## 💾 История

### Сохранить и показать историю

Общий пример есть в разделе [«Примеры»](#-примеры). Загрузить сохранённую
историю:

```python
from keras_utils import KerasHistory

kh = KerasHistory.load('logs/hist.yaml')
```

Загрузить историю из CSVLogger:

```python
from keras_utils import KerasHistory

kh = KerasHistory.from_csv('logs/history.csv')
```

`group()` собирает метрики в словарь `имя → {train, val, test}`, а `show()`
рисует графики и подсвечивает фоном изменение `lr`. `show()` создаёт фигуру,
но не вызывает `plt.show()`. В примере выше показ сделан отдельно. Для
перерисовки в конце каждой эпохи используйте
[`PlotHistory`](#рисовать-графики-по-ходу-обучения).

## 🎛️ Скорость обучения

### Прогрев скорости обучения

`Warmup` запоминает текущую скорость обучения как целевую на первом батче.
На первом батче счётчик становится равен 1, скорость — `target_lr / steps`.
Затем она линейно растёт до `target_lr` на `steps`-м батче. После `steps`
батчей колбек скорость не меняет. `restart()` сбрасывает счётчик и заново
запоминает текущую скорость как целевую. Пример есть в разделе
[«Примеры»](#-примеры).

## 📈 Графики

### Рисовать графики по ходу обучения

```python
from pathlib import Path

from keras_utils import PlotHistory

def fit_with_plot(model, train_ds):
    Path('logs').mkdir(exist_ok=True)
    model.fit(
        train_ds,
        epochs=50,
        callbacks=[PlotHistory('logs/hist.yaml', show=True)],
    )
```

Колбек сохраняет историю и перерисовывает графики в конце каждой эпохи. В
ноутбуке это очищает вывод ячейки.

### TensorBoard

```python
from keras_utils import TensorBoardContext

def fit_with_tensorboard(model, train_ds):
    with TensorBoardContext('logs/fit') as tb_callback:
        model.fit(train_ds, epochs=20, callbacks=[tb_callback])
```

При входе в контекст `TensorBoardContext` запускает TensorBoard и возвращает
колбек. При выходе он печатает команду для повторного запуска; сам сервис не
останавливается.

## 🎓 Дистилляция знаний

`Distiller` — модель Keras, внутри вызывающая студента. Учитель работает в
режиме инференса. Выходы обеих моделей должны быть логитами: `softmax` для
дистилляционного лосса применяется внутри.

## ⚠️ Ограничения

- `MaxFscore` наследует `keras.metrics.AUC` и рассчитан на бинарную
  сегментацию; для многоклассовой нужен отдельный экземпляр на класс.
- `KerasHistory.show()` только создаёт фигуру `matplotlib` и не вызывает
  `plt.show()`: покажите график явно или используйте `PlotHistory` с
  `show=True`.
- `Warmup` меняет `optimizer.learning_rate` как атрибут; в некоторых версиях
  Keras это не обновляет переменную оптимизатора.
- `DoOnKill` вешает обработчики сигналов только в главном потоке.
- `TensorBoardContext` с нестандартным `port` падает с `TypeError`: `run()`
  передаёт его в `run_service()`, который принимает только `log_dir`.
- `Distiller` применяет `softmax(..., axis=1)`, поэтому для NHWC-выходов
  дистилляционный лосс считается не по оси классов. Проверьте порядок осей
  или замените вычисление перед использованием на сегментации.
- `Distiller` требует, чтобы студент и учитель принимали одинаковый вход и
  выдавали логиты одинаковой размерности.
- `KerasHistory.save` приводит значения к `float` и падает с `TypeError` на
  комплексной метрике `MaxFscore('F+TH')`; сохраняйте `F` и `TH` отдельно.
