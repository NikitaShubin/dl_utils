# 🗜️ tfmot_utils.py — квантизация и прунинг

Quantization-aware training и прунинг через TensorFlow Model Optimization.
При импорте до `keras_utils` модуль переключает его на `tf_keras`.

**Зависимости:** `tensorflow-model-optimization`,
[`keras_utils.py`](keras_utils/README.md), `tensorflow`.

## 🚀 Примеры

```python
# Подготовить модель к quantization-aware training
from tfmot_utils import Quantize
from keras_utils import keras

model = keras.Sequential([
    keras.layers.Input((8, 8, 3)),
    keras.layers.Conv2D(4, 3, padding='same'),
])
model.compile(optimizer='adam', loss='mse')

quantized_model, prepared_model = Quantize()(model)
quantized_model.summary()
```

Нужен файл, сохранённый после обучения QAT-модели; замените путь своим.

```python
# Загрузить сохранённую QAT-модель
from tfmot_utils import Quantize

model = Quantize.load_model('models/qat_model.keras')
```

```python
# Включить прунинг и колбеки для TensorBoard
from tfmot_utils import get_pruning_callbacks, prune_low_magnitude
from keras_utils import keras

model = keras.Sequential([
    keras.layers.Input((8, 8, 3)),
    keras.layers.Conv2D(4, 3, padding='same'),
])
pruned_model = prune_low_magnitude(model)
pruned_model.compile(optimizer='adam', loss='mse')
callbacks = get_pruning_callbacks('logs/pruning')
```

## 🗜️ Квантизация

### Подготовить модель к квантизации

`Quantize()` — функтор: он клонирует модель, помечает слои, которые нельзя
квантизировать, и собирает QAT-модель. Возвращаются два объекта:

- `quantized_model` — модель с псевдоквантизацией для обучения;
- `prepared_model` — промежуточная модель с аннотациями слоёв.

Если исходная модель была скомпилирована, параметры компиляции переносятся
автоматически. Пример есть в разделе [«Примеры»](#-примеры).

### Загрузить сохранённую QAT-модель

При загрузке подключаются кастомные конфигурации квантизации, иначе Keras не
найдёт классы. Пример есть в разделе [«Примеры»](#-примеры).

## ✂️ Прунинг

`prune_low_magnitude` рекурсивно обходит модель и передаёт слои в
`tfmot.sparsity.keras.prune_low_magnitude`. Слои `Resizing` и `Rescaling`
пропускаются без изменений; остальные должны поддерживаться tfmot, иначе
возникнет ошибка. `unprune` — алиас `tfmot.sparsity.keras.strip_pruning`.

`get_pruning_callbacks` возвращает `UpdatePruningStep` и, если задан
`tensorboard_dir`, `PruningSummaries`. Колбеки обновляют маску прунинга и
пишут события в TensorBoard.

## ⚠️ Ограничения

- Модуль выставляет `KERAS_MODULE=tf_keras` при импорте. Если `keras_utils`
  уже импортирован, выбор Keras не изменится; импортируйте `tfmot_utils`
  раньше или не используйте этот модуль.
- `Quantize.apply_quantization` знает лишь несколько «безопасных» слоёв;
  новые слои могут потребовать собственной конфигурации.
- Прунинг и квантизация меняют структуру модели: после них нельзя загрузить
  исходные веса без обёрток.
- `test_aplications` не работает: при первой успешной квантизации
  `bb = quantize(bb)` получает кортеж, а следующая строка читает `bb.name` и
  падает с `AttributeError`.
