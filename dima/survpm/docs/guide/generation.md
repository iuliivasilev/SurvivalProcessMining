# Генерация и прогноз

## Генерация

```python
survpm.ModelGenerator(model, seed=1).generate(100, horizon=60)      # 100 новых трасс
survpm.ModelGenerator(model, seed=1).generate(test.cut(t))          # продолжить незавершённые трассы

res = survpm.ModelGenerator(model, seed=1).simulate(1000, censoring=survpm.RandomLoss(mean_days=30))
res.observed, res.complete, res.truth                               # после цензуры, до неё, скрытая истина
```

Результат `generate` — обычный `EventLog`. Почему трасса остановилась, видно в `observation.reason`:
пусто (терминал), `horizon`, `max_steps`, `dead_end`, `lost`.

**Проверка на синтетике.** Если истинная модель известна, `recovery` сравнивает с ней обученную:

```python
truth = survpm.datasets.ad_model()
observed = survpm.ModelGenerator(truth, seed=1).simulate(1000, censoring=survpm.RandomLoss(30)).observed
fitted = survpm.ProcessModel(transitions="auto").fit(observed)
survpm.recovery(fitted, truth, observed)                            # ошибки сети, вероятностей и времени
```

Смесь профилей — `MixtureGenerator`, скрытое состояние и замеры — `survpm.dynamics`, системы из
нескольких компонентов — `survpm.composite.CompositeProcess`.

## Правило выбора: `Selector`

Правило передаётся и генератору, и прогнозу.

| Правило | Какой переход берёт |
|---|---|
| `SampleSelector()` (по умолчанию) | случайно, по закону модели |
| `MostLikelySelector()` | самый вероятный |
| `BestSelector("D")`, `WorstSelector("D")` | с наибольшим или наименьшим шансом дойти до `D` |

У любого правила есть запреты:

```python
rule = survpm.SampleSelector(forbid=["C", ("B", "A")])              # состояние или ребро
model.forecaster(selector=rule).survival(test.starts(), [7, 30])
```

* `forbid_mode="renormalize"` (по умолчанию): вместо запрещённого шага сразу выбирается другой, время
  ожидания не меняется.
* `forbid_mode="remove"`: запрещённого выхода нет совсем, объект дольше ждёт остальных.

## Прогноз: `Forecaster`

```python
now = test.cut(t)                         # журнал на момент t; для прогноза от старта — test.starts()
f = model.forecaster()
f.survival(now, [1, 7, 30])               # P(ещё не завершён)
f.terminal_probs(now, [30])               # P(каждый исход)
f.expected_time(now, 30)                  # среднее время в процессе за 30 дней
```

Время считается в днях от `end` объекта. `model.forecaster()` сам выбирает способ расчёта:

| Модель | Прогноз | Точность |
|---|---|---|
| использует признаки истории | `SimulationForecaster` | доля путей, ошибка в колонке `se` |
| все рёбра экспоненциальные | `MarkovForecaster` | точно |
| остальные | `GridForecaster` | численно на сетке |

Markov и Grid считают признаки неизменными после «сейчас». `SimulationForecaster` пересчитывает
признаки истории на каждом шаге и умеет прогнозировать промежуточные состояния:

```python
survpm.SimulationForecaster(model, n_paths=200).visits(now, ["B", "C"], [7, 30])   # p_enter, expected_visits
```
