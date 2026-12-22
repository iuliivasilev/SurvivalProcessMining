# Расширение библиотеки

Чтобы заменить часть библиотеки, наследуйте один базовый класс и реализуйте один-два метода.
Обучение, прогноз, генерация и метрики работают с вашим классом без изменений, а проверить его можно
функцией `survpm.testing.check_*`. Примеры ниже рабочие, их выполняет `tests/test_docs.py`.

```python
import numpy as np
import pandas as pd
import survpm

log = survpm.datasets.generate_ad_log(400, seed=1)
train, test = log.split(seed=1)
```

## 1. Своя модель времени ребра: `EdgeModel`

`durations` — дни в состоянии, `events = 1` — ушёл по этому ребру, `0` — цензура (наблюдение
оборвалось или сработало другое ребро).

```python
class ConstantRate(survpm.EdgeModel):
    exponential = True                         # тогда доступен точный MarkovForecaster

    def fit(self, durations, events, Z=None, **kw):
        self.lam = max(events.sum(), 1e-9) / durations.sum()     # MLE экспоненты с цензурой
        return self

    def survival(self, t, Z=None, **kw):
        n = 1 if Z is None else len(Z)
        return np.exp(-self.lam * np.outer(np.ones(n), t))

    def describe(self):                        # подпись ребра в summary() и на рисунке
        return f"my rate={self.lam:.3f}/day"

survpm.testing.check_edge_model(ConstantRate)          # таблица check, status, message
model = survpm.ProcessModel(transitions=ConstantRate).fit(train)
survpm.register_edge_model("const", ConstantRate)       # по желанию: доступ по имени
survpm.ProcessModel(transitions="const").fit(train).summary()
```

## 2. Своя модель переходов: `TransitionModel`

Нужна, если меняется вся схема выбора и времени. Самый короткий путь — наследовать готовую модель и
поменять одну часть:

```python
class WeibullReport(survpm.PerEdge):
    """Вейбулл на всех рёбрах; после обучения печатает форму каждого ребра."""
    def __init__(self):
        super().__init__("weibull")

    def fit(self, intervals, network, X=None):
        fitted = super().fit(intervals, network, X)
        fitted.shapes = {edge: m.describe() for edge, m in fitted.edges.items()}
        return fitted

custom = survpm.ProcessModel(transitions=WeibullReport()).fit(train)
custom.transitions.shapes
```

Модель с нуля: `fit`, `predict`, `log_likelihood`; форматы входов и выходов — в
`help(survpm.TransitionModel)`.

## 3. Свой алгоритм прогноза: `Forecaster`

Один метод `cumulative_incidence(X, times)`: вероятность дойти до каждого терминала за `t` дней от
«сейчас» для каждой строки X (`case_id, state, elapsed, time` и признаки). `survival`,
`expected_time` и метрики база выводит сама.

```python
class Deadline(survpm.Forecaster):
    """Наивный прогноз: объект завершается ровно через `days` дней от «сейчас»."""
    def __init__(self, model, days=10., **kw):
        super().__init__(model, **kw)
        self.days = days

    def cumulative_incidence(self, X, times, **kw):
        done = X.state.isin(self.terminals).to_numpy()
        return pd.DataFrame([dict(case_id=c, horizon=t, outcome=self.terminals[0],
                                  cdf=float(d or t >= self.days))
                             for c, d in zip(X.case_id, done) for t in times])

deadline = Deadline(model)
deadline.survival(test.select(test.case_ids[:2]), [5, 15])
deadline.evaluate(test, metrics=["ibs", "km_sup"])      # те же метрики, что у моделей survpm
```

## 4. Своя метрика: `Metric`

Базовый класс группы (`SurvivalMetric`, `LikelihoodMetric`, `PetriMetric`, `LogMetric`, …) задаёт,
что придёт в `compute`. У `SurvivalMetric` это прогноз (`S`, `times`, `at(h)`) и исходы теста
(`durations`, `events`).

```python
class MeanSurvival30(survpm.SurvivalMetric):
    name = "mean_survival_30"
    greater_is_better = None                   # у метрики нет направления «лучше»
    description = "Mean predicted S(30 days)"

    def compute(self, predictions, test, **context):
        return float(np.mean(predictions.at(30.)))

survpm.register_metric(MeanSurvival30())
model.evaluate(test, metrics=["mean_survival_30", "ibs"])
```

## 5. Свои признаки: `HistoryFeatures`

`history` — события объекта до входа в состояние включительно, будущее туда не попадает.

```python
class EventCount(survpm.HistoryFeatures):
    def at_entry(self, X, state, t, history):
        return dict(X, n_events=len(history))

survpm.testing.check_history_features(EventCount())
featured = survpm.ProcessModel(history_features=EventCount()).fit(train, features=["n_events"])
featured.feature_effects()                     # src, dst, feature, coef, time_ratio, effect
```

## 6. Своё правило выбора: `Selector`

`weights(X, steps)` возвращает вес каждого выхода; переход разыгрывается по этим весам.

```python
class FastSelector(survpm.Selector):
    """Чаще берёт шаг, который в среднем быстрее."""
    def weights(self, X, steps, **kw):
        return pd.DataFrame([dict(case_id=c, dst=d, weight=p / max(step.mean_time(j), 1e-9))
                             for c, step in zip(X.case_id, steps)
                             for j, (d, p) in enumerate(zip(step.dst, step.p))])

survpm.testing.check_selector(FastSelector())
survpm.ModelGenerator(model, FastSelector(), seed=1).generate(20, horizon=30)
```

## Что ещё можно заменить

| Хочу своё | Наследую | Метод |
|---|---|---|
| закон шага или заданную истину | `StepModel` | `predict(X)` |
| признаки к «сейчас» | `streamdata.StreamData` | `at(log)` |
| скрытое состояние | `dynamics.LatentModel` | `init(x, rng)` |
| замеры между событиями | `dynamics.MeasurementProcess` | `next_time(x, rng)`, `sample(x, rng)` |
| генератор | `LogGenerator` | `step(X, rng)` |
| цензуру | `Censoring` | `times(log, rng)` |
| разбиение train/test | `splitters.Splitter` | `split_ids(log)` |
| постановку задачи прогноза | `tasks.PredictionTask` | `points`, `targets`, `predict`, `score` |
| построение сети | `discovery.PetriBackend` | `discover(log)` |

Как эти классы связаны между собой: [базовые классы](../base_classes.md). Форматы входов и выходов —
в docstring каждого класса, например `help(survpm.StepModel)`.
