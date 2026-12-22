# Базовые классы survpm

_survpm 1.0.0._

Базовые классы задают только общий алгоритм: как берутся признаки, как выбирается переход, как
считается время. Вся математика — в реализациях: чтобы сделать свою модификацию, достаточно
переопределить один метод одного компонента.

```mermaid
flowchart LR
    SD["StreamData<br/>признаки к моменту"]
    PM["ProcessModel<br/>закон шага: predict"]
    SEL["Selector<br/>правило выбора"]
    LG["LogGenerator<br/>строит журнал"]
    FC["Forecaster<br/>вероятности исходов"]
    SD --> PM --> SEL --> LG
    SEL --> FC
    LG -. "только SimulationForecaster" .-> FC
```

- `StreamData` по журналу даёт таблицу X: где объект сейчас и какие у него признаки.
- `ProcessModel` по X говорит, куда и через сколько можно перейти.
- `Selector` задаёт правило выбора перехода: веса выходов.
- `LogGenerator` повторяет шаг и дописывает журнал.
- `Forecaster` считает вероятности исходов по тем же модели и правилу выбора.

## Где лежат классы

| Класс | Импорт |
| --- | --- |
| `EventLog`, `ProcessModel`, `EdgeModel`, `PerEdge`, `TransitionModel`, `StepModel`, `StepDistribution`, `ChoiceThenTimeModel`, `HistoryFeatures`, `Selector` и реализации, `Censoring`, `StudyEnd`, `RandomLoss`, `LogGenerator`, `ModelGenerator`, `MixtureGenerator`, `Forecaster`, `Markov/Grid/SimulationForecaster`, `Metric`, `CrossValidator` | `survpm` |
| `StreamData`, `DefaultStreamData` | `survpm.streamdata` |
| `ExponentialStep`, `CompetingStep`, `ChoiceThenTimeStep`, `SampledStep` | `survpm.steps` |
| `LatentModel`, `MarkovLatent`, `MeasurementProcess`, `PeriodicMeasurements` | `survpm.dynamics` |
| `CompositeProcess` | `survpm.composite` |
| `PredictionTask`, `NextEventTask`, `LandmarkTask`, `TimeToTerminalTask` | `survpm.tasks` |
| `Splitter`, `KFoldSplitter`, `GroupKFoldSplitter`, `LeaveOneGroupOut`, `TemporalSplitter` | `survpm.splitters` |
| `Evaluator` и группы, `compare_networks`, `evaluate_petri`, `evaluate_log` | `survpm.metrics` |
| `SimulationResult` | `survpm.experiment` |
| `check_*` — проверки своих реализаций | `survpm.testing` |

## Формат данных: EventLog

Один формат на входе и выходе всех компонентов: события `case_id, activity, timestamp`,
статические признаки `cases`, замеры `case_id, timestamp, feature, value` и таблица наблюдения
`observation` с обязательной колонкой `end` («объект наблюдали до»), `event` (1 — дошёл до исхода)
и `reason`. Момент «сейчас» для объекта — его `end`.

```python
log = survpm.read_log(path, "case_id", "activity", "timestamp")   # или EventLog.from_frame(df, mapping)
log = log.prepare({"starts": [...], "terminals": [...]})          # правила трассы, запоминаются в log.rules
train, test = log.split(seed=1)       # целыми объектами, доля незавершённых одинакова
log.cut(t)                            # события до t, end = t (t — дата или Series case_id → дата)
log.select(ids)                       # подмножество объектов
EventLog.start(n=1000, state="A")     # по одному стартовому событию на объект
log.censor(StudyEnd(days=90) + RandomLoss(mean_days=60))   # цензура поверх готового журнала
log.intervals()                       # интервалы ожидания: case_id, src, dst, duration, observed, enter
log.traces()                          # [(состояния, дни от старта)]
```

`read_log` / `from_frame` сами разделяют признаки: известные на первом событии и постоянные в
трассе — в `cases`, остальные — в замеры (так прогноз со старта не видит будущего). Числовое
время — с `time_unit` от `origin`.

`prepare(rules)`: `starts`, `terminals`, `repeats` (склейка повторов одного состояния),
`min_duration`. Трасса обрезается от первого старта до первого терминала; без старта —
выбрасывается, без терминала — цензурирована.

**На чём обучается модель — `log.intervals()`**: строка — один заход в состояние. Для ребра
s→d событие — `observed and dst == d`; остальные строки из s (другой выход или цензура)
цензурированы на `duration`. Так учитываются цензура и конкурирующие выходы.

**Таблица X**, которую видят модель, Selector и Forecaster, — одна строка на объект:

| case_id | state | elapsed | Age | CRP | history_visits |
| --- | --- | --- | --- | --- | --- |
| c42 | Admission | 1.0 | 70 | 120 | 1 |

`elapsed` — дни в текущем состоянии на момент `end`; остаток ожидания считается при условии, что
за `elapsed` выхода не было.

## Сценарий

```python
# 1. Данные
log = survpm.read_log(path, "case_id", "activity", "timestamp").prepare(
    {"starts": ["Registration"], "terminals": ["Discharge"]})
train, test = log.split(seed=1)

# 2. Модель
model = survpm.ProcessModel(transitions="weibull").fit(train, features=["Age", "CRP"])
model.summary()
X = survpm.streamdata.DefaultStreamData().at(test.cut(t))   # case_id, state, elapsed, признаки
model.predict(X)                                             # один шаг: куда и через сколько

# 3. Прогноз для объектов на момент t
now = test.cut(t)
model.forecaster().survival(now, [1, 7, 30])                 # способ выбирается сам
survpm.SimulationForecaster(model, n_paths=1000).terminal_probs(now, [1, 7, 30])
survpm.MarkovForecaster(exp_model, selector=survpm.BestSelector("Discharge")).survival(now, [30])

# 4. Генерация
survpm.ModelGenerator(model, seed=1).generate(1000)          # новые объекты в старте сети
survpm.ModelGenerator(model, selector=survpm.WorstSelector("Discharge")).generate(now)   # продолжение тех же объектов

# 5. Синтетический эксперимент с известной истиной
truth = survpm.datasets.ad_model()                           # ChoiceThenTimeModel
result = survpm.ModelGenerator(truth, seed=2).simulate(1000, censoring=survpm.RandomLoss(mean_days=60))
result.complete, result.observed, result.truth               # полные трассы, видимый журнал, скрытая истина
fitted = survpm.ProcessModel().fit(result.observed)
survpm.recovery(fitted, truth, result.observed)              # восстановлены ли сеть, p и время

# 6. Оценка
model.evaluate(test, ["ibs", "nll_per_interval"])
survpm.wide(survpm.compare({"a": m1, "b": m2}, test, ["ibs", "nll_per_interval"], train=train))
```

## Общий алгоритм генерации

Цикл записан в базовом `LogGenerator` и не меняется:

```python
while есть незавершённые объекты:
    X    = data.at(log)                    # StreamData: где объект и какие признаки
    step = model.predict(X)                # ProcessModel: куда и через сколько
    move = selector.select(X, step, rng)   # Selector: какой переход
    log  = log.append(move)                # новое событие, end += dt
```

Каждая строка — один компонент. Модификация меняет реализацию одной строки, а не цикл.

## StreamData: признаки к моменту

```python
class StreamData(ABC):
    @abstractmethod
    def at(self, log, **kw) -> pd.DataFrame: ...   # X на момент end каждого объекта
```

`DefaultStreamData` берёт последнее состояние, `elapsed`, последние замеры до `end` и признаки
истории. Одна и та же функция работает для реального журнала и внутри генерации. Своя динамика
признаков — своя реализация `at`.

## ProcessModel: закон шага

`ProcessModel` = **сеть** (какие переходы возможны) + **модель переходов** (через сколько и куда)
+ **признаки истории**. Это наследник `StepModel`: всё, что нужно генератору и прогнозу, —
`predict(X) -> StepDistribution` (выходы `dst`, `p_d`, `time_cdf`, `mean_time`, `sample`).

```mermaid
flowchart LR
    L["EventLog train"] --> F["ProcessModel.fit"]
    F --> N["network<br/>состояния, рёбра,<br/>starts / terminals"]
    F --> T["transitions = PerEdge<br/>edges[(s,d)] = EdgeModel"]
    F --> H["history_features"]
    N & T & H --> P["predict(X) → StepDistribution"]
```

```python
survpm.ProcessModel()                               # сеть по журналу, экспонента на всех рёбрах
survpm.ProcessModel(transitions="weibull")          # "exponential", "weibull", "lognormal", "gamma", "loglogistic", "auto"
survpm.ProcessModel(network=net, transitions=survpm.PerEdge(survpm.WeibullEdge(), {("A", "B"): survpm.LognormalEdge()}))
```

- `network=None` — сеть строится в `fit` по журналу (`discover`), старты и терминалы — из `log.rules`;
- `transitions` — строка, класс или объект `EdgeModel` (оборачивается в `PerEdge`) или своя `TransitionModel`;
- `"auto"` — на каждом ребре лучшее семейство по AIC;
- `history_features` — по умолчанию `DefaultHistoryFeatures` (`history_visits`, `history_elapsed_days`).

**Обучение** `fit(train, features=None, use_censoring=True, time_varying=False)` возвращает новую модель:
журнал режется на интервалы, для каждого берутся признаки на момент входа, затем каждое ребро
обучается с учётом цензуры и конкурирующих выходов. `use_censoring=False` — наивная оценка по
завершённым ожиданиям (для сравнения). `time_varying=True` — признаки меняются внутри ожидания.

| Метод | Что возвращает |
|---|---|
| `predict(X)` | закон шага для каждой строки X |
| `summary()` | ребро, модель ребра, `p`, `mean_days` |
| `edges_table(selector=None)`, `repeat_table()`, `feature_effects()` | рёбра с `rate` и счётчиками, при `selector` — с учётом правила и запретов; вероятность повтора состояния; эффекты признаков |
| `forecaster(**kw)` | `MarkovForecaster` для экспоненты, иначе `GridForecaster`; при признаках истории — `SimulationForecaster` |
| `evaluate(test, metrics)`, `nll(test)` | метрики (см. «Оценка качества»); NLL на test |
| `plot()`, `plot(selector=rule)`, `to_pm4py()`, `to_sdfa()` | граф; граф с удалёнными переходами; сеть Петри и стохастический автомат для PM4Py и Ebi |
| `save(path)`, `ProcessModel.load(path)`, `without_data()` | сохранение |

Заданная истина — `ChoiceThenTimeModel(edges)`: выход по `p`, время из `dist` (синтетика A–D,
`datasets.ad_model()`). У неё тот же `predict`, её сразу отдают генератору или прогнозу.

## EdgeModel: модель времени на ребре

Пользователь задаёт один класс, библиотека обучает копию на каждом ребре (`PerEdge`).

```python
class EdgeModel(ABC):
    @abstractmethod
    def fit(self, durations, events, Z=None, **kw): ...   # 1 = переход по этому ребру, 0 = цензура
    @abstractmethod
    def survival(self, t, Z=None, **kw): ...              # S(t | z): (строки Z) × len(t)
    def describe(self) -> str: ...                        # подпись ребра на графе и в summary
    # по умолчанию численно из survival: log_likelihood, sample, survival_at — переопределить, если есть формула
    exponential = False    # True — экспоненциальное ребро (MarkovForecaster, rate)
    discrete = False       # True — ступенчатая S(t) (KM, деревья)
    supports_entry = False # True — поддерживает time_varying (левое усечение)
```

Готовые: `ExponentialEdge`, `WeibullEdge`, `LognormalEdge`, `GammaEdge`, `LogLogisticEdge`,
`AutoEdge`; своя по имени — `register_edge_model("имя", Класс)`. Признаки кодирует один
кодировщик на всю модель, ребру приходит готовый массив `Z`.
`model.transitions.edges[(s, d)]` — обученная модель ребра.

Закон шага: если все рёбра экспоненциальные — `ExponentialStep` (точно); иначе `CompetingStep`:
S_s(t) = Π_d S_d(t), `p_d` и `time_cdf` — численно на сетке, розыгрыш — время каждого ребра
(при условии `elapsed`), побеждает минимум.

## Selector: правило выбора

```python
class Selector(ABC):
    def __init__(self, time="sample", forbid=(), forbid_mode="renormalize"): ...
    @abstractmethod
    def weights(self, X, steps, **kw) -> pd.DataFrame: ...   # case_id, dst, weight (сумма 1)
    def select(self, X, steps, rng, **kw): ...               # реализовано: dst по weights, время из step
```

| Selector | `weights` |
| --- | --- |
| `SampleSelector` (по умолчанию) | `p_d` из модели |
| `MostLikelySelector` | 1 у max `p_d` |
| `BestSelector(target)`, `WorstSelector(target)` | 1 у выхода с наибольшей (наименьшей) вероятностью исхода `target` |
| свой | любые веса |

`forbid=["Admission"]` — не входить в состояние, `forbid=[("Examination", "Admission")]` — не
идти по ребру; работает у любого правила. `forbid_mode="renormalize"` (по умолчанию): вместо
запрещённого выхода сразу выбирается другой, время ожидания не меняется. `forbid_mode="remove"`:
запрещённого выхода нет совсем, объект дольше ждёт остальных. Правило задаётся весами, поэтому один Selector работает
и в генерации, и во всех прогнозах. `weights` получает закон шага целиком (`p`, `time_cdf`,
`mean_time`), так что правило «по времени» пишется без изменения базы. Selector решает, **куда**
идти; **сколько** ждать — закон модели. Если правило не сводится к весам, можно переопределить
`select`: тогда оно работает в генерации и `SimulationForecaster`, но не в формульных прогнозах.

## LogGenerator: генерация журнала

```python
class LogGenerator(ABC):
    def __init__(self, data=None, seed=None, terminals=None, latent=None, measurements=None, **kw): ...
    @abstractmethod
    def step(self, X, rng, **kw) -> pd.DataFrame: ...     # case_id, dst, dt
    # реализовано в базовом классе
    def generate(self, log, max_steps=1000, horizon=None, **kw) -> EventLog: ...
    def simulate(self, log, censoring=None, seed=None, **kw) -> SimulationResult: ...
```

Базовый класс ведёт цикл до терминала, `max_steps` или `horizon`, даёт каждому объекту свой поток
случайных чисел по `case_id` и пишет причину остановки в `observation`.

- `generate(n)` — n новых объектов в старте сети; `generate(log)` — продолжение каждого объекта от его `end`.
- `simulate(...)` → `SimulationResult(complete, observed, truth, config)`: полные трассы, журнал после цензуры и скрытая истина, которая в журнал не попадает.
- `latent=LatentModel` — скрытое состояние объекта (в X и в truth); `measurements=MeasurementProcess` — когда и какие замеры появляются.

Реализации: `ModelGenerator(model, selector=SampleSelector(), data=None, seed=None)` —
`step = selector.select(X, model.predict(X), rng)`; `MixtureGenerator(models, weights)` — у
каждого объекта своя модель-профиль (номер профиля — в truth).

## Forecaster: прогноз

```latex
F_k(t) = P\left(T \le t,\ \text{исход} = k \mid \text{журнал до end}\right)
```

```python
class Forecaster(ABC):
    def __init__(self, model=None, selector=None, data=None, terminals=None, **kw): ...
    @abstractmethod
    def cumulative_incidence(self, X, times, **kw) -> pd.DataFrame: ...  # case_id, horizon, outcome, cdf
    # реализовано в базовом классе
    def terminal_probs(self, log, times): ...
    def survival(self, log, times): ...
    def hazard(self, log, times): ...
    def expected_time(self, log, horizon): ...
    def evaluate(self, test, metrics="survival", **kw): ...
```

Базовый класс получает `X = data.at(log)`, вызывает `cumulative_incidence`, проверяет ответ
(0 ≤ F_k ≤ 1, F_k не убывает, Σ F_k ≤ 1) и выводит остальное по тождествам конкурирующих рисков:

```latex
S(t) = 1 - \sum_k F_k(t), \qquad
h_k(a,b] = \frac{F_k(b) - F_k(a)}{S(a)\,(b-a)}, \qquad
\mathrm{RMST}(h) = \int_0^h S(t)\,dt
```

`times` — дни от `end` объекта; ответ — таблица, строка на объект и горизонт.

| Реализация | Метод | Когда |
| --- | --- | --- |
| `MarkovForecaster` | F_k(t) = [exp(Q t)]_{s,k} | точно для экспоненты при X, фиксированных после `end` |
| `GridForecaster` | уравнение марковского восстановления на сетке | любой закон шага, без случайности |
| `SimulationForecaster` | доля из n путей `ModelGenerator`, со стандартной ошибкой | признаки истории, latent, замеры; `visits()` — P(войти в состояние к t) |

## Оценка качества

Метрика получает готовый вход своей группы, а откуда он взялся (модель survpm, scikit-survival,
PM4Py) — решает слой оценки. Поэтому одни и те же метрики работают для любых источников.

```mermaid
flowchart LR
    M["ProcessModel / StepModel / Forecaster"] --> E["Evaluator<br/>(evaluate, compare, CrossValidator)"]
    X["готовые результаты:<br/>S(t) или риск, сеть Петри, журнал"] --> E
    E --> I["входы по группам<br/>survival, likelihood, petri, stochastic,<br/>log, next_event, structure, recovery"]
    I --> R["метрики из реестра и свои"]
    R --> T["таблица level, model, metric, value<br/>+ причины пропусков"]
```

```python
model.evaluate(test, ["ibs", "nll_per_interval"])                      # одна модель
survpm.compare({"a": m1, "b": m2}, test, metrics, train=train)         # несколько моделей
survpm.wide(table)                                                     # широкая таблица
survpm.evaluate_survival(S, test, times=t, case_ids=ids, train=train)  # чужие кривые S(t)
survpm.metrics.evaluate_petri((net, im, fm), test)                     # сеть Петри PM4Py
survpm.metrics.evaluate_log(synthetic, test)                           # два журнала
survpm.CrossValidator(k=5, models={...}).add_metrics("ibs", "nll").run(log)
survpm.available_metrics(), survpm.skipped(table)                      # список метрик; почему пропущена
```

- `Metric` — одна метрика: `compute(predictions, test, **context)`; свойства (`greater_is_better`,
  `requires_train`, `bounds`, `dependencies`) — атрибуты класса. Регистрация — `register_metric`.
  Каждой модели и фолду выдаётся своя копия (`clone()`).
- `Evaluator` — условия оценки для одного типа входа (`SurvivalEvaluator`, `PetriEvaluator`,
  `LogEvaluator`, `ModelEvaluator`, …): разбор `metrics`, проверки, пропуски с причиной.

## Остальные базовые классы

| Базовый класс | Обязательно | Зачем | Готовые реализации |
| --- | --- | --- | --- |
| `StepModel` | `predict(X)` | любой закон шага | `ProcessModel`, `ChoiceThenTimeModel` |
| `StepDistribution` | `time_cdf`, `sample_time` | ответ `predict` для строки X | `ExponentialStep`, `CompetingStep`, `ChoiceThenTimeStep`, `SampledStep` |
| `TransitionModel` | `fit`, `predict`, `log_likelihood` | обучаемая модель переходов внутри `ProcessModel` | `PerEdge`, `ExponentialTransitionModel`, `ChoiceThenTimeTransitions` |
| `HistoryFeatures` | `at_entry` (`transform_intervals` — по желанию, для скорости) | признаки истории трассы | `DefaultHistoryFeatures`, `StateCountFeatures`, `TransitionCountFeatures`, `InterEventFeatures`, `RFMFeatures`, `FeatureUnion` |
| `Censoring` | `times` | момент обрыва наблюдения | `StudyEnd`, `RandomLoss` (складываются через `+`) |
| `LatentModel` | `init` (`update`, `evolve` — по желанию) | скрытое состояние в генерации и прогнозе | `MarkovLatent` |
| `MeasurementProcess` | `next_time`, `sample` | когда и какие замеры появляются | `PeriodicMeasurements` |
| `PredictionTask` | `points`, `targets`, `predict`, `score` | задача прогноза: что, с какого момента, какой метрикой | `NextEventTask`, `LandmarkTask`, `TimeToTerminalTask` |
| `Splitter` | `split_ids` | разбиение по объектам для `CrossValidator(splitter=...)` | `KFoldSplitter`, `GroupKFoldSplitter`, `LeaveOneGroupOut`, `TemporalSplitter` |

`CompositeProcess(components, shared=..., capacity=..., stop=...)` — система из нескольких
компонентов (каждый — свой `StepModel`): на каждом шаге случается самое раннее событие среди
компонентов. `simulate` → `SimulationResult` с источником каждого события; `component_log` —
журнал одного компонента для обучения обычной `ProcessModel`.

Своя реализация проверяется функцией из `survpm.testing`: `check_edge_model`,
`check_transition_model`, `check_step_model`, `check_step_distribution`, `check_selector`,
`check_generator`, `check_forecaster`, `check_stream_data`, `check_history_features`,
`check_censoring`, `check_metric`. Форматы входов и выходов каждого класса — в его docstring, например
`help(survpm.TransitionModel)`.
