# Базовые классы survpm: StreamData, ProcessModel, Selector, LogGenerator, Forecaster

Базовые классы задают только общий алгоритм: как берутся признаки, как выбирается переход, как считается время. Этот алгоритм не меняется. Вся математика живёт в реализациях, и чтобы сделать свою модификацию, достаточно переопределить один метод одного компонента.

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

## Формат данных

Один формат на входе и на выходе всех компонентов — `EventLog`: события, замеры признаков и таблица наблюдения с обязательной колонкой `end` («объект наблюдали до»). Момент «сейчас» для объекта — его `end`, отдельные параметры `as_of`, `case_id`, `cases`, `censoring` не нужны.

```python
log.cut(t)                          # события до t, end = t (t — дата или Series case_id → дата)
EventLog.start(n=1000, state="A")   # по одному стартовому событию на объект
log.censor(StudyEnd(days=90) + RandomLoss(mean_days=60))   # цензура поверх готового журнала
log.traces()                        # [(состояния, дни от старта)]
```

> **28.11: какие данные нужны для обучения.** Одна широкая таблица, строка — событие: `case_id, activity, timestamp` и, если нужны, колонки признаков. `EventLog.from_frame(df, mapping)` (или `read_log(path, ...)`) сам разделяет признаки: постоянные в трассе идут в `cases`, меняющиеся — в замеры `case_id, timestamp, feature, value`. Затем `log.prepare(rules)`.
>
> **`rules`** — словарь правил трассы: `starts`, `terminals`, `repeats` (как склеивать повторы одного состояния), `min_duration`. `prepare` обрезает трассу от первого старта до первого терминала (без старта — трасса выбрасывается, без терминала — цензура), склеивает повторы и запоминает правила в `log.rules`. Дальше их берут `discover`, `ProcessModel().fit`, метрики. `synthetic.prepare(log.rules)` применяет к синтетике те же правила, чтобы сравнивать одинаково подготовленные трассы.
>
> **Интервалы `log.intervals()` (`iv`)** — то, на чём на самом деле обучается модель переходов: строка — один заход в состояние.
>
> | case_id | src | dst | duration | observed | enter |
> | --- | --- | --- | --- | --- | --- |
> | c42 | Admission | Discharge | 3.2 | True | … |
> | c43 | Admission | None | 1.5 | False | … |
>
> Для ребра s→d событие — `observed and dst == d`; все остальные строки из s (другой выход или цензура) цензурированы на `duration`. Так учитываются цензура и конкурирующие выходы.

Таблица X, которую видят модель, Selector и Forecaster, — одна строка на объект:

| case_id | state | elapsed | Age | CRP | history_visits |
| --- | --- | --- | --- | --- | --- |
| c42 | Admission | 1.0 | 70 | 120 | 1 |

`elapsed` — дни в текущем состоянии на момент `end`. Для экспоненциального закона не влияет, для остальных остаток ожидания считается при условии, что за `elapsed` выхода не было.

## Сценарий использования

```python
# 1. Данные
log = EventLog.read("sepsis.csv").prepare(starts=["Registration"], terminals=["Release A", "Release B"])
train, test = log.split(seed=1)

# 2. Модель: обучение по train с учётом цензуры
model = ProcessModel().fit(train, features=["Age", "CRP", "history_visits"])
X = DefaultStreamData().at(test.cut(t))    # таблица: case_id, state, elapsed, признаки; cut — только для проверки на истории
model.predict(X)                           # один шаг для каждой строки: куда и через сколько

# 3. Генерация журнала
gen = ModelGenerator(model, seed=1)        # selector=SampleSelector(), data=StreamData() по умолчанию
synthetic = gen.generate(EventLog.start(n=1000, state="Registration")).censor(StudyEnd(days=90))
paths = synthetic.traces()                 # трассы того же прогона

# 4. Прогноз для реальных пациентов на момент t
now = test.cut(t)
MarkovForecaster(model).terminal_probs(now, times=[1, 7, 30])            # F_k(t) формулой
SimulationForecaster(model, n_paths=1000).survival(now, times=[1, 7, 30])  # Монте-Карло, с se
MarkovForecaster(model, selector=BestSelector(target="Release A")).terminal_probs(now, times=[30])  # если всегда выбирать лучший переход

# 5. Сценарии продолжения тех же пациентов
ModelGenerator(model, selector=BestSelector(target="Release A")).generate(now)
ModelGenerator(model, selector=WorstSelector(target="Release A")).generate(now)

# 6. Проверка на синтетике с известной истиной
truth = ChoiceThenTimeModel(AD_EDGES)      # заданный закон шага
data = ModelGenerator(truth, seed=2).generate(EventLog.start(n=1000, state="A")) \
                                    .censor(RandomLoss(mean_days=60) + StudyEnd(days=90))
compare(ProcessModel().fit(data), truth, data)   # метрики: восстановили ли истину (план)
```

Прогноз и продолжение получают один и тот же вход `test.cut(t)`.

## Общий алгоритм

Цикл генерации записан в базовом `LogGenerator` и не меняется:

```python
while есть незавершённые объекты:
    X    = data.at(log)                    # StreamData: где объект и какие признаки
    step = model.predict(X)                # ProcessModel: куда и через сколько
    move = selector.select(X, step, rng)   # Selector: какой переход
    log  = log.append(move)                # новое событие, end += dt
```

Каждая строка — ровно один компонент. Модификация меняет реализацию одной строки, а не цикл.

## StreamData: признаки к моменту

```python
class StreamData(ABC):
    @abstractmethod
    def at(self, log, **kw) -> pd.DataFrame: ...   # X на момент end каждого объекта
```

`DefaultStreamData` берёт последнее состояние, `elapsed`, последние замеры до `end` и признаки истории (`history_visits`, `history_elapsed_days`). Одна и та же функция работает для реального журнала и внутри генерации. Своя динамика признаков (например, CRP падает после антибиотиков) — своя реализация `at`.

## ProcessModel: закон шага

```python
model.predict(X, **kw) -> StepDistribution
```

Для каждой строки X: выходы `dst`, вероятности `p_d`, распределение времени ожидания при условии `elapsed`, интенсивности `hazard_d(t)`, `sample(rng)`. Реализации:

- `PerEdge(edge)` — на каждом ребре своя модель времени (`EdgeModel`), конкурирующие времена, обучается по журналу;
- `ExponentialTransitionModel` — `PerEdge` с экспонентой на всех рёбрах (модель по умолчанию);
- `ChoiceThenTimeModel(edges)` — заданная истина: выход по `p`, время из `dist` (синтетика A–D, `datasets.ad_model()`).

> **28.11: что хранится сейчас.** `ExponentialTransitionModel` хранит словарь `rates[(s, d)]`, коэффициенты регрессии по признакам и энкодер признаков; `ProcessModel` — ещё копию обучающего журнала (`train_log`) и интервалов. Вероятности p_d и среднее время не хранятся: `edges_table()` и рисунок графа считают их из rates (p = rate/Σrate, mean = 1/Σrate). Все рёбра обучаются одним классом сразу.
>
> **Решили:** хранить на каждом ребре саму обученную модель (`edges[(s, d)]`), а подпись ребра на графе брать из её `describe()`. Пользователь задаёт один класс модели ребра для всех переходов — см. раздел «Модели рёбер: EdgeModel и PerEdge».
>
> **Сделано 02.12:** `model.transitions.edges[(s, d)]` — обученная модель ребра; `edges_table()` (колонка `model`) и граф берут подпись из `describe()`, а `p` и `mean_days` — из закона шага «среднего» объекта (признаки = 0). `CensoredStateNet` удалён.

### ProcessModel целиком: из чего состоит и что умеет (добавлено 02.12)

`ProcessModel` = **сеть** (какие переходы возможны) + **модель переходов** (через сколько и куда) + **признаки истории**.

```mermaid
flowchart LR
    L["EventLog train<br/>(после prepare)"] --> F["ProcessModel.fit"]
    F --> N["network<br/>DFG: состояния, рёбра,<br/>starts / terminals"]
    F --> T["transitions = PerEdge<br/>edges[(s,d)] = EdgeModel"]
    F --> H["history_features<br/>history_visits, history_elapsed_days"]
    N & T & H --> P["predict(X) → StepDistribution"]
```

**Создание.**

```python
ProcessModel()                                    # сеть по журналу, экспонента на всех рёбрах
ProcessModel(transitions="weibull")               # Вейбулл на всех рёбрах
ProcessModel(network=net, transitions=PerEdge(WeibullEdge(), {("A", "B"): LognormalEdge()}))
```

- `network=None` — сеть строится в `fit` как DFG по журналу (`discover`), старты и терминалы берутся из `log.rules`;
- `transitions` — строка (`"exponential"`, `"weibull"`, `"lognormal"`, `"gamma"`, `"loglogistic"`), класс или объект `EdgeModel` (оборачивается в `PerEdge`), или своя модель переходов с `fit / predict / log_likelihood`;
- `history_features` — признаки истории (по умолчанию `DefaultHistoryFeatures`).
- заданная истина (`ChoiceThenTimeModel`, `datasets.ad_model()`) не обучается и не оборачивается в `ProcessModel`: у неё тот же `predict`, её сразу отдают генератору или прогнозисту.

**Обучение.** `model.fit(train, features=[...], use_censoring=True)` возвращает **новую** модель (исходная не меняется):

1. журнал готовится по правилам сети и режется на интервалы ожидания: `(case, state, вход, длительность, куда ушёл или цензура)`;
2. для каждого интервала берутся признаки **на момент входа** в состояние (`features`; последний замер не позже входа + признаки истории);
3. `transitions.fit(intervals, network, X)` обучает модель каждого ребра `(s, d)`: ожидание, ушедшее в `d`, — событие, ушедшее в другое место или цензурированное, — цензура для этого ребра (конкурирующие риски);
4. `use_censoring=False` — наивная оценка только по завершённым ожиданиям (для сравнения).

После `fit` модель хранит: `network`, `transitions` (с `edges[(s, d)]`), `history_features`, `feature_columns`, копию обучающего журнала `train_log` и его интервалы `training_intervals`.

**Что умеет обученная модель.**

| Метод | Что возвращает |
|---|---|
| `predict(X)` | закон шага для каждой строки X (`state`, `elapsed`, признаки): выходы, `p_d`, время, `sample` |
| `edges_table()` | рёбра: модель (`describe()`), число переходов и заходов, `p`, среднее время |
| `repeat_table()` | вероятность повтора состояния, ожидаемое число заходов |
| `nll(test)` | отрицательный лог-правдоподобие на test (на интервал и на трассу, доля трасс с невиданными рёбрами) |
| `metrics(test)` | все метрики: `SurvivalMetrics`, `NetMetrics`, `LogMetrics` |
| `default_forecaster()` | `MarkovForecaster`, если все рёбра экспоненциальные, иначе `GridForecaster` |
| `plot()` | граф с подписями рёбер (`p` и `describe()`) |
| `to_pm4py()`, `to_sdfa()` | сеть Петри / стохастический автомат для метрик PM4Py и Ebi |
| `save(path)`, `ProcessModel.load(path)` | сохранение и загрузка |

**Кто вызывает `predict`.** `ModelGenerator` (генерация журнала) и прогнозисты (`Markov/Grid/SimulationForecaster`) спрашивают у модели только закон шага; как он получен (экспонента, Вейбулл или заданная истина) — им не важно. Поэтому новая модель времени на рёбрах — это новый `EdgeModel`, а генерация и прогноз не меняются.

## Selector: правило выбора

```python
class Selector(ABC):
    @abstractmethod
    def weights(self, X, step, **kw) -> pd.DataFrame: ...   # case_id, dst, weight (сумма 1)

    # реализовано в базовом классе
    def select(self, X, step, rng, **kw): ...   # dst по weights, время из step для этого dst
```

| Selector | `weights` |
| --- | --- |
| `SampleSelector` (по умолчанию) | p\_d из модели |
| `MostLikelySelector` | 1 у max p\_d |
| `BestSelector`, `WorstSelector` | 1 у выхода с наибольшей (наименьшей) вероятностью исхода по прогнозу на шаг вперёд |
| свой | любые веса, например 0 у запрещённого перехода |

Правило выбора задаётся только весами, поэтому один Selector работает и в генерации (`select`), и в прогнозе (`weights`). Время берётся из закона модели; `SampleSelector(time="mean")` берёт среднее вместо розыгрыша. Если правило не сводится к весам, можно переопределить `select`: тогда оно работает в генерации и `SimulationForecaster`, но не в формульных прогнозах.

> **28.11: запрещённые переходы.** Добавить в базовый `Selector` параметр `forbid`: после `weights` запрещённым выходам ставится вес 0, остальные нормируются. Работает с любым правилом, в генерации и во всех Forecaster.
>
> **Сделано 02.12:** `SampleSelector(forbid=["Admission"])` — не входить в состояние, `forbid=[("Examination", "Admission")]` — не идти по ребру; есть у всех правил (`MostLikelySelector`, `BestSelector`, `WorstSelector`, свои).
>
> ```python
> SampleSelector(forbid=["Admission"])                     # не входить в состояние
> SampleSelector(forbid=[("Examination", "Admission")])    # запрет одного ребра
> BestSelector("Discharge", forbid=["Admission"])
> ```
>
> Сейчас то же делает свой класс (`NoAdmission` в `sepsis_minimal.ipynb`): переопределён только `weights`. С `forbid` он станет одной строкой.
>
> **28.11: правило по времени.** `weights(X, steps)` получает закон шага целиком: не только `p`, но и `time_cdf`, `mean_time`, `sample_time`. Поэтому правило «выбирать по времени» пишется без изменения базы:
>
> ```python
> class FastestSelector(Selector):            # вес 1 у выхода с наименьшим средним временем
>     def weights(self, X, steps, **kw):
>         rows = [(c, s.dst[j], 1.) for c, s in zip(X.case_id, steps)
>                 for j in [min(range(len(s.dst)), key=s.mean_time)]]
>         return pd.DataFrame(rows, columns=["case_id", "dst", "weight"])
> ```
>
> Граница: Selector решает, **куда** идти; **сколько** ждать — закон модели. Сценарий «лечение на 2 дня короче» — изменение закона, его делаем обёрткой модели (например, `ScaledTime(model, {"Treatment": 0.5})`), а не Selector: иначе формульные прогнозы его не увидят.
>
> Исправлено 27.11: свой Selector на основе `SampleSelector` с переопределённым `weights` в генерации игнорировал веса (работал только в формульном прогнозе).

## LogGenerator: генерация журнала

```python
class LogGenerator(ABC):
    def __init__(self, data=None, seed=None, **kw): ...   # data: StreamData, по умолчанию DefaultStreamData

    # обязательно
    @abstractmethod
    def step(self, X, rng, **kw) -> pd.DataFrame: ...     # case_id, dst, dt

    # реализовано в базовом классе
    def generate(self, log, max_steps=1000, horizon=None, **kw) -> EventLog: ...   # продолжает каждый объект от его end
```

Базовый класс ведёт общий цикл до терминала или `max_steps`, даёт каждому объекту свой поток случайных чисел по `case_id` и пишет причину остановки в таблицу наблюдения (`end, event, reason`). Трассы и журнал — один прогон: `log.traces()`.

Основная реализация — `ModelGenerator(model, selector=SampleSelector(), data=None, seed=None)`: `step = selector.select(X, model.predict(X), rng)`. Синтетика — тот же `ModelGenerator` с `ChoiceThenTimeModel`. Продолжение реального объекта — `generate(log.cut(t))`. Цензура не зависит от процесса и накладывается на готовый журнал через `log.censor(...)`.

## Forecaster: прогноз

```latex
F_k(t) = P\left(T \le t,\ \text{исход} = k \mid \text{журнал до end}\right)
```

```python
class Forecaster(ABC):
    def __init__(self, model, selector=None, data=None, **kw): ...   # selector: SampleSelector по умолчанию

    # обязательно
    @abstractmethod
    def cumulative_incidence(self, X, times, **kw) -> pd.DataFrame: ...  # case_id, horizon, outcome, cdf

    # реализовано в базовом классе
    def terminal_probs(self, log, times, **kw): ...
    def survival(self, log, times, **kw): ...
    def hazard(self, log, times, **kw): ...
    def expected_time(self, log, horizon, **kw): ...
```

Базовый класс получает `X = data.at(log)`, вызывает `cumulative_incidence`, проверяет ответ (0 ≤ F\_k ≤ 1, F\_k не убывает, Σ\_k F\_k ≤ 1) и выводит остальное по тождествам конкурирующих рисков:

```latex
S(t) = 1 - \sum_k F_k(t), \qquad
h_k(a,b] = \frac{F_k(b) - F_k(a)}{S(a)\,(b-a)}, \qquad
\mathrm{RMST}(h) = \int_0^h S(t)\,dt
```

Все методы возвращают таблицу: одна строка на объект и горизонт. `times` — дни от `end` объекта.

| Реализация | Метод | Что использует | Точность |
| --- | --- | --- | --- |
| `MarkovForecaster` | F\_k(t) = [exp(Q t)]\_{s,k}, строка Q = Λ·w\_d | `predict`, `weights` | точно для экспоненциального закона при X, фиксированных после end |
| `GridForecaster` | уравнение марковского восстановления на сетке | `predict`, `weights` | O(h²) |
| `SimulationForecaster` | доля из n путей `ModelGenerator` | `predict`, `select`, `StreamData` на каждом шаге | стандартная ошибка √(F(1−F)/n) |

> **28.11:** с моделями рёбер (`PerEdge`) работают `GridForecaster` (ему нужна только `time_cdf`) и `SimulationForecaster`; `MarkovForecaster` остаётся только для экспоненциального закона.

## Модели рёбер: EdgeModel и PerEdge (обсуждено 28.11, сделано 02.12)

Цель — чтобы простой пользователь задавал **один класс** модели времени перехода, а библиотека сама обучала его на каждом ребре с учётом цензуры и конкурирующих выходов.

```mermaid
flowchart LR
    IV["интервалы iv<br/>src, dst, duration, observed"]
    PE["PerEdge(EdgeModel)<br/>копия на каждое ребро"]
    E1["edges[(s, d)]<br/>fit / survival / describe"]
    ST["CompetingStep<br/>predict"]
    G["граф: подпись = describe()"]
    IV --> PE --> E1 --> ST
    E1 --> G
```

Что пишет пользователь — три метода:

```python
class EdgeModel(ABC):
    @abstractmethod
    def fit(self, durations, events, Z=None, **kw): ...   # длительности, 1 = переход по этому ребру, 0 = цензура
    @abstractmethod
    def survival(self, t, Z=None, **kw): ...              # S(t | z): массив (строки Z) × len(t)
    def describe(self) -> str: ...                        # подпись ребра, например "Weibull k=1.30, медиана 4.2 дн"
    # по умолчанию численно из survival: log_likelihood, sample(rng, Z, elapsed), survival_at — переопределить, если есть формула
```

Как пользоваться:

```python
model = ProcessModel(transitions="weibull").fit(train)                       # готовое семейство строкой
model = ProcessModel(transitions=PerEdge(WeibullEdge())).fit(train)          # один класс на все рёбра
model = ProcessModel(transitions=PerEdge(WeibullEdge(), {("A", "B"): LognormalEdge()})).fit(train)  # исключения
model.transitions.edges[("Admission", "Discharge")]    # сама обученная модель ребра
model.plot()                                           # на рёбрах — describe()
```

Что делает библиотека:

| Шаг | Как |
| --- | --- |
| `fit` | для каждого ребра s→d: `copy(edge_model).fit(iv[src == s].duration, observed & dst == d, X)` |
| `predict` | `CompetingStep`: S_s(t) = Π_d S_d(t); p_d и `time_cdf` — численно на сетке; розыгрыш — у каждого ребра своё время (обращением S_d при условии `elapsed`), побеждает минимум |
| граф | подпись ребра — `edges[(s, d)].describe()` |

Что работает с `PerEdge`: генерация, `SimulationForecaster`, `GridForecaster`, NLL, граф, все метрики. `MarkovForecaster` — только для экспоненты (`model.default_forecaster()` выбирает сам). `ExponentialTransitionModel` остаётся моделью по умолчанию и стала частным случаем (`PerEdge("exponential")` даёт те же числа). Готовые библиотеки (lifelines, scikit-survival) подключаются тонким адаптером, например `LifelinesEdge(WeibullAFTFitter())`.

**Как сделано (02.12).** Готовые модели: `ExponentialEdge` (λ(z) = λ₀·exp(β·z)), `WeibullEdge`, `LognormalEdge`, `GammaEdge`, `LogLogisticEdge` (масштаб exp(b₀ + β·z), общая форма, MLE с цензурой). Признаки кодирует один `FeatureEncoder` на всю модель; ребру приходит готовый массив `Z`. Своя модель по имени — `register_edge_model("имя", Класс)`. Закон шага: если все рёбра экспоненциальные — `ExponentialStep` (точно); иначе — `CompetingStep`: H_d(t) условно на `elapsed`, S = exp(−Σ H_d), падение S в каждой ячейке сетки делится между рёбрами пропорционально приросту H_d; розыгрыш точный (время каждого ребра, минимум).

## Метрики: evaluate (обсуждено 28.11, сделано 02.12)

До 02.12 `evaluate(model, log, "all")` смешивал всё: NLL считал через модель переходов, уровни 1–4 — через прежний `CensoredStateNet` (модель превращалась в сеть Петри, синтетика генерировалась внутри). Поэтому метрики уровней 1–3 были только у экспоненциальной модели без признаков.

Решили разделить по тому, **что** сравнивается: каждый класс принимает только свой объект.

```mermaid
flowchart LR
    M["ProcessModel"]
    F["Forecaster"] --> SM["SurvivalMetrics<br/>nll, km_sup, ibs, logrank"]
    N["сеть Петри"] --> NM["NetMetrics<br/>fitness, precision, generalization,<br/>simplicity, ER, uEMSC"]
    L["синтетический журнал"] --> LM["LogMetrics<br/>cfld, ngram, emd, cycle_time_emd,<br/>edge_ks, temporal profile"]
    M --> F
    M --> N
    M --> L
```

Как сделано (у каждого класса `compute(model, test, ...) → {имя: значение}`, имена — `metrics=[...]`):

```python
SurvivalMetrics().compute(model, test, forecaster=F)     # прогноз выживаемости против test (F по умолчанию — model.default_forecaster())
NetMetrics().compute((net, im, fm), test)                # любая сеть: наша (model), Inductive Miner, ...
LogMetrics().compute(model, test, synthetic=syn)         # журнал из любого генератора против test (по умолчанию — генерация «как test»)

model.metrics(test)                                      # короткий путь: все группы, длинная таблица
survpm.evaluate(model, test, ["survival", "emd"])        # группы и отдельные метрики
CrossValidator(k=5, models={...}).add_metrics("all").run(log)   # fold, level, model, metric, value
```

Формат ответа прежний: `level, model, metric, value`; `level` — `survival`, `net`, `log` (свои — `custom`). Плюсы: любая модель, которая даёт прогноз, сеть или журнал, получает свои метрики; метрики больше не зависят от `CensoredStateNet`; `train` не нужен (модель помнит `train_log`).

## Статус

- Сделано 25.11 (survpm 0.3.0): `EventLog.cut`, `EventLog.start`, `log.censor` (`StudyEnd`, `RandomLoss`), `log.traces`; `StreamData`, `DefaultStreamData`; `model.predict(X)` и `StepDistribution` (`ExponentialStep`, `ChoiceThenTimeStep`, `SampledStep`), `ChoiceThenTimeModel`; `Selector` с `weights` (`SampleSelector`, `MostLikelySelector`, `BestSelector`, `WorstSelector`); `LogGenerator.step`/`generate(log)`, `ModelGenerator`; `Forecaster` на журнале и X с `selector`: `MarkovForecaster`, `GridForecaster`, `SimulationForecaster`.
- Сделано 26.11: все ноутбуки переведены на новый интерфейс; прежний движок (`ObjectStream`, `Simulator`, `Router`, `FeatureUpdater`, вызовы с `as_of`, модули `legacy_generation`, `legacy_forecasting`) удалён из survpm и лежит в `archive/survpm_legacy_interfaces_2026-11-26`. Добавлен `log.starts(prefix)` — те же объекты с начала (замена `ObjectStream.from_log`).
- Сделано 27.11: в `sepsis_minimal.ipynb` раздел «Сценарии» (Selector в прогнозе и генерации); исправлен свой Selector на основе `SampleSelector` в генерации.
- Сделано 02.12 (survpm 0.4.0), по плану 28.11: `forbid` в Selector; `EdgeModel` + `PerEdge` + `CompetingStep`, `describe()` на графе и в `edges_table`; `SurvivalMetrics`, `NetMetrics`, `LogMetrics`, `model.metrics(test)`, новый `CrossValidator` (длинная таблица, свои модели); `StudyEnd(date=...)`. Удалены `CensoredStateNet` и его модули, `ProcessModel.legacy()`, `picker`, уровни `level1`…`level4`, `long_format`, `datasets.generate_ad` (синтетика A–D теперь `generate_ad_log` через `ChoiceThenTimeModel` + `ModelGenerator`; числа изменились). Прежний код — `archive/survpm_2026-12-02_before_edgemodels`.
- Осталось из плана: `compare(fitted, truth, data)` — сравнение обученной модели с истиной (сейчас есть `compare_networks` для структуры).
