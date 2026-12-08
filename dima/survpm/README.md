# survpm

Процессы с правой цензурой по журналам событий: сеть состояний, время переходов,
генерация, прогноз и метрики качества. Ядро — numpy, pandas, scipy; PM4Py и graphviz
подключаются только для сети Петри, рисунков и метрик.

Модель: из каждого состояния по каждому исходящему ребру «тикают» свои часы — время ребра со
своей моделью (`EdgeModel`: экспонента, Вейбулл, логнормальное, гамма, лог-логистическое или своя);
объект уходит по ребру, чьи часы сработали первыми. Незавершённое ожидание (цензура) и уход по
другому ребру — цензурированные наблюдения для каждого ребра. У экспоненты `rate` — интенсивность
(1/день), `p = rate / sum(rate)`, среднее ожидание `1 / sum(rate)`.

```
ProcessModel ── network: какие рёбра есть (DFG по журналу или заданная)
             └─ transitions = PerEdge(edge="weibull")      ← одна модель на все рёбра
                    ├─ encoder: FeatureEncoder (общий для всех рёбер)
                    └─ edges: {(src, dst): EdgeModel}      ← обученная модель каждого ребра
```

Все выводы библиотеки (подписи рёбер, `repr`, таблицы, предупреждения и ошибки) — на английском.

## Установка

```bash
pip install -e .                 # ядро
pip install -e ".[pm4py]"        # + сеть Петри и рисунки (graphviz; на macOS ещё brew install graphviz)
pip install -e ".[metrics]"      # + метрики сети, журналов, IBS и кросс-валидация
pip install --ignore-requires-python log-distance-measures jellyfish pulp   # метрики журналов (CFLD, n-gram, EMD времени)
pip install matplotlib           # рисунки matplotlib
```

## Минимальный сценарий

```python
import survpm

rules = {"starts": ["Registration"], "terminals": ["Discharge"]}
log = survpm.datasets.load_sepsis_log("Sepsis Cases - Event Log_grouped.csv").prepare(rules)
train, test = log.split(seed=1)                       # целые объекты, равная доля цензуры

model = survpm.ProcessModel().fit(train)              # сеть = DFG по train, экспонента на рёбрах, с цензурой
model.edges_table()                                   # model (подпись), rate, p, mean_days по рёбрам
weibull = survpm.ProcessModel(transitions="weibull").fit(train)    # Вейбулл на каждом ребре

start = survpm.EventLog.start(1000, "Registration", "2025-01-01")    # 1000 новых объектов
synthetic = survpm.ModelGenerator(model, seed=1).generate(start, horizon=60)
survpm.compare_networks(model.network, survpm.discover(synthetic))   # восстановление сети
survpm.ProcessModel(model.network).fit(synthetic).edges_table()      # восстановление rate

case = test.case_ids[0]
t = test.events.loc[test.events.case_id == case, "timestamp"].iloc[1]
now = test.cut(t).select([case])                     # журнал на момент t: «сейчас» = end
survpm.MarkovForecaster(model).survival(now, [1, 7, 30])                       # точно, X фиксированы
survpm.SimulationForecaster(model, n_paths=1000, seed=1).survival(now, [1, 7, 30])   # Монте-Карло

model.default_forecaster().survival(now, [1, 7, 30])                # Markov для экспоненты, иначе Grid
survpm.MarkovForecaster(model, selector=survpm.SampleSelector(forbid=["Admission"])).survival(now, [7])

model.metrics(test)                                   # все метрики: level (survival/net/log), model, metric, value
model.plot()                                          # сеть: p и модель каждого ребра (graphviz)
model.plot("petri")                                   # сеть Петри с местом CENS (PM4Py)
model.save("sepsis.pkl"); survpm.ProcessModel.load("sepsis.pkl")
```

Полные примеры — `dima/sepsis_minimal.ipynb` (весь цикл и все метрики),
`dima/petri_net_time_estimation.ipynb` (синтетика с известной истиной),
`dima/petri_net_time_estimation_sepsis.ipynb` (Sepsis, признаки, повторы).

## Журнал: `EventLog`

Четыре таблицы: `events` (`case_id, activity, timestamp`), `cases` (статические признаки),
`measurements` (`case_id, timestamp, feature, value`), `observation` (`case_id, end, event, reason`).

| Действие | Вызов |
|---|---|
| CSV / DataFrame | `survpm.read_log(path, "case_id", "activity", "timestamp")`, `EventLog.from_frame(df, mapping)` |
| Правила трасс | `log.prepare({"starts": [...], "terminals": [...], "repeats": "simultaneous", "min_duration": 1/1440})` |
| Интервалы | `log.intervals()` — `case_id, src, dst, duration, observed, reason, enter` |
| Выборка объектов | `log.select(ids)`, `log.case_ids` |
| Разбиение | `log.split(seed=1, ratio=.8)`; без seed — первые объекты; `log.split("temporal", cutoff=...)` |
| Фолды | `log.folds(k=5, seed=2026)` — список `(train, test)`, доля цензуры в фолдах одинакова |
| Признаки на момент | `log.features_at(case_id, t)`, `DefaultStreamData().at(log.cut(t))`, `survpm.features.at_entry(intervals, log)` |
| Проверка журнала | `log.check()` — таблица `issue, n, share, examples, hint` |

Правила, заданные в `prepare`, сохраняются в `log.rules`. Начальные и терминальные состояния
дальше **не нужно повторять**: их берут `discover`, `DirectlyFollowsBackend`, `Pm4pyBackend`,
`Network.discover`, `ProcessModel()` без сети и `CrossValidator()`.
Явно заданные аргументы важнее правил; `survpm.process_bounds(log)` возвращает `(starts, terminals)`.

`repeats`: `"simultaneous"` (по умолчанию) склеивает одинаковые состояния в один момент,
поздний повтор остаётся петлёй `s → s`; `"collapse"` склеивает всю серию; `"keep"` — ничего.

`log.check()` перечисляет то, что стоит посмотреть до обучения: пропуски времени и активности
(`missing_timestamp`, `missing_activity`), одинаковые события в один момент (`duplicate_event`),
трассы без начального состояния (`no_start`), события после терминала (`after_terminal`),
завершённые трассы без терминала, нулевые ожидания (`zero_duration`) и цензуру в момент последнего
события (`censoring_at_last_event`). Пустая таблица — замечаний нет.

### Ограничение Sepsis: нет момента конца наблюдения

В журнале Sepsis нет даты выгрузки, поэтому незавершённая трасса цензурируется в момент своего
последнего события: `log.check()` показывает `censoring_at_last_event` у 268 из 268
цензурированных трасс (100%). Цензурированное ожидание в последнем состоянии тогда ≈ 0 дней и почти
ничего не добавляет к правдоподобию, так что модель с цензурой на Sepsis почти совпадает с наивной
(`use_censoring=False`). Учёт цензуры проверяется на синтетике (A–D, `RandomLoss` + `StudyEnd`),
где момент конца наблюдения известен. Если дата выгрузки журнала известна, её стоит передать как
`end` в `observation` (общий для всех незавершённых трасс).

### Ограничение: прогноз от старта с признаками-замерами

Прогноз «от регистрации» берёт признаки на момент регистрации. На Sepsis анализов там ещё нет, у всех
`CRP__missing` = 1 и т.п., а в обучении «анализа нет» на входе в следующие состояния — редкая группа быстро
уходящих пациентов. Модель переносит это ускорение на весь путь: S(7 дн) 0.17 вместо 0.37 по Каплану–Майеру,
`km_sup` ≈ 0.3–0.4, хотя NLL у неё лучшая. `SimulationForecaster` не помогает, потому что генератор не
порождает новых замеров. Для прогноза от старта берите статические признаки; замеры — для прогноза по ходу
процесса (`test.cut(t)`). Генерация замеров (своя `StreamData`) — следующий шаг.

## Структура: `Network` и discovery

```python
network = survpm.discover(train)                                    # DFG без внешних зависимостей
network = survpm.discover(train, survpm.Pm4pyBackend("dfg"))         # DFG PM4Py
network = survpm.Network.from_edges([("A", "B"), ("B", "D")], starts=["A"], terminals=["D"])
network.validate()                                                  # недостижимые, тупики
survpm.compare_networks(reference, estimated)                       # precision, recall, f1, missing, extra
```

## Модель: `ProcessModel`

```python
model = survpm.ProcessModel(network).fit(train)                     # или ProcessModel() — DFG по train
naive = survpm.ProcessModel(network).fit(train, use_censoring=False)
truth = survpm.ProcessModel(network, survpm.ExponentialTransitionModel(rates={("A", "B"): .3, ...}))

labs = ["CRP", "Leucocytes", "LacticAcid"]
featured = survpm.ProcessModel(network, survpm.ExponentialTransitionModel(log_features=labs)).fit(
    train, features=["Age", *labs, "history_visits", "history_elapsed_days"])
```

```python
model                                     # ProcessModel(states=…, edges=…, transitions=PerEdge(auto), features=[…], fitted)
model.summary()                           # по ребру: src, dst, family, model, n_completed, p, mean_days
model.feature_effects()                   # влияние признаков на время каждого ребра (ниже)
model.save("m.pkl", keep_data=False)      # без обучающих данных: 1.1 МБ → 6 КБ на Sepsis, прогноз тот же
```

**Предупреждения о признаках.** `model.predict(X)` предупреждает, если модель обучена без признаков,
а в `X` они есть («Model was fitted without features: columns [...] are ignored»), и если обучена с признаками,
а в `X` каких-то нет («Features [...] missing in X: training median used»). Генератор и прогноз вызывают `predict` без этой проверки.

**Влияние признаков.** `model.feature_effects()` — таблица `src, dst, family, feature, sd, coef,
time_ratio, effect`. `coef` — β для стандартизованного признака (+1 sd); `time_ratio` — во сколько
раз меняется время на ребре при +1 sd: у экспоненты `exp(−β)` (β — множитель интенсивности), у AFT-семейств
`exp(β)` (β — множитель масштаба). `effect`: `slower` (time_ratio > 1), `faster` (< 1), `none`. Знак
находит максимум правдоподобия: если при больших значениях признака объекты уходят по ребру раньше,
чем при малых, выгоднее β со знаком `faster`.

**Признаки, меняющиеся внутри состояния.** По умолчанию признаки берутся на входе в состояние.
`fit(train, features=..., time_varying=True)` режет каждое ожидание на куски по моментам новых
замеров (`features.split`): кусок до замера заканчивается цензурой, кусок после — с новыми
значениями. Для экспоненты это точная модель с кусочно-постоянной интенсивностью; для других
семейств — `NotImplementedError` (время в состоянии не сбрасывается в начале куска). Прогноз и
генерация тогда берут признаки на момент «сейчас» (`DefaultStreamData(at="now")`). На Sepsis эффект
мал: Examination — отдельное состояние, анализы приходят на входе в него, новых кусков 12 из 6002.

### Модель времени на рёбрах: `EdgeModel` и `PerEdge`

```python
survpm.ProcessModel(network, "weibull")                             # имя: exponential, weibull, lognormal, gamma, loglogistic
survpm.ProcessModel(network, survpm.PerEdge("weibull", overrides={("Admission", "Discharge"): "lognormal"}))
model.transitions.edges[("A", "B")]                                 # обученная модель ребра
model.transitions.describe("A", "B")                               # её подпись (на графе и в edges_table)
```

**Автоматический выбор семейства.** `transitions="auto"` обучает на каждом ребре все готовые
семейства (exponential, weibull, lognormal, gamma, loglogistic) и берёт лучшее по AIC
(`AutoEdge`). В `edges[(s, d)]` лежит сама выбранная модель, сравнение кандидатов — в
`model.transitions.selection` (`src, dst, family, k, loglik, aic, bic, chosen`):

```python
auto = survpm.ProcessModel(network, "auto").fit(train)
auto.transitions.selection.query("chosen")                          # какое семейство выбрано на каждом ребре
survpm.PerEdge(survpm.AutoEdge(candidates=["exponential", "weibull"], criterion="bic"))   # свой список и BIC
```

AIC = 2k − 2 log L (log L — правдоподобие с цензурой на заходах в s, k — число параметров). При
равенстве выигрывает кандидат, стоящий раньше в списке, поэтому у ребра без переходов остаётся
экспонента. На Sepsis (split seed=1) тестовый NLL на интервал: экспонента 0.955, Вейбулл 0.604,
auto 0.547; с признаками Вейбулл 0.240, auto 0.198. Обучение в 3–6 раз дольше (5 семейств на ребро).
Если auto выбрал хоть одно неэкспоненциальное ребро, прогноз — `GridForecaster`, а не точный Markov.

Проверки (ноутбуки `petri_net_time_estimation*.ipynb`):

* **Выбор семейства.** Синтетика, где истина — те же конкурирующие часы рёбер, на рёбрах Вейбулл k=2 и k=0.7,
  логнормальное, экспонента, гамма, лог-логистическое; цензура — потеря наблюдения. Доля верно выбранных
  семейств: 43% при 300 объектах, 73% при 1000, 87% при 3000. Путаются близкие формы (Вейбулл k<1 и гамма a<1,
  экспонента и Вейбулл/гамма с формой ≈ 1); при ошибке max|S_выбр − S_ист| на ребре ≈ 0.05 против 0.01–0.04.
* **Sepsis, 5 фолдов.** NLL на интервал: exponential 1.06 ± 0.10, weibull 0.64 ± 0.11, auto 0.57 ± 0.10;
  с признаками 0.45 / 0.38 / 0.36. По кривой «от регистрации до выписки» Каплан–Майер (`km_sup` 0.062) и Cox
  (0.056) лучше сетевых моделей (auto 0.147): они учатся прямо на это время.

Модель ребра s → d отвечает на один вопрос: через сколько объект ушёл бы из s в d, если бы других
выходов не было. Обучается по всем заходам в s: событие — уход в d, остальное (другой выход, цензура) —
цензура. Своя модель — три метода:

```python
class MyEdge(survpm.EdgeModel):
    def fit(self, durations, events, Z=None, **kw):   # дни в s; 1 — ушёл по ребру; Z — закодированные признаки
        self.rate = events.sum() / durations.sum()
        return self

    def survival(self, t, Z=None, **kw):               # S(t | z): массив (строки Z) × len(t)
        return np.exp(-self.rate * np.outer(np.ones(1 if Z is None else len(Z)), t))

    def describe(self):                                # подпись ребра
        return f"λ={self.rate:.3g}/day"

survpm.register_model("my", MyEdge)                    # теперь ProcessModel(network, "my")
```

`log_likelihood`, `sample` и `survival_at` по умолчанию считаются численно из `survival`; если есть
формула — переопределите. Признаки кодирует общий `FeatureEncoder`; ребру приходит готовый массив `Z`
(у экспоненты и параметрических моделей — масштаб `exp(β·z)`). Закон шага из рёбер (`model.predict`):
все рёбра экспоненциальные — `ExponentialStep` (точно, доступен `MarkovForecaster`); иначе —
`CompetingStep` (минимум времён рёбер на сетке; прогноз — `GridForecaster` или `SimulationForecaster`).

`fit` возвращает новый объект. С признаками оценивается регрессия логарифма интенсивности
по X на входе в состояние (L2 = `l2`). `FeatureEncoder`: медиана + индикатор пропуска, one-hot,
стандартизация по train; `clip=True` (по умолчанию) обрезает значения до диапазона train,
`log_features` — `log1p` для скошенных признаков. Признак, которого ещё нет у объекта
(анализ не делали), считается пропуском. История: `history_visits`, `history_elapsed_days`.

Реестр один: `survpm.register_model(name, cls)`. Имя модели ребра (`"weibull"`, `"auto"`, своё)
в `ProcessModel(network, name)` превращается в `PerEdge(name)`; `"exponential"` — в
`ExponentialTransitionModel`, `"per_edge"` — в `PerEdge()`. Прежние `register_edge_model` и
`register_transition_model` оставлены как синонимы.

## Генерация, применение, прогноз

Вход и выход всех компонентов — `EventLog` с колонкой `end` в `observation` («наблюдали до» —
момент «сейчас» объекта). Общий цикл генерации записан в базе и не меняется:

```python
X    = data.at(log)                       # StreamData: где объект и какие признаки
step = model.predict(X)                   # ProcessModel: куда и через сколько
move = selector.select(X, step, rng)      # Selector: какой переход
log  = log.append(move)                   # новое событие, end += dt
```

```python
start = survpm.EventLog.start(100, "A", "2025-01-01", X={"Age": 70})   # n новых объектов
same = train.starts(prefix="syn-")         # те же объекты с начала: первое событие каждого
now = test.cut(t)                          # журнал на момент t (только для проверки на истории)
X = survpm.DefaultStreamData().at(now)     # таблица: case_id, state, elapsed, time, признаки
model.predict(X)                           # закон шага для каждой строки (StepDistribution)
log = survpm.ModelGenerator(model, seed=1).generate(start, horizon=60)       # EventLog
log = log.censor(survpm.StudyEnd(days=90) + survpm.RandomLoss(mean_days=60))  # цензура поверх
log.traces()                               # [(состояния, дни от старта)] того же прогона
survpm.ModelGenerator(model, survpm.BestSelector("Discharge")).generate(now)  # продолжение по правилу
f = survpm.MarkovForecaster(model)         # или GridForecaster, SimulationForecaster
f.survival(now, [1, 7, 30]); f.terminal_probs(now, [30]); f.hazard(now, [1, 7]); f.expected_time(now, 30)
```

`times` — дни от `end` объекта. Ответ — таблица с колонкой `case_id` (по строке на объект и горизонт).

* **`StreamData`** — признаки к моменту «сейчас», один метод `at(log) -> X`. `DefaultStreamData`:
  последнее состояние, `elapsed` (дни в нём), статические признаки, последние замеры на входе,
  `history_visits`, `history_elapsed_days`. Своя динамика признаков — свой `at`; признаки, которые
  меняются при генерации, пишутся в журнал замерами.
* **`model.predict(X)`** — список `StepDistribution` по строкам X: `dst`, `p`, `sample(rng)`,
  `sample_time(j, rng)`, `mean_time(j)`, `time_cdf(t)`, `exit_cdf(t)`. Реализации: `ExponentialStep`
  (все рёбра экспоненциальные), `CompetingStep` (рёбра с любым законом), `ChoiceThenTimeStep` (`ChoiceThenTimeModel(edges)` — заданная истина,
  выход по `p`, время из `dist`), `SampledStep` (модель только с `next_transition`).
* **`Selector`** — правило выбора, один метод `weights(X, steps) -> case_id, dst, weight`; `select`
  (розыгрыш по весам, время из закона) — в базе. Готовые: `SampleSelector` (по закону, по умолчанию),
  `MostLikelySelector`, `BestSelector(target)`, `WorstSelector(target)` (по вероятности дойти до
  `target`, дальше — по закону). Selector принимают и генератор, и прогноз. Запреты есть у любого
  правила: `SampleSelector(forbid=["Admission", ("Examination", "Treatment")])` — состояние или ребро
  получает вес 0, остальные выходы нормируются (`forbid_mode="renormalize"`, по умолчанию): время до
  выхода из состояния не меняется, меняется только куда. `forbid_mode="remove"` убирает запрещённый
  выход как конкурирующий риск: его часы не тикают, объект ждёт дольше (у экспоненты Λ уменьшается
  на λ запрещённого ребра). Пример Sepsis (пациент из test, запрет Admission): S(30 дн) 0.006 →
  0.013, среднее время до выписки за 30 дней 5.8 → 6.8 дня.
* **`Censoring`** — `StudyEnd(days=...)` или `StudyEnd(date=...)` (общий конец исследования),
  `RandomLoss(mean_days)`, сумма правил `a + b`; свой — метод `times(log, rng)`.

### Свой генератор: `LogGenerator`

```python
class Coin(survpm.LogGenerator):
    terminals = {"Done"}

    def step(self, X, rng, **kw):              # по строке на объект: case_id, dst, dt (+ reason)
        return pd.DataFrame(dict(case_id=X.case_id,
                                 dst=["Done" if r.random() < .5 else "Start" for r in rng],
                                 dt=[r.exponential(1.) for r in rng]))

log = Coin(seed=1).generate(survpm.EventLog.start(200, "Start"), horizon=30)
```

`rng` — поток случайных чисел каждой строки (по `case_id`, результат не зависит от порядка объектов).
`dst=None, dt=inf` — выхода нет (`dead_end`); `dst=None, dt, reason="lost"` — обрыв наблюдения.
`generate(log, max_steps=1000, horizon=None)`: причины остановки в `observation.reason` — `""`
(терминал), `horizon`, `max_steps`, `dead_end`, `lost`. Готовый — `ModelGenerator(model, selector, data, seed)`.

### Свой прогноз: `Forecaster`

Один обязательный метод `cumulative_incidence(X, times)`: F_k(t) = P(T ≤ t, исход = k | журнал до end),
таблица `horizon, outcome, cdf` (+ `case_id`, если строк несколько). База строит X (`data.at(log)`),
проверяет ответ (0 ≤ F_k ≤ 1, не убывает, Σ_k F_k ≤ 1) и выводит `survival` (S = 1 − Σ F_k),
`terminal_probs`, `hazard` ((F_k(b) − F_k(a)) / S(a) / (b − a)), `expected_time` (∫₀ʰ S dt).

```python
class AlwaysExp(survpm.Forecaster):
    def cumulative_incidence(self, X, times, **kw):
        return pd.DataFrame(dict(horizon=times, outcome="D", cdf=1 - np.exp(-.5 * np.asarray(times))))

AlwaysExp(terminals=["D"]).survival(test.cut(t), [1, 7, 30])
```

| Реализация | Метод | Точность |
|---|---|---|
| `MarkovForecaster(model, selector)` | F_k(t) = [exp(Q t)]_{s,k}, Q = Λ·w | точно для экспоненциального закона при X, фиксированных после end |
| `GridForecaster(model, selector, n_grid)` | уравнение марковского восстановления на сетке, любой закон с `time_cdf` | O(h²) |
| `SimulationForecaster(model, n_paths, seed, selector)` | доля из n путей `ModelGenerator` (признаки пересчитываются на каждом шаге) | колонка `se` = √(F(1−F)/n) |

### Прежний интерфейс

Удалён 26.11: `ObjectStream`, `Simulator`, `Router`, `FeatureUpdater`, вызовы с `as_of` и движок на
объектах `Case` (модули `legacy_generation`, `legacy_forecasting`) лежат в `dima/archive/`. Замена:
`ObjectStream.start(n, s, t)` → `EventLog.start(n, s, t)`, `ObjectStream.from_log(log)` → `log.starts()`,
`Simulator(model).run(stream)` → `ModelGenerator(model).generate(log)`,
`Router(model).run(log, case_id, as_of)` → `ModelGenerator(model).generate(log.cut(as_of).select([case_id]))`,
`Forecaster(model).survival(log, as_of, times)` → `SimulationForecaster(model).survival(log.cut(as_of), times)`
(или `MarkovForecaster`), `updater` → своя реализация `StreamData.at`.

Удалены 02.12 (лежат в `dima/archive/survpm_2026-12-02_before_edgemodels`): `CensoredStateNet` и его
модули (`model`, `legacy`, `curves`, `estimation`, `distributions`, `covariates`, `engine`, `_truth`),
`picker`/`MinTimePicker`, `ProcessModel.legacy()`, метрики уровней `level1`…`level4`, `long_format`,
`datasets.generate_ad`/`ad_generator`/`load_sepsis`, `read_csv`. Замена: `CensoredStateNet(...).fit(raw)` →
`ProcessModel().fit(log.prepare(rules))` (другие семейства — `ProcessModel(transitions="weibull")`);
`net.survival(t, method="grid")`, `state_curves`, `residual_survival` → `GridForecaster(model)` от строки
`X = {state, elapsed}`; `net.repeat_table()` → `model.repeat_table()`; `evaluate(..., "level3")` → группы
`survival`/`net`/`log`; `generate_ad(...)` → `datasets.generate_ad_log(n, seed)` (истина —
`datasets.ad_model()`, числа синтетики A–D изменились).

## Метрики

Три группы, у каждой свой класс с `compute(model, test) → {имя: значение}`; одна точка входа
`evaluate` (или `model.metrics(test)`) и один формат — длинная таблица `level, model, metric, value`:

```python
model.metrics(test)                                   # все группы
model.metrics(test, "survival")                       # одна группа
survpm.evaluate(model, test, ["nll", "km_sup"])       # отдельные метрики ("nll" — три метрики NLL)
survpm.evaluate(model, test, "log", synthetic=train)  # своя «синтетика»: здесь train как базовая линия
survpm.compare({"exp": model, "weibull": weibull}, test, "survival")
survpm.metrics.wide(table)                            # строки level, metric; колонки — модели
survpm.SurvivalMetrics(["km_sup"]).compute(model, test)   # класс напрямую
survpm.available_metrics()                            # список имён по группам
survpm.register_metric("median_days", func)           # своя метрика (model, test) → число, dict или таблица
```

| Группа | Класс | Метрики | Зависимости |
|---|---|---|---|
| `survival` | `SurvivalMetrics` | `unseen_share`, `nll_per_interval`, `nll_per_trace`; `km_sup`, `km_l1_days` (|S̄ модели − KM теста|); `logrank_statistic`, `logrank_p` (O против E = Σ H_i(T_i)); `ibs` | ядро; IBS — scikit-survival |
| `net` | `NetMetrics` | `fitness_token`, `precision_token`, `generalization`, `simplicity`; `entropic_relevance`, `uemsc` | PM4Py; Ebi |
| `log` | `LogMetrics` | `emd` (языки трасс), `cfld`, `ngram_3`, `cycle_time_emd`, `absolute_event_emd`, `edge_ks`, `temporal_deviation_share` | POT, jellyfish; log-distance-measures; PM4Py |

* **survival**: прогноз «от старта» каждой тестовой трассы (`forecaster=`, по умолчанию
  `model.default_forecaster()`), сравнение с её исходом и цензурой. NLL: трассы с неизвестным
  переходом исключаются, их доля — `unseen_share`.
* **net**: сеть состояний модели (`model.to_pm4py()`) или готовая тройка `(net, im, fm)`;
  цензурированная трасса — префикс. ER и uEMSC — по автомату модели (`model.to_sdfa`).
* **log**: синтетика «как test» (`metrics.simulate_like`): те же объекты стартуют в те же моменты,
  генерируются моделью, у цензурированных в test наблюдение обрывается в тот же момент.

**Сравнение с внешними моделями.** Каждая группа принимает и свой объект, а не только `ProcessModel`:

```python
from survpm.metrics import (survival_curves, survival_metrics, km_curves, cox_curves, rsf_curves,
                            net_metrics, log_metrics)
grid = np.linspace(0, 60, 200)
curves = {"survpm": survival_curves(model, test, grid),          # case_id, horizon, survival
          "KM": km_curves(train, test, grid),
          "Cox": cox_curves(train, test, ["Age", "CRP"], grid)}  # scikit-survival; rsf_curves — лес
pd.concat([survival_metrics(c, test, train, label=k) for k, c in curves.items()])
net_metrics(pm4py.discover_petri_net_inductive(...), test, label="Inductive Miner")   # (net, im, fm)
log_metrics(synthetic, test, label="чужой генератор")                                  # EventLog
```

Кривые — S(t) от первого события каждой трассы теста; `survival_metrics` считает KM, log-rank и IBS
(NLL — только у модели, `model.nll(test)`).

Кросс-валидация (по умолчанию naive против censor-aware; для метрик сети ещё Inductive Miner):

```python
from survpm.metrics import CrossValidator, summarize
cv = CrossValidator(k=5).add_metrics("all").run(log)     # fold, level, model, metric, value
summarize(cv)                                            # среднее и std по фолдам
CrossValidator(models={"exp": survpm.ProcessModel(), "weibull": survpm.ProcessModel(transitions="weibull")})
```

## Рисунки

```python
viz = survpm.GraphvizVisualizer()
viz.plot_dfg(train)            # DFG: число переходов и посещений
viz.plot_network(model)        # сеть: p и модель каждого ребра, в узлах — среднее ожидание (= model.plot())
viz.plot_petri(model)          # сеть Петри с местом CENS (= model.plot("petri"))
viz.plot_censoring(train)      # наблюдаемые доли выходов и цензуры
network.plot()                 # matplotlib, состояния по слоям от начального
survpm.MatplotlibVisualizer().plot_edge_curves(model, ("A", "B"))   # P(выход B, ожидание ≤ t)
```

## Точки расширения

| Что меняется | Реализуйте | Пример |
|---|---|---|
| Структура процесса | `PetriBackend.discover(log) → Network` | `DirectlyFollowsBackend`, `Pm4pyBackend` |
| Время перехода по ребру | подкласс `EdgeModel` (`fit`, `survival`, `describe`) | `ExponentialEdge`, `WeibullEdge`, …, `AutoEdge` (выбор по AIC); `register_model(name, cls)` |
| Модель переходов целиком | `TransitionModel` (`fit`, `predict`, `log_likelihood`) | `PerEdge`, `ExponentialTransitionModel`; `register_model(name, factory)` |
| Признаки из истории | `HistoryFeatures` (`fit`, `transform`, `at_entry`) | `DefaultHistoryFeatures` |
| Признаки к моменту «сейчас» | подкласс `StreamData` (`at`) | `DefaultStreamData` |
| Закон шага | `predict(X) → [StepDistribution]` у модели переходов | `ExponentialStep`, `ChoiceThenTimeModel` |
| Правило выбора перехода | подкласс `Selector` (`weights`) | `SampleSelector`, `MostLikelySelector`, `BestSelector`, `WorstSelector`; `forbid`, `forbid_mode` |
| Генерация журнала | подкласс `LogGenerator` (`step`) | `ModelGenerator` |
| Цензура | подкласс `Censoring` (`times`) | `StudyEnd`, `RandomLoss` |
| Прогноз | подкласс `Forecaster` (`cumulative_incidence`) | `MarkovForecaster`, `GridForecaster`, `SimulationForecaster` |
| Метрика | `(model, test) → число, dict или таблица metric/value` | `register_metric` |
| Группа метрик | подкласс `MetricGroup` (`level`, `names`, `compute`) | `SurvivalMetrics`, `NetMetrics`, `LogMetrics`; `register_group` |
| Рисунок | `Visualizer` | `GraphvizVisualizer`, `MatplotlibVisualizer` |

## Устройство

| Модуль | Содержимое |
|---|---|
| `eventlog` | `EventLog`, `process_bounds` |
| `features` | чтение журналов, признаки на моменты (`values_at`, `at_entry`, `split`) |
| `log` | подготовка трасс и интервалы на уровне таблиц |
| `network`, `discovery` | `Network`, `discover`, `DirectlyFollowsBackend` |
| `models` | `EdgeModel` и готовые рёбра (`edges`), `PerEdge`, `ExponentialTransitionModel` (`transitions`), `HistoryFeatures` |
| `encoding` | `FeatureEncoder` |
| `process` | `ProcessModel` |
| `streamdata` | `StreamData`, `DefaultStreamData` |
| `steps` | `StepDistribution`, `ExponentialStep`, `CompetingStep`, `ChoiceThenTimeStep`, `SampledStep`, `ChoiceThenTimeModel` |
| `selection` | `Selector`, `SampleSelector`, `MostLikelySelector`, `BestSelector`, `WorstSelector` |
| `censoring` | `Censoring`, `StudyEnd`, `RandomLoss` |
| `generation` | `LogGenerator`, `ModelGenerator` |
| `forecasting` | `Forecaster`, `MarkovForecaster`, `GridForecaster`, `SimulationForecaster` |
| `metrics` | `SurvivalMetrics`, `NetMetrics`, `LogMetrics`, `evaluate`, `compare`, `CrossValidator` |
| `viz` | `GraphvizVisualizer`, `MatplotlibVisualizer`, `state_graph` |
| `adapters` | PM4Py (сеть Петри, DFG), Ebi (SDFA) — по требованию |
| `datasets` | Sepsis (`load_sepsis_log`), синтетика A–D (`generate_ad_log`, `ad_model`) |

Ядро не импортирует PM4Py (AGPL v3), поэтому лицензию библиотеки можно выбрать свободно.
Архитектура — `docs/base_classes.md`; прежнее описание `CensoredStateNet` — `docs/legacy.md` (только история).

## Тесты

```bash
pip install -e ".[test]" && pytest tests
```
