# survpm

Модели процессов по журналам событий с **незавершёнными (цензурированными) трассами**: сеть
состояний, время переходов, прогноз до завершения, генерация журналов и оценка качества.
Ядро зависит только от numpy, pandas и scipy.

## Идея

Объект (пациент, заявка, станок) переходит между состояниями. Из состояния `s` по каждому
исходящему ребру `s → d` «тикают» свои часы `T_d` со своим законом (экспонента, Вейбулл, …);
объект уходит по ребру, чьи часы сработали первыми (конкурирующие риски). Если наблюдение оборвалось
через `c` дней, известно только `T_d > c` для **всех** рёбер — это правое цензурирование. Вклад
одного ожидания в правдоподобие:

```
уход по ребру d через t дней:   f_d(t) · Π_{e≠d} S_e(t)
ожидание оборвано через c дней:          Π_e    S_e(c)
```

У экспоненты оценка интенсивности — `λ_d = (число уходов по d) / (суммарное время в s, включая
незавершённые ожидания)`. Если выбросить незавершённые ожидания, знаменатель уменьшается и
интенсивности завышаются: процесс кажется быстрее, чем он есть.

## Установка

```bash
pip install -e .                 # ядро: обучение, прогноз, генерация, основные метрики
pip install -e ".[pm4py]"        # + сеть Петри и рисунки Graphviz
pip install -e ".[metrics]"      # + метрики сети Петри и журналов, td-AUC
```

Python ≥ 3.10, pandas < 3.

## Пример

```python
import survpm

log = survpm.datasets.generate_ad_log(1000, seed=42)       # синтетический процесс A → … → D
train, test = log.split(seed=42)                           # трассы целиком, доля цензуры одинакова

model = survpm.ProcessModel().fit(train)                   # сеть по журналу + экспонента на рёбрах
model.summary()                                            # src, dst, model, n_completed, p, mean_days
weibull = survpm.ProcessModel(transitions="weibull").fit(train)   # или "auto": семейство по AIC

model.forecaster().survival(test, [1, 7, 30])      # P(ещё не завершён через 1, 7, 30 дней)
survpm.ModelGenerator(model, seed=1).generate(100)         # 100 новых трасс из старта сети

model.evaluate(test, metrics=["ibs", "nll"])               # качество на отложенных трассах
survpm.compare({"exp": model, "weibull": weibull}, test, metrics=["ibs", "nll"])
```

## Устройство

```
EventLog ──fit──▶ ProcessModel ─┬─▶ прогноз     model.forecaster().survival(log, t)
                  ├ network     ├─▶ генерация   survpm.ModelGenerator(model).generate(n)
                  └ transitions └─▶ оценка      model.evaluate(test), survpm.compare(...)
                    (модель времени
                     на каждом ребре)
```

Любую часть можно заменить своей реализацией: время ребра (`EdgeModel`), все переходы
(`TransitionModel`), признаки (`HistoryFeatures`), прогноз (`Forecaster`), метрику (`Metric`).

## Структура

```
survpm/
├── src/survpm/          библиотека
├── tests/               тесты (pytest)
├── docs/                документация: guide/ — руководство, base_classes.md — базовые классы
├── CHANGELOG.md
└── pyproject.toml
```

Модули пакета по слоям (верхний уровень `survpm` — 63 основных имени, остальное — в подмодулях):

| Слой | Модули | Главное |
|---|---|---|
| данные | `eventlog`, `features`, `censoring`, `datasets`, `streamdata`, `splitters` | `EventLog`, `read_log`, `StudyEnd`, `RandomLoss` |
| модель | `network`, `discovery`, `process`, `models/`, `steps`, `selection`, `encoding` | `ProcessModel`, `EdgeModel`, `PerEdge`, `Selector` |
| генерация | `generation`, `dynamics`, `composite`, `experiment` | `ModelGenerator`, `SimulationResult` |
| прогноз | `forecasting` | `Markov/Grid/SimulationForecaster` |
| оценка | `metrics/`, `tasks` | `evaluate`, `compare`, `CrossValidator` |
| прочее | `viz`, `adapters` (PM4Py, Ebi), `testing` | рисунки, сеть Петри, проверки своих классов |

Подробнее — [устройство пакета](docs/guide/architecture.md).

## Документация

* [Быстрый старт](docs/guide/quickstart.md) — один пример за 5 минут.
* [Руководство пользователя](docs/README.md) — данные, модели,
  признаки, генерация, прогноз, оценка, сравнение.
* [Расширение библиотеки](docs/guide/extending.md) — свои модели, прогнозы, метрики, признаки.
* [Базовые классы](docs/base_classes.md), [изменения](CHANGELOG.md).

Все выводы библиотеки (`repr`, таблицы, сообщения) — на английском, документация — на русском.

## Тесты

```bash
pip install -e ".[test]" && pytest
```
