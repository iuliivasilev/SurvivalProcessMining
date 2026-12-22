# Модели: сеть, время переходов, признаки

## Модель: `ProcessModel`

```python
model = survpm.ProcessModel().fit(train)                            # сеть по журналу, экспонента на рёбрах
naive = survpm.ProcessModel().fit(train, use_censoring=False)       # без цензуры, только для сравнения

network = survpm.Network.from_edges([("A", "B"), ("B", "D")], starts=["A"], terminals=["D"])
survpm.ProcessModel(network)                                        # своя сеть

model.summary()                           # по ребру: src, dst, model, n_completed, p, mean_days
model.save("m.pkl", keep_data=False)      # без обучающих данных
```

`fit` возвращает новый объект, поэтому сохраняйте результат.

## Время на рёбрах

| `transitions=` | Что получится |
|---|---|
| `"exponential"` (по умолчанию) | постоянная интенсивность, точный прогноз |
| `"weibull"`, `"lognormal"`, `"gamma"`, `"loglogistic"` | одно семейство на всех рёбрах |
| `"auto"` | на каждом ребре лучшее семейство по AIC; сравнение — в `model.transitions.selection` |
| `PerEdge("weibull", overrides={("B", "D"): "lognormal"})` | свой закон на отдельных рёбрах |
| `ChoiceThenTimeTransitions("weibull")` | сначала выбор выхода, потом время по нему |
| `PerEdge(survpm.models.SksurvEdge(estimator))` | модель scikit-survival (Cox, RSF); нужны признаки |

`PerEdge` подходит, когда выходы конкурируют. `ChoiceThenTimeTransitions` — когда у выходов сильно
разное время, например из B в D долго, а из B в A быстро.

`"auto"` обучается в 3–6 раз дольше и на малых данных путает близкие семейства: на синтетике верное
выбрано у 43% рёбер при 300 объектах и у 87% при 3000. У моделей scikit-survival ступенчатая S(t),
поэтому сравнивайте их по IBS и C-index, а не по NLL.

Свой закон времени — [EdgeModel](extending.md#1-своя-модель-времени-ребра-edgemodel).

## Признаки

```python
featured = survpm.ProcessModel().fit(train, features=["Age", "CRP", "history_visits"])
featured.feature_effects()                # src, dst, feature, coef, time_ratio, effect
```

Признаки берутся на входе в состояние. Пропуски заполняются медианой с отметкой о пропуске, категории
кодируются, числа стандартизуются по train. Для скошенных признаков есть
`ExponentialTransitionModel(log_features=["CRP"])`.

`time_ratio` показывает, во сколько раз меняется время на ребре при росте признака на одно
стандартное отклонение: больше 1 — `slower`, меньше 1 — `faster`.

С `fit(..., time_varying=True)` новый замер учитывается и внутри состояния: ожидание делится на части
в моменты замеров.

### Готовые признаки истории

| Построитель | Признаки |
|---|---|
| `DefaultHistoryFeatures` (по умолчанию) | `history_visits`, `history_elapsed_days` |
| `StateCountFeatures` | `visits_<s>` — число входов в каждое состояние |
| `TransitionCountFeatures` | `n_events`, `n_distinct_states`, `n_returns`, `n_self_loops` |
| `InterEventFeatures` | `gap_last_days`, `gap_mean_days`, `gap_std_days` |
| `RFMFeatures(window_days, value)` | `rfm_recency_days`, `rfm_frequency`, `rfm_monetary` |

```python
history = survpm.FeatureUnion(survpm.DefaultHistoryFeatures(), survpm.StateCountFeatures())
survpm.ProcessModel(history_features=history).fit(train, features=["history_visits", "visits_B"])
```
