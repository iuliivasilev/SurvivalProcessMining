# Рисунки

```python
model.plot()                   # сеть: p и модель каждого ребра, в узлах среднее ожидание
model.plot(selector=rule)      # та же сеть с правилом выбора: удалённые переходы пунктиром
model.plot("petri")            # сеть Петри с местом CENS

viz = survpm.viz.GraphvizVisualizer()
viz.plot_dfg(train)            # DFG журнала: число переходов и посещений
viz.plot_censoring(train)      # доли выходов и цензуры
survpm.viz.MatplotlibVisualizer().plot_edge_curves(model, ("A", "B"))   # P(выход в B, ожидание ≤ t)
```

Нужны graphviz и `pip install -e ".[pm4py]"`; для кривых — matplotlib.
