"""Рисунки: один интерфейс :class:`Visualizer`, два бэкенда.

* :class:`GraphvizVisualizer` — DFG журнала, сеть модели с p и моделью ребра, сеть Петри с ``CENS``,
  граф цензуры (нужны пакет и программа graphviz; сеть Петри — ещё PM4Py);
* :class:`MatplotlibVisualizer` — сеть по слоям от начального состояния и кривые переходов.

:func:`state_graph` — схема 4.2 (граф состояний с поглощающим состоянием цензуры).
"""
from .adapters import CENSORED, FONT, REASON_LABELS
from .log import censoring_summary


def state_graph(intervals, start, terminal, title=None, reason_labels=None):
    """Схема 4.2: граф состояний с отдельным поглощающим состоянием «Цензура (CENS)».

    Подписи — наблюдаемые вероятности за одно ожидание: ``p наблюд.`` на обычных
    выходах, ``q`` и разбивка по причинам — на пунктирной стрелке в цензуру.
    Сумма выходов из каждого состояния равна единице.
    """
    import graphviz

    reason_labels = {**REASON_LABELS, **(reason_labels or {})}
    graph = graphviz.Digraph(graph_attr={"rankdir": "LR", "labelloc": "t", "fontsize": "14"},
                             node_attr={"fontname": FONT, "fontsize": "12"},
                             edge_attr={"fontname": FONT, "fontsize": "10"})
    completed = intervals.loc[intervals.observed]
    for state in sorted(set(intervals.src) | set(completed.dst)):
        graph.node(state, label=state, shape="doublecircle" if state == terminal else "circle",
                   style="filled", fillcolor="#cde2fb" if state == start else "white")
    summary = censoring_summary(intervals).set_index("src")
    for (src, dst), count in completed.groupby(["src", "dst"]).size().items():
        graph.edge(src, dst, label=f"p observed={count / summary.loc[src, 'n_visits']:.1%}")
    reasons = [c[2:] for c in summary.columns if c.startswith("q_") and c != "q_censored"]
    if reasons:
        graph.node(CENSORED, label="Censored\nCENS", shape="doublecircle", style="filled", fillcolor="#dce6f1")
    for src, row in summary.iterrows():
        if row.q_censored > 0:
            label = f"q={row.q_censored:.1%}"
            if len(reasons) > 1:
                label += "\n" + "; ".join(f"{reason_labels.get(r, r)}={row[f'q_{r}']:.1%}" for r in reasons)
            graph.edge(src, CENSORED, label=label, style="dashed", color="#607d8b", fontcolor="#455a64")
    if title:
        graph.attr(label=title)
    return graph


from typing import Protocol


def _step(model, state, X=None):
    """Закон шага из ``state`` при признаках ``X`` (словарь) или для «среднего» объекта."""
    if X is None and hasattr(model, '_baseline'):
        return model._baseline(state)
    return model.predict(dict(X or {}, state=state, elapsed=0.), check_features=False)[0]


class Visualizer(Protocol):
    """Рисунки модели: сеть, кривые времени ребра, сравнение с Каплан–Майером. Готовые —
    ``GraphvizVisualizer`` и ``MatplotlibVisualizer``."""

    def plot_network(self, network, **kwargs): ...
    def plot_edge_curves(self, model, edge, times=None, **kwargs): ...
    def compare_km(self, model, log, edge): ...
    def network(self, network, **kwargs): ...
    def edge_curves(self, model, src, dst, times, **kwargs): ...


class MatplotlibVisualizer:
    """Optional plots. Import matplotlib only when actually drawing."""
    def network(self, network, ax=None):
        """Сеть по слоям: столбец — кратчайшее число шагов от начального состояния."""
        import numpy as np
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots()
        positions = _layered_positions(network)
        for src, dst in network.edges[['src', 'dst']].itertuples(index=False, name=None):
            a, b = positions[src], positions[dst]
            if src == dst:
                ax.text(a[0], a[1]+.16, '↺', ha='center')
            else:
                ax.annotate('', xy=b, xytext=a,
                            arrowprops=dict(arrowstyle='-|>', mutation_scale=14, shrinkA=24, shrinkB=24,
                                            connectionstyle='arc3,rad=.15', color='#455a64'))
        for state, (x, y) in positions.items():
            ax.text(x, y, str(state), ha='center', va='center',
                    bbox=dict(boxstyle='circle', facecolor='white'))
        xs, ys = zip(*positions.values())
        ax.set(xlim=(min(xs)-.6, max(xs)+.6), ylim=(min(ys)-.8, max(ys)+.8))
        ax.axis('off')
        return ax

    def edge_curves(self, model, src, dst, times, X=None, ax=None):
        """P(выход по ребру src → dst, ожидание ≤ t) с учётом конкуренции рёбер (любой закон шага).

        ``X`` — признаки объекта (словарь); без них — объект с признаками по умолчанию."""
        import numpy as np
        times = np.asarray(times, dtype=float)
        if times.ndim != 1 or not np.isfinite(times).all() or (times < 0).any() or (np.diff(times) < 0).any():
            raise ValueError('times must be finite, nonnegative and increasing')
        if dst not in model.network.outgoing(src):
            raise ValueError('Edge is absent from the network')
        step = _step(model, src, X)
        values = step.exit_cdf(times)[step.dst.index(dst)] if dst in step.dst else np.zeros_like(times)
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots()
        ax.plot(times, values, label=f'{src}→{dst}')
        ax.set(xlabel='Days', ylabel='P(exit via edge, T ≤ t)', ylim=(0, 1))
        return ax

    def plot_network(self, network, **kwargs):
        return self.network(getattr(network, 'network', network), **kwargs)

    def plot_edge_curves(self, model, edge, times=None, **kwargs):
        """Кривая ребра ``(src, dst)`` на заданной сетке или на 101 точке до пяти средних ожиданий."""
        src, dst = edge
        if times is None:
            import numpy as np
            step = _step(model, src, kwargs.get('X'))
            mean = sum(p * step.mean_time(j) for j, p in enumerate(step.p) if p > 0)
            times = np.linspace(0., 5 * mean if np.isfinite(mean) and mean > 0 else 5., 101)
        return self.edge_curves(model, src, dst, times, **kwargs)

    def compare_km(self, model, log, edge):
        raise NotImplementedError('KM comparison visualization is not implemented')

    def latent(self, model, **kwargs):
        raise NotImplementedError('Latent visualization is not implemented')


def _layered_positions(network):
    """Координаты состояний: x — слой (BFS от starts), y — порядок внутри слоя; терминалы — справа."""
    depth, frontier = {s: 0 for s in network.starts}, list(network.starts)
    while frontier:
        nxt = []
        for state in frontier:
            for dst in network.outgoing(state):
                if dst not in depth:
                    depth[dst] = depth[state] + 1
                    nxt.append(dst)
        frontier = nxt
    last = max(depth.values(), default=0) + 1
    for state in network.states:
        depth.setdefault(state, last)
    for state in network.terminals:
        depth[state] = max(depth.values()) if depth[state] < max(depth.values()) else depth[state]
    layers = {}
    for state in network.states:
        layers.setdefault(depth[state], []).append(state)
    return {state: (layer * 1.5, (len(states) - 1) / 2 - i)
            for layer, states in layers.items() for i, state in enumerate(sorted(states))}


class GraphvizVisualizer:
    """Рисунки graphviz (``graphviz.Digraph``; в Jupyter отображается сразу, сохранить —
    ``picture.render("file", format="png")``). Импорт graphviz/PM4Py — только при рисовании."""

    def __init__(self, rankdir="LR"):
        self.rankdir = rankdir

    def _graph(self):
        import graphviz
        return graphviz.Digraph(graph_attr={"rankdir": self.rankdir, "fontname": FONT},
                                node_attr={"fontname": FONT, "fontsize": "12"},
                                edge_attr={"fontname": FONT, "fontsize": "10"})

    def _nodes(self, graph, network, visits=None):
        for state in network.states:
            label = state if visits is None else f"{state}\n{visits.get(state, 0)}"
            graph.node(state, label=label, shape="doublecircle" if state in network.terminals else "circle",
                       style="filled", fillcolor="#cde2fb" if state in network.starts else "white")

    def plot_dfg(self, log, network=None):
        """DFG журнала: рёбра с числом наблюдённых переходов, узлы — с числом посещений.
        ``log`` — EventLog после ``prepare(rules)``; ``network`` по умолчанию — DFG этого журнала."""
        from .discovery import discover
        network = network or discover(log)
        iv = log.intervals()
        graph = self._graph()
        # Посещение нетерминала — один интервал (в том числе оборванный), терминала — один переход в него.
        arrivals = iv.loc[iv.observed & iv.dst.isin(network.terminals)].dst.value_counts()
        self._nodes(graph, network, {**iv.src.value_counts().to_dict(), **arrivals.to_dict()})
        counts = iv.loc[iv.observed].groupby(["src", "dst"]).size()
        for src, dst in network.edges[["src", "dst"]].itertuples(index=False, name=None):
            graph.edge(src, dst, label=str(int(counts.get((src, dst), 0))))
        return graph

    def plot_network(self, model, log=None, selector=None, **kwargs):
        """Сеть :class:`Network` или :class:`ProcessModel`. У модели на рёбрах ``p`` (вероятность
        выхода) и подпись модели ребра (``describe``), в узлах — среднее ожидание; с ``log`` —
        ещё число переходов. ``selector`` — правило выбора: переходы, которые оно убрало, нарисованы
        красным пунктиром, состояния, куда больше не попасть, — серым."""
        network = getattr(model, "network", model)
        graph = self._graph()
        table, removed, reachable = None, set(), set(network.states)
        if hasattr(model, "edges_table"):
            table = model.edges_table(**({} if selector is None else {"selector": selector})).set_index(["src", "dst"])
        if selector is not None:
            if table is None:
                raise ValueError("selector needs a fitted model, not a network")
            removed = set(table.index[~(table.p > 0)])
            reachable, queue = set(network.starts), list(network.starts)
            while queue:
                src = queue.pop()
                new = {d for s, d in table.index if s == src and (s, d) not in removed} - reachable
                reachable |= new
                queue.extend(new)
        counts = None
        if log is not None:
            iv = log.intervals()
            counts = iv.loc[iv.observed].groupby(["src", "dst"]).size()
        for state in network.states:
            label = state
            if table is not None and state in table.index.get_level_values(0):
                rows = table.loc[state]
                rows = rows.loc[rows.p > 0]
                if len(rows):
                    label += f"\n{(rows.p * rows.mean_days).sum() / rows.p.sum():.2g} d"
            gone = {} if state in reachable else dict(color="#9c9c9c", fontcolor="#9c9c9c")
            graph.node(state, label=label if state in reachable else f"{state}\nunreachable",
                       shape="doublecircle" if state in network.terminals else "circle",
                       style="filled" if state in reachable else "filled,dashed",
                       fillcolor="#cde2fb" if state in network.starts else "white", **gone)
        for src, dst in network.edges[["src", "dst"]].itertuples(index=False, name=None):
            if src not in reachable:
                graph.edge(src, dst, style="dashed", color="#cccccc")
                continue
            if (src, dst) in removed:
                graph.edge(src, dst, label="removed", style="dashed", color="#dc3c3d", fontcolor="#dc3c3d")
                continue
            parts = []
            if table is not None and (src, dst) in table.index:
                row = table.loc[(src, dst)]
                parts.append(f"p={row.p:.2f}")
                if row.model:
                    parts.append(row.model)
            if counts is not None:
                parts.append(f"n={int(counts.get((src, dst), 0))}")
            graph.edge(src, dst, label="\n".join(parts))
        return graph

    def plot_petri(self, model, censoring=True, train=None):
        """Сеть Петри модели (сеть состояний с местом ``CENS``), через PM4Py."""
        from .adapters import draw_state_net
        net, initial, final = model.to_pm4py(censoring=censoring) if train is None \
            else model.to_pm4py(censoring=censoring, train=train)
        return draw_state_net(net, initial, final)

    def plot_censoring(self, log):
        """Схема 4.2: наблюдаемые доли выходов и цензуры по журналу после ``prepare(rules)``."""
        from .eventlog import process_bounds
        starts, terminals = process_bounds(log)
        return state_graph(log.intervals(), starts[0], terminals[0])

    def plot_edge_curves(self, model, edge, times=None, **kwargs):
        return MatplotlibVisualizer().plot_edge_curves(model, edge, times, **kwargs)

    def compare_km(self, model, log, edge):
        raise NotImplementedError('KM comparison visualization is not implemented')

    def network(self, network, **kwargs):
        return self.plot_network(network, **kwargs)
