"""Разбиения журнала для проверки: по объектам, по группам объектов, по времени.

Все — подклассы :class:`Splitter`: ``split(log)`` → список пар ``(train, test)`` журналов;
``table(log)`` — какие объекты куда попали (``fold, case_id, role``), чтобы повторить разбиение::

    splitter = survpm.splitters.GroupKFoldSplitter("patient_id", k=5)     # объекты одного пациента — в одном фолде
    cv = survpm.CrossValidator(splitter=splitter).add_metrics("survival")
    cv.run(log); cv.folds_                                     # таблица разбиения

Своё разбиение — подкласс с методом :meth:`Splitter.split_ids` ``(log) → [(train_ids, test_ids), …]``.
"""
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

DAY = pd.Timedelta(1, unit='D')


class Splitter(ABC):
    """Базовый класс. Обязательно — :meth:`split_ids`; :meth:`split` строит журналы через
    ``log.select``. Объекты train и test не пересекаются."""

    @abstractmethod
    def split_ids(self, log):
        """Список пар ``(train_ids, test_ids)`` — списки ``case_id``."""

    def split(self, log):
        """Список пар журналов ``(train, test)``."""
        return [(log.select(list(tr)), log.select(list(te))) for tr, te in self.split_ids(log)]

    def table(self, log):
        """``fold, case_id, role`` (``train``/``test``) — запись разбиения для воспроизводимости."""
        return fold_table(self.split_ids(log))

    def __repr__(self):
        args = ', '.join(f'{k}={v!r}' for k, v in vars(self).items() if not k.startswith('_')
                         and not isinstance(v, (pd.Series, dict)))
        return f'{type(self).__name__}({args})'


def fold_table(pairs):
    rows = [pd.DataFrame({'fold': f, 'case_id': list(ids), 'role': role})
            for f, (tr, te) in enumerate(pairs) for role, ids in (('train', tr), ('test', te))]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=['fold', 'case_id', 'role'])


class KFoldSplitter(Splitter):
    """``k`` фолдов по объектам; с ``stratify`` доля цензурированных объектов в фолдах одинакова
    (как :meth:`EventLog.folds`, те же фолды при том же ``seed``)."""

    def __init__(self, k=5, seed=2026, stratify=True):
        self.k, self.seed, self.stratify = k, seed, stratify

    def split_ids(self, log):
        ids = list(log.case_ids)
        if self.k < 2:
            raise ValueError('k must be at least 2')
        if self.k > len(ids):
            raise ValueError(f'k={self.k} is larger than the number of cases ({len(ids)})')
        rng = np.random.default_rng(self.seed)
        strata = log._strata(ids) if self.stratify else [(0, np.array(ids, dtype=object))]
        fold_of, offset = {}, 0
        for _, group in strata:
            for position, case in enumerate(rng.permutation(group)):
                fold_of[case] = (position + offset) % self.k
            offset += len(group)
        return [([i for i in ids if fold_of[i] != f], [i for i in ids if fold_of[i] == f])
                for f in range(self.k)]


def case_groups(log, groups):
    """Series ``case_id → группа``. ``groups`` — колонка ``log.cases``, Series/dict по ``case_id``
    или функция ``case_id → группа``."""
    ids = pd.Index(log.case_ids)
    if isinstance(groups, str):
        if groups not in log.cases.columns:
            raise ValueError(f'Column {groups!r} not found in log.cases')
        out = log.cases[groups].reindex(ids)
    elif callable(groups):
        out = pd.Series([groups(i) for i in ids], index=ids)
    else:
        out = pd.Series(groups).reindex(ids)
    if out.isna().any():
        missing = list(out.index[out.isna()][:5])
        raise ValueError(f'No group for cases {missing}')
    return out


class GroupKFoldSplitter(Splitter):
    """``k`` фолдов по группам объектов (пациент, клиент, компьютер): все объекты группы — в одном
    фолде, поэтому модель не видит в train других трасс того же субъекта. Фолды выравниваются по
    числу объектов (жадно, крупные группы первыми, порядок равных — по ``seed``)."""

    def __init__(self, groups, k=5, seed=2026):
        self.groups, self.k, self.seed = groups, k, seed

    def split_ids(self, log):
        g = case_groups(log, self.groups)
        sizes = g.value_counts()
        if self.k < 2:
            raise ValueError('k must be at least 2')
        if self.k > len(sizes):
            raise ValueError(f'k={self.k} is larger than the number of groups ({len(sizes)})')
        rng = np.random.default_rng(self.seed)
        names = list(sizes.index[rng.permutation(len(sizes))])
        names.sort(key=lambda n: -sizes[n])                 # стабильная сортировка: равные — случайно
        load, fold_of = [0] * self.k, {}
        for name in names:
            f = int(np.argmin(load))
            fold_of[name] = f
            load[f] += sizes[name]
        fold = g.map(fold_of)
        ids = list(g.index)
        return [([i for i in ids if fold[i] != f], [i for i in ids if fold[i] == f]) for f in range(self.k)]


class LeaveOneGroupOut(Splitter):
    """Каждая группа по очереди — test, остальные — train (например, обучиться на одних
    больницах или компьютерах и проверить на новой)."""

    def __init__(self, groups):
        self.groups = groups

    def split_ids(self, log):
        g = case_groups(log, self.groups)
        names = sorted(g.unique(), key=str)
        if len(names) < 2:
            raise ValueError('At least two groups are required')
        ids = list(g.index)
        return [([i for i in ids if g[i] != n], [i for i in ids if g[i] == n]) for n in names]


class TemporalSplitter(Splitter):
    """Разбиения по времени: для каждого ``cutoff`` обучение на прошлом, проверка на будущем.

    * ``cutoffs`` — даты; по умолчанию ``n_splits`` квантилей времени начала объектов;
    * train — объекты, начавшиеся до cutoff (``window_days`` — только за последние столько дней:
      скользящее окно; без него — расширяющееся). С ``cut_train=True`` (по умолчанию) train-журнал
      обрезан на cutoff (``log.cut``): идущие объекты цензурированы, как было бы в реальности;
      с ``False`` — только объекты, наблюдение которых закончилось до cutoff;
    * test — объекты, начавшиеся в ``[cutoff, cutoff + horizon_days)`` (по умолчанию до следующего
      cutoff, у последнего — до конца журнала).
    """

    def __init__(self, cutoffs=None, n_splits=3, window_days=None, horizon_days=None, cut_train=True):
        self.cutoffs = None if cutoffs is None else [_utc(c) for c in cutoffs]
        self.n_splits, self.window_days, self.horizon_days = n_splits, window_days, horizon_days
        self.cut_train = cut_train

    def resolve_cutoffs(self, log):
        if self.cutoffs is not None:
            return sorted(self.cutoffs)
        starts = log.events.groupby('case_id').timestamp.min()
        qs = [(i + 1) / (self.n_splits + 1) for i in range(self.n_splits)]
        return [pd.Timestamp(starts.quantile(q)) for q in qs]

    def _windows(self, log):
        starts = log.events.groupby('case_id').timestamp.min().reindex(log.case_ids)
        ends = log.observation.set_index('case_id').end.reindex(log.case_ids)
        cuts = self.resolve_cutoffs(log)
        out = []
        for k, c in enumerate(cuts):
            lo = c - self.window_days * DAY if self.window_days is not None else None
            train = starts < c
            if lo is not None:
                train &= starts >= lo
            if not self.cut_train:
                train &= ends <= c
            hi = (c + self.horizon_days * DAY if self.horizon_days is not None
                  else cuts[k + 1] if k + 1 < len(cuts) else None)
            test = starts >= c
            if hi is not None:
                test &= starts < hi
            out.append((c, list(starts.index[train]), list(starts.index[test])))
        return out

    def split_ids(self, log):
        return [(tr, te) for _, tr, te in self._windows(log)]

    def split(self, log):
        pairs = []
        for c, tr, te in self._windows(log):
            if not tr or not te:
                raise ValueError(f'Empty train or test at cutoff {c}')
            train = log.select(tr)
            pairs.append((train.cut(c) if self.cut_train else train, log.select(te)))
        return pairs

    def table(self, log):
        out = fold_table(self.split_ids(log))
        cuts = self.resolve_cutoffs(log)
        return out.assign(cutoff=out.fold.map(dict(enumerate(cuts))))


def _utc(t):
    t = pd.Timestamp(t)
    return t.tz_localize('UTC') if t.tzinfo is None else t.tz_convert('UTC')


__all__ = ['Splitter', 'KFoldSplitter', 'GroupKFoldSplitter', 'LeaveOneGroupOut', 'TemporalSplitter',
           'case_groups', 'fold_table']
