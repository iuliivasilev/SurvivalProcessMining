"""Примеры документации выполняются: блоки ```python из README, быстрого старта и расширения по порядку."""
import pathlib
import re

import pytest

DOCS = pathlib.Path(__file__).resolve().parents[1] / 'docs'


def blocks(path):
    return re.findall(r'```python\n(.*?)```', path.read_text(encoding='utf-8'), flags=re.S)


def test_quickstart_runs():
    path = DOCS / 'guide' / 'quickstart.md'
    if not path.exists():
        pytest.skip('docs are not shipped with this installation')
    namespace = {}
    for i, code in enumerate(blocks(path)):
        try:
            exec(compile(code, f'{path.name}[block {i}]', 'exec'), namespace)
        except Exception as error:          # номер блока в сообщении
            raise AssertionError(f'quickstart block {i} failed: {error!r}\n{code}') from error
    assert namespace['model'].summary().shape[0] > 0
    assert set(namespace['table'].metric) >= {'ibs', 'km_sup'}


def _run_blocks(path):
    if not path.exists():
        pytest.skip('docs are not shipped with this installation')
    namespace = {}
    for i, code in enumerate(blocks(path)):
        try:
            exec(compile(code, f'{path.name}[block {i}]', 'exec'), namespace)
        except Exception as error:
            raise AssertionError(f'{path.name} block {i} failed: {error!r}\n{code}') from error
    return namespace


def test_readme_example_runs():
    namespace = _run_blocks(DOCS.parent / 'README.md')
    assert namespace['model'].summary().shape[0] > 0


def test_extending_examples_run():
    from survpm.metrics.core import REGISTRY
    try:
        namespace = _run_blocks(DOCS / 'guide' / 'extending.md')
    finally:                                  # примеры регистрируют имена: не оставлять их другим тестам
        for name in ('mean_survival_30',):
            if name in REGISTRY.names():
                survpm_unregister(name)
        _unregister_edge('const')
    assert set(namespace['custom'].transitions.shapes) == set(namespace['custom'].transitions.edges)


def survpm_unregister(name):
    import survpm
    survpm.metrics.unregister_metric(name)


def _unregister_edge(name):
    from survpm.models import edges
    edges._EDGE_MODELS.pop(name, None)


def _anchors(path):
    """Якоря заголовков, как их строит GitHub."""
    text = re.sub(r'```.*?```', '', path.read_text(encoding='utf-8'), flags=re.S)
    return {re.sub(r'[^\w\- ]', '', title.lower()).replace(' ', '-')
            for title in re.findall(r'^#+ (.+)$', text, flags=re.M)}


def test_links_are_valid():
    """Ссылки между страницами документации ведут на существующие файлы и разделы."""
    if not DOCS.exists():
        pytest.skip('docs are not shipped with this installation')
    broken = []
    for page in [DOCS.parent / 'README.md', *DOCS.rglob('*.md')]:
        text = re.sub(r'```.*?```', '', page.read_text(encoding='utf-8'), flags=re.S)
        for link in re.findall(r'\]\(([^)\s]+)\)', text):
            if link.startswith(('http://', 'https://')):
                continue
            name, _, anchor = link.partition('#')
            target = (page.parent / name).resolve() if name else page
            if not target.exists() or (anchor and anchor not in _anchors(target)):
                broken.append(f'{page.name}: {link}')
    assert not broken, broken
