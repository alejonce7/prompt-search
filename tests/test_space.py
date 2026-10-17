import pytest

from src.counters import BudgetExceeded, QueryCounter
from src.space import Space


def test_default_size_is_3840():
    s = Space((4, 6, 8, 5, 4))
    assert s.size == 3840
    assert s.d == 5
    assert s.k_max == 8


def test_iteration_count_matches_size():
    s = Space((2, 3, 2))
    assert sum(1 for _ in s) == s.size == 12


def test_index_roundtrip():
    s = Space((4, 6, 8, 5, 4))
    for idx in (0, 1, 123, 3839):
        assert s.index(s.config(idx)) == idx


def test_iteration_order_matches_index():
    s = Space((2, 3, 2))
    assert [s.index(c) for c in s] == list(range(s.size))


def test_invalid_config_rejected():
    s = Space((2, 2))
    with pytest.raises(ValueError):
        s.index((2, 0))


def test_budget_exceeded():
    c = QueryCounter(budget=2)
    c.tick()
    c.tick()
    with pytest.raises(BudgetExceeded):
        c.tick()
