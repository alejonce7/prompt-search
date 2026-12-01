"""Pruebas de la reducción desde Maximum Coverage (semana 6, Persona A).

Definición de terminado: el óptimo construido = óptimo de Max Coverage en casos
chicos. Se verifica la preservación del objetivo, la semántica OR, el conteo y la
equivalencia al resolver con el backtracking exacto.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.backtracking import run as run_exacto
from src.counters import QueryCounter
from src.reduction import (
    MaxCoverageInstance,
    PromptReductionOracle,
    reduce_max_coverage,
)


def _instancia_ejemplo() -> MaxCoverageInstance:
    # U = {0,1,2,3,4}; subconjuntos; k = 2.
    # S0={0,1,2}, S1={2,3}, S2={3,4}, S3={0}
    # Mejor cobertura con k=2: S0 ∪ S2 = {0,1,2,3,4} = 5 (todo U).
    return MaxCoverageInstance(
        universe=(0, 1, 2, 3, 4),
        subsets=(
            frozenset({0, 1, 2}),
            frozenset({2, 3}),
            frozenset({3, 4}),
            frozenset({0}),
        ),
        k=2,
    )


def test_semantica_or():
    inst = _instancia_ejemplo()
    oracle = reduce_max_coverage(inst)
    # cfg = (0, 2) -> S0 ∪ S2 = {0,1,2,3,4}: pasa todas las instancias.
    for i in range(oracle.n):
        assert oracle.evaluate((0, 2), i) is True
    # cfg = (3, 3) -> {0}: solo cubre el elemento 0 (instancia 0).
    assert oracle.evaluate((3, 3), 0) is True
    for i in range(1, oracle.n):
        assert oracle.evaluate((3, 3), i) is False


def test_preservacion_del_objetivo():
    inst = _instancia_ejemplo()
    oracle = reduce_max_coverage(inst)
    # Cobertura óptima de Max Coverage (fuerza bruta) y óptimo de precisión.
    cob_opt = inst.optimum_coverage()
    assert cob_opt == 5  # cubre todo U

    # El óptimo de precisión del oráculo = cob_opt / |U|.
    mejor_acc = max(oracle.accuracy(cfg) for cfg in oracle.space)
    assert mejor_acc == pytest.approx(cob_opt / len(inst.universe))


@pytest.mark.parametrize("seed", range(20))
def test_optimo_construido_igual_a_max_coverage_casos_aleatorios(seed):
    rng = np.random.default_rng(seed)
    u = int(rng.integers(3, 8))
    m = int(rng.integers(2, 6))
    k = int(rng.integers(1, 4))
    universe = tuple(range(u))
    subsets = tuple(
        frozenset(int(x) for x in np.flatnonzero(rng.random(u) < 0.5))
        for _ in range(m)
    )
    inst = MaxCoverageInstance(universe=universe, subsets=subsets, k=k)
    oracle = reduce_max_coverage(inst)

    cob_opt = inst.optimum_coverage()
    mejor_acc = max(oracle.accuracy(cfg) for cfg in oracle.space)
    assert mejor_acc == pytest.approx(cob_opt / u)


def test_el_exacto_resuelve_la_instancia_reducida():
    """El backtracking sobre el oráculo reducido alcanza la cobertura óptima."""
    inst = _instancia_ejemplo()
    counter = QueryCounter()
    oracle = PromptReductionOracle(instance=inst, counter=counter)

    res = run_exacto(oracle.space, oracle, n=oracle.n, counter=counter)
    cob_opt = inst.optimum_coverage()
    assert res.best_acc == pytest.approx(cob_opt / len(inst.universe))
    # La configuración elegida realmente cubre esa cantidad.
    assert inst.coverage(res.best_config) == cob_opt


def test_construccion_polinomial_dimensiones():
    inst = _instancia_ejemplo()
    oracle = reduce_max_coverage(inst)
    m = len(inst.subsets)
    # k categorías, cada una con m opciones; |U| instancias.
    assert oracle.space.d == inst.k
    assert oracle.space.sizes == tuple(m for _ in range(inst.k))
    assert oracle.n == len(inst.universe)


def test_conteo_y_cache():
    inst = _instancia_ejemplo()
    counter = QueryCounter()
    oracle = PromptReductionOracle(instance=inst, counter=counter)
    oracle.evaluate((0, 1), 0)
    oracle.evaluate((0, 1), 0)  # repetida: no recuenta
    oracle.evaluate((0, 1), 1)
    assert counter.queries == 2


def test_parametros_invalidos():
    with pytest.raises(ValueError):
        MaxCoverageInstance(universe=(0, 1), subsets=(frozenset({0}),), k=0)
    with pytest.raises(ValueError):
        MaxCoverageInstance(universe=(0, 1), subsets=(), k=1)
    with pytest.raises(ValueError):
        # Subconjunto con un elemento fuera de U.
        MaxCoverageInstance(universe=(0, 1), subsets=(frozenset({5}),), k=1)
