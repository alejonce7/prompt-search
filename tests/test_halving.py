"""Pruebas de Successive Halving (Algoritmo 2, semana 4, Persona B).

Definición de terminado: pruebas del conteo de consultas contra la fórmula.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.counters import QueryCounter
from src.halving import (
    net_queries_formula,
    num_rounds,
    queries_formula,
    run,
)
from src.simulator import Simulator
from src.space import Space


def _sim(seed: int, sizes, n: int, noise_p: float = 0.0) -> Simulator:
    return Simulator(
        space=Space(sizes),
        n=n,
        rng=np.random.default_rng(seed),
        counter=QueryCounter(),
        noise_p=noise_p,
    )


@pytest.mark.parametrize(
    "sizes,n,n0",
    [
        ((2, 2), 10, 2),
        ((3, 3), 8, 2),
        ((4, 6, 8, 5, 4), 50, 2),  # espacio real, |C| = 3840
        ((5, 5), 25, 1),
        ((2, 3, 2), 150, 3),
    ],
)
def test_conteo_coincide_con_la_formula_neta(sizes, n, n0):
    sim = _sim(seed=0, sizes=sizes, n=n)
    res = run(sim.space, sim, n=n, counter=sim.counter, rng=np.random.default_rng(0), n0=n0)
    esperado = net_queries_formula(sim.space.size, n, n0)
    assert res.queries == esperado
    assert sim.counter.queries == esperado


def test_numero_de_rondas():
    assert num_rounds(1) == 0
    assert num_rounds(2) == 1
    assert num_rounds(3) == 2
    assert num_rounds(3840) == math.ceil(math.log2(3840))  # = 12


def test_reduce_a_un_unico_candidato():
    sim = _sim(seed=1, sizes=(4, 4), n=20)
    res = run(sim.space, sim, n=20, counter=sim.counter, rng=np.random.default_rng(1))
    assert res.best_config in sim.space
    # Visita y poda son coherentes: cada candidato o se poda o llega al final (1).
    assert res.nodes_pruned == sim.space.size - 1


def test_costo_neto_no_supera_al_bruto():
    for c_size, n, n0 in [(12, 10, 2), (3840, 150, 2), (25, 300, 1)]:
        assert net_queries_formula(c_size, n, n0) <= queries_formula(c_size, n, n0)


def test_formula_bruta_coincide_con_enunciado_caso_pequeno():
    # |C| = 4, n0 = 2, n grande (sin tope activo en r=0,1).
    # Ronda 0: 4 candidatos * n_0=2  = 8
    # Ronda 1: 2 candidatos * n_1=4  = 8   -> queda 1
    # Total bruto = 16.
    assert queries_formula(4, n=100, n0=2) == 16


def test_tope_n_limita_el_costo_por_ronda():
    # Con n pequeño el tope min(n0*2^r, n) se activa pronto.
    c_size, n, n0 = 8, 3, 2
    # n_r: r0=min(2,3)=2, r1=min(4,3)=3, r2=min(8,3)=3
    # bruto: 8*2 + 4*3 + 2*3 = 16+12+6 = 34
    assert queries_formula(c_size, n, n0) == 34


def test_recupera_buena_calidad_con_optimo_claro():
    # Sin ruido y con un óptimo perfecto alcanzable, el ganador debe ser bueno.
    sim = _sim(seed=5, sizes=(4, 4, 3), n=40, noise_p=0.0)
    _, opt_acc = sim.optimum()
    res = run(sim.space, sim, n=40, counter=sim.counter, rng=np.random.default_rng(5), n0=4)
    # Halving es heurístico: no se exige el óptimo, pero sí calidad razonable.
    assert res.best_acc >= 0.7 * opt_acc


def test_parametros_invalidos():
    sim = _sim(seed=0, sizes=(2, 2), n=5)
    with pytest.raises(ValueError):
        run(sim.space, sim, n=5, counter=sim.counter, n0=0)
    with pytest.raises(ValueError):
        queries_formula(0, n=5, n0=2)
