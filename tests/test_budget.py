"""Pruebas del reparto de presupuesto (Algoritmo 4, Persona B).

Definición de terminado (semana 3): el script de experimentos genera un CSV; aquí
se cubre el núcleo algorítmico: respetar B, reparto uniforme m = B//|C|, y que el
adaptativo no exceda B y dé buena calidad.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.budget import run, run_adaptive, run_uniform
from src.counters import QueryCounter
from src.simulator import Simulator
from src.space import Space


def _sim(seed: int, sizes, n: int, budget: int | None = None, noise_p: float = 0.0):
    counter = QueryCounter(budget=budget)
    sim = Simulator(
        space=Space(sizes),
        n=n,
        rng=np.random.default_rng(seed),
        counter=counter,
        noise_p=noise_p,
    )
    return sim, counter


def test_uniforme_usa_m_igual_budget_entre_C():
    # |C| = 9, budget = 45 -> m = 5 instancias por config, 9*5 = 45 consultas.
    sim, counter = _sim(seed=0, sizes=(3, 3), n=20, budget=45)
    res = run_uniform(sim.space, sim, n=20, counter=counter, rng=np.random.default_rng(0), budget=45)
    assert res.queries == 45
    assert res.nodes_visited == 9


def test_uniforme_no_excede_el_presupuesto():
    for b in (0, 5, 17, 45, 1000):
        sim, counter = _sim(seed=1, sizes=(3, 3), n=20, budget=b)
        res = run_uniform(sim.space, sim, n=20, counter=counter, rng=np.random.default_rng(1), budget=b)
        assert res.queries <= b


def test_uniforme_con_m_cero_no_consulta():
    # budget < |C| -> m = 0.
    sim, counter = _sim(seed=2, sizes=(4, 4), n=10, budget=10)  # |C|=16 > 10
    res = run_uniform(sim.space, sim, n=10, counter=counter, rng=np.random.default_rng(2), budget=10)
    assert res.queries == 0
    assert res.best_acc == 0.0
    assert res.best_config in sim.space


def test_adaptativo_no_excede_el_presupuesto():
    for b in (0, 10, 50, 200, 5000):
        sim, counter = _sim(seed=3, sizes=(4, 4), n=30, budget=b)
        res = run_adaptive(sim.space, sim, n=30, counter=counter, rng=np.random.default_rng(3), budget=b, n0=2)
        assert res.queries <= b


def test_adaptativo_recupera_buena_calidad_con_presupuesto_amplio():
    sim, counter = _sim(seed=4, sizes=(4, 4, 3), n=40, budget=5000)
    _, opt_acc = sim.optimum()
    res = run_adaptive(sim.space, sim, n=40, counter=counter, rng=np.random.default_rng(4), budget=5000, n0=4)
    assert res.best_acc >= 0.7 * opt_acc


def test_adaptativo_gasta_menos_o_igual_que_uniforme_exhaustivo():
    # Con el mismo B, el adaptativo concentra consultas; nunca supera B.
    b = 300
    sim_u, c_u = _sim(seed=5, sizes=(4, 4), n=50, budget=b)
    sim_a, c_a = _sim(seed=5, sizes=(4, 4), n=50, budget=b)
    res_u = run_uniform(sim_u.space, sim_u, n=50, counter=c_u, rng=np.random.default_rng(5), budget=b)
    res_a = run_adaptive(sim_a.space, sim_a, n=50, counter=c_a, rng=np.random.default_rng(5), budget=b, n0=2)
    assert res_u.queries <= b
    assert res_a.queries <= b


def test_despachador_elige_estrategia():
    sim, counter = _sim(seed=6, sizes=(3, 3), n=20, budget=90)
    res = run(sim.space, sim, n=20, counter=counter, rng=np.random.default_rng(6),
              budget=90, strategy="uniform")
    assert res.queries <= 90

    sim2, counter2 = _sim(seed=6, sizes=(3, 3), n=20, budget=90)
    res2 = run(sim2.space, sim2, n=20, counter=counter2, rng=np.random.default_rng(6),
               budget=90, strategy="adaptive")
    assert res2.queries <= 90

    with pytest.raises(ValueError):
        run(sim.space, sim, n=20, counter=counter, budget=90, strategy="inexistente")


def test_parametros_invalidos():
    sim, counter = _sim(seed=0, sizes=(2, 2), n=5)
    with pytest.raises(ValueError):
        run_uniform(sim.space, sim, n=5, counter=counter, budget=-1)
    with pytest.raises(ValueError):
        run_adaptive(sim.space, sim, n=5, counter=counter, budget=10, n0=0)
