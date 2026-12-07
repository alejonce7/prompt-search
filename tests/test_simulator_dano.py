"""Pruebas del simulador con modelo de daño (imita al oráculo real)."""
from __future__ import annotations

import numpy as np
import pytest

from src import backtracking, coordinate
from src.counters import QueryCounter
from src.simulator_dano import DamageSimulator
from src.space import REAL_SIZES, Space


def make(seed: int, sizes=(8, 8, 8), n=40, **kw) -> DamageSimulator:
    return DamageSimulator(
        space=Space(sizes), n=n, rng=np.random.default_rng(seed), counter=QueryCounter(), **kw
    )


def test_una_sola_opcion_limpia_por_ranura():
    sim = make(0, sizes=REAL_SIZES, n=10)
    for c, opciones in enumerate(sim.dano):
        limpias = [o for o, rotas in enumerate(opciones) if not rotas]
        assert limpias == [sim.limpia[c]]


def test_la_config_limpia_es_el_optimo_exhaustivo():
    sim = make(1, sizes=(4, 3, 4), n=50, noise_p=0.0)
    cfg, acc = sim.optimum()
    assert cfg == sim.limpia
    assert all(sim.clean_accuracy(c) <= acc + 1e-12 for c in sim.space)


def test_cota_es_admisible():
    sim = make(2, sizes=(4, 4, 3), n=30, noise_p=0.0)
    for cfg in sim.space:
        for largo in range(sim.space.d + 1):
            assert sim.upper_bound(cfg[:largo], sim.n) >= sim.clean_accuracy(cfg) - 1e-12


def test_backtracking_encuentra_el_optimo_y_poda():
    sim = make(3, sizes=(8, 8, 8, 8), n=30, noise_p=0.0)
    res = backtracking.run(sim.space, sim, sim.n, sim.counter)
    _, opt = sim.optimum()
    assert res.best_acc == pytest.approx(opt)
    assert res.nodes_pruned > 0
    # Con poda consulta mucho menos que la fuerza bruta |C|·n.
    assert sim.counter.queries < sim.space.size * sim.n


def test_instancias_con_2_o_3_restricciones_y_techo_menor_que_1():
    sim = make(4, sizes=REAL_SIZES, n=200, noise_p=0.0, p_dificil=0.5)
    assert {len(r) for r in sim.required} <= {2, 3}
    _, opt = sim.optimum()
    assert 0.3 < opt < 0.7


def test_violo_imita_las_trazas():
    sim = make(5, sizes=(8, 8), n=30, noise_p=0.0)
    cfg = (sim.limpia[0], (sim.limpia[1] + 1) % 8)
    for i in range(sim.n):
        v = sim.violo(cfg, i)
        assert (v is None) == sim.passes_clean(cfg, i)
        if v is not None and v >= 0:
            assert v in sim.required[i]


def test_coordenadas_sube_desde_una_config_sucia():
    sim = make(6, sizes=REAL_SIZES, n=60, noise_p=0.0)
    inicio = tuple((x + 1) % 8 for x in sim.limpia)
    res = coordinate.run(sim.space, sim, sim.n, sim.counter, start=inicio, n0=60, max_iters=5)
    assert sim.clean_accuracy(res.best_config) > sim.clean_accuracy(inicio)
