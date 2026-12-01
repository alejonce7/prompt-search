"""Pruebas de UCB1 (variante adaptativa del Algoritmo 4, semana 7, Persona B).

Cubre: respetar el presupuesto B, agotarlo cuando hay instancias, concentrar
tiradas en los brazos buenos, recuperar buena calidad y el caso B pequeño.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.counters import QueryCounter
from src.simulator import Simulator
from src.space import Config, Space
from src.ucb import run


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


def test_no_excede_el_presupuesto():
    for b in (0, 3, 20, 100, 10000):
        sim, counter = _sim(seed=0, sizes=(3, 3), n=30, budget=b)
        res = run(sim.space, sim, n=30, counter=counter,
                  rng=np.random.default_rng(0), budget=b)
        assert res.queries <= b
        assert res.nodes_visited == res.queries


def test_gasta_todo_el_presupuesto_si_hay_instancias():
    # |C|*n = 9*30 = 270 >= B=100: UCB1 debe agotar B.
    sim, counter = _sim(seed=1, sizes=(3, 3), n=30, budget=100)
    res = run(sim.space, sim, n=30, counter=counter,
              rng=np.random.default_rng(1), budget=100)
    assert res.queries == 100


def test_se_detiene_si_se_acaban_las_instancias():
    # B enorme pero |C|*n pequeño: no puede tirar más de |C|*n veces.
    sim, counter = _sim(seed=2, sizes=(2, 2), n=5, budget=10000)
    res = run(sim.space, sim, n=5, counter=counter,
              rng=np.random.default_rng(2), budget=10000)
    assert res.queries == 4 * 5  # |C| * n


class _OracleBrazos:
    """Oráculo de medias fijas por configuración (sin dependencia de instancia).

    Cada brazo pasa con la probabilidad asociada a su configuración, determinista
    por (cfg, instancia) vía un hash sembrado. Sirve para comprobar que UCB1
    concentra tiradas en el brazo de mayor media.
    """

    def __init__(self, medias: dict[Config, float], seed: int) -> None:
        self._medias = medias
        self._seed = seed

    def evaluate(self, cfg: Config, instance: int) -> bool:
        h = hash((self._seed, cfg, instance)) & (2**63 - 1)
        r = np.random.default_rng(h).random()
        return r < self._medias[cfg]


def test_concentra_tiradas_en_el_mejor_brazo():
    space = Space((2, 2))
    medias = {(0, 0): 0.1, (0, 1): 0.2, (1, 0): 0.3, (1, 1): 0.9}
    oracle = _OracleBrazos(medias, seed=7)
    counter = QueryCounter(budget=400)

    # n grande para no quedarse sin instancias antes de agotar B.
    res = run(space, oracle, n=1000, counter=counter,
              rng=np.random.default_rng(0), budget=400)

    # UCB1 debe identificar (1,1) como mejor.
    assert res.best_config == (1, 1)
    assert res.best_acc > 0.6


def test_recupera_buena_calidad_en_simulador():
    sim, counter = _sim(seed=4, sizes=(3, 3, 2), n=100, budget=2000, noise_p=0.05)
    _, opt_acc = sim.optimum()
    res = run(sim.space, sim, n=100, counter=counter,
              rng=np.random.default_rng(4), budget=2000)
    assert res.best_acc >= 0.6 * opt_acc


def test_parametros_invalidos():
    sim, counter = _sim(seed=0, sizes=(2, 2), n=5, budget=10)
    with pytest.raises(ValueError):
        run(sim.space, sim, n=5, counter=counter, budget=-1)
    with pytest.raises(ValueError):
        run(sim.space, sim, n=0, counter=counter, budget=10)
    with pytest.raises(ValueError):
        run(sim.space, sim, n=5, counter=counter, budget=10, c=-1.0)
