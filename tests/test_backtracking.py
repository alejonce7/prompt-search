"""Pruebas del backtracking exacto (Algoritmo 1, semana 3, Persona A).

Definición de terminado: mismo óptimo que fuerza bruta en 100 casos aleatorios.
Se prueba en el régimen determinista (``noise_p = 0``), donde el óptimo empírico
está bien definido y la poda por cota es admisible.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.backtracking import run
from src.counters import QueryCounter
from src.oracle import Config, Oracle
from src.simulator import Simulator
from src.space import Space


def _fuerza_bruta(sim: Simulator) -> tuple[Config, float]:
    """Óptimo por barrido exhaustivo usando la precisión limpia del simulador."""
    mejor_cfg: Config | None = None
    mejor_acc = -1.0
    for cfg in sim.space:
        acc = sim.clean_accuracy(cfg)
        if acc > mejor_acc:
            mejor_acc = acc
            mejor_cfg = cfg
    assert mejor_cfg is not None
    return mejor_cfg, mejor_acc


def _sim(seed: int, sizes, n: int) -> Simulator:
    return Simulator(
        space=Space(sizes),
        n=n,
        rng=np.random.default_rng(seed),
        counter=QueryCounter(),
        noise_p=0.0,
    )


def test_mismo_optimo_que_fuerza_bruta_en_100_casos():
    """100 problemas aleatorios: el backtracking alcanza la precisión óptima."""
    rng_sizes = np.random.default_rng(12345)
    for caso in range(100):
        d = int(rng_sizes.integers(2, 5))            # 2..4 categorías
        sizes = tuple(int(rng_sizes.integers(2, 5)) for _ in range(d))  # 2..4 opciones
        n = int(rng_sizes.integers(5, 30))
        sim = _sim(seed=caso, sizes=sizes, n=n)

        _, opt_acc = _fuerza_bruta(sim)
        res = run(sim.space, sim, n=n, counter=sim.counter)

        # La precisión de la configuración elegida debe igualar el óptimo.
        assert res.best_acc == pytest.approx(opt_acc), (
            f"caso {caso}: sizes={sizes} n={n} best={res.best_acc} opt={opt_acc}"
        )
        # Y debe ser una configuración real con esa precisión.
        assert sim.clean_accuracy(res.best_config) == pytest.approx(opt_acc)


def test_la_poda_ocurre_cuando_hay_cota():
    sim = _sim(seed=7, sizes=(4, 4, 4), n=25)
    res = run(sim.space, sim, n=25, counter=sim.counter)
    # Con cota admisible y un problema no trivial debe podar algún subárbol.
    assert res.nodes_pruned > 0
    assert res.nodes_visited > 0


def test_conteo_de_consultas_coincide_con_pares_evaluados():
    sim = _sim(seed=3, sizes=(2, 3), n=10)
    res = run(sim.space, sim, n=10, counter=sim.counter)
    # Las consultas reportadas son las del contador.
    assert res.queries == sim.counter.queries
    # Nunca más que el costo exhaustivo |C| * n.
    assert res.queries <= sim.space.size * 10


class _OracleSinCota:
    """Envuelve al simulador exponiendo SOLO evaluate (no es BoundOracle)."""

    def __init__(self, sim: Simulator) -> None:
        self._sim = sim

    def evaluate(self, cfg: Config, instance: int) -> bool:
        return self._sim.evaluate(cfg, instance)


def test_exacto_sin_cota_encuentra_el_optimo():
    """Oráculo trivial (cota 1.0): sigue siendo exacto.

    Con cota 1.0 solo se poda tras alcanzar precisión 1.0 (nada puede superarla),
    lo cual es una poda válida; por eso no se exige ``nodes_pruned == 0``.
    """
    sim = _sim(seed=11, sizes=(3, 3, 2), n=15)
    _, opt_acc = _fuerza_bruta(sim)

    oracle: Oracle = _OracleSinCota(sim)
    res = run(sim.space, oracle, n=15, counter=sim.counter)

    assert res.best_acc == pytest.approx(opt_acc)
    assert sim.clean_accuracy(res.best_config) == pytest.approx(opt_acc)
    # Sin cota estructural nunca evalúa más que el costo exhaustivo |C| * n.
    assert res.queries <= sim.space.size * 15


def test_sin_cota_y_optimo_menor_que_uno_evalua_todo_el_espacio():
    """Cota trivial 1.0 con óptimo < 1.0: no hay poda posible; evalúa |C|*n."""
    sim = _sim(seed=0, sizes=(3, 3, 2), n=15)  # óptimo limpio = 0.8 < 1.0
    oracle: Oracle = _OracleSinCota(sim)
    res = run(sim.space, oracle, n=15, counter=sim.counter)

    assert res.best_acc < 1.0
    assert res.nodes_pruned == 0
    assert res.queries == sim.space.size * 15


def test_tiempo_registrado_no_negativo():
    sim = _sim(seed=1, sizes=(2, 2), n=5)
    res = run(sim.space, sim, n=5, counter=sim.counter)
    assert res.elapsed_s >= 0.0
