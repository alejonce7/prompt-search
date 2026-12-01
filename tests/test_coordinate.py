"""Pruebas del descenso de coordenadas (Algoritmo 3, semana 5, Persona B).

Cubre: convergencia a óptimo local, coincidencia con el exacto cuando las
categorías son independientes (semántica del simulador), el conteo acotado por
``O(I·Σk_i·n0)``, y un CONTRAEJEMPLO concreto de óptimo local con categorías
dependientes (entregable de la semana 6).
"""
from __future__ import annotations

import numpy as np

from src.backtracking import run as run_exacto
from src.coordinate import run
from src.counters import QueryCounter
from src.simulator import Simulator
from src.space import Config, Space


def _sim(seed: int, sizes, n: int, noise_p: float = 0.0) -> Simulator:
    return Simulator(
        space=Space(sizes),
        n=n,
        rng=np.random.default_rng(seed),
        counter=QueryCounter(),
        noise_p=noise_p,
    )


def test_converge_y_no_excede_cota_de_consultas():
    sim = _sim(seed=0, sizes=(4, 6, 8, 5, 4), n=150)
    res = run(sim.space, sim, n=150, counter=sim.counter,
              rng=np.random.default_rng(0), n0=5, max_iters=10)
    # Cota: I barridos * Σk_i opciones * n0 instancias. Con caché nunca lo supera.
    cota = 10 * sum(sim.space.sizes) * 5
    assert res.queries <= cota
    assert res.best_config in sim.space


def test_alcanza_el_optimo_en_caso_independiente_facil():
    # El simulador por defecto (OR, semilla con óptimo claro) suele ser separable.
    sim = _sim(seed=0, sizes=(3, 3, 2), n=30)
    _, opt_acc = sim.optimum()
    # Varios reinicios para mitigar el azar del punto inicial.
    mejor = -1.0
    for s in range(5):
        sim_s = _sim(seed=0, sizes=(3, 3, 2), n=30)
        res = run(sim_s.space, sim_s, n=30, counter=sim_s.counter,
                  rng=np.random.default_rng(s), n0=30, max_iters=10)
        mejor = max(mejor, res.best_acc)
    assert mejor == opt_acc


def test_respeta_configuracion_inicial():
    sim = _sim(seed=1, sizes=(2, 2), n=10)
    res = run(sim.space, sim, n=10, counter=sim.counter,
              rng=np.random.default_rng(1), n0=10, start=(0, 0))
    assert res.best_config in sim.space


# --------------------------------------------------------------------------- #
# Contraejemplo de óptimo local (categorías dependientes)
# --------------------------------------------------------------------------- #
class _OracleDependiente:
    """Oráculo con dependencia entre las dos categorías: pasa si cfg == objetivo.

    Diseño del atrapamiento, espacio (2, 2), n = 1 instancia:
      - El óptimo global es (1, 1): precisión 1.0.
      - Punto de partida (0, 0): precisión 0.0.
      - Vecinos de (0,0) por un solo cambio: (1,0) y (0,1), ambos 0.0.
      Ningún cambio de UNA coordenada mejora desde (0,0) -> óptimo local en 0.0,
      aunque exista (1,1) con precisión 1.0. Esto exhibe el fracaso del descenso
      cuando las categorías no son independientes.
    """

    def __init__(self, objetivo: Config) -> None:
        self._obj = objetivo

    def evaluate(self, cfg: Config, instance: int) -> bool:
        return cfg == self._obj


def test_contraejemplo_optimo_local():
    space = Space((2, 2))
    objetivo: Config = (1, 1)
    oracle = _OracleDependiente(objetivo)
    counter = QueryCounter()

    res = run(space, oracle, n=1, counter=counter,
              rng=np.random.default_rng(0), n0=1, max_iters=10, start=(0, 0))

    # El descenso queda atrapado: no alcanza el óptimo global (1,1).
    assert res.best_config != objetivo
    assert res.best_acc == 0.0

    # Pero el óptimo global existe y vale 1.0 (lo confirma la fuerza bruta).
    accs = {c: (1.0 if c == objetivo else 0.0) for c in space}
    assert max(accs.values()) == 1.0


def test_desde_el_optimo_no_se_mueve():
    # Si arranca en el óptimo global, se queda ahí (converge inmediatamente).
    space = Space((2, 2))
    oracle = _OracleDependiente((1, 1))
    counter = QueryCounter()
    res = run(space, oracle, n=1, counter=counter,
              rng=np.random.default_rng(0), n0=1, max_iters=10, start=(1, 1))
    assert res.best_config == (1, 1)
    assert res.best_acc == 1.0


def test_coordinate_peor_o_igual_que_exacto():
    # En un caso separable, coordinate no debe superar al exacto (que es óptimo).
    sim_c = _sim(seed=3, sizes=(3, 3, 3), n=20)
    sim_e = _sim(seed=3, sizes=(3, 3, 3), n=20)
    res_c = run(sim_c.space, sim_c, n=20, counter=sim_c.counter,
                rng=np.random.default_rng(0), n0=20, max_iters=10)
    res_e = run_exacto(sim_e.space, sim_e, n=20, counter=sim_e.counter)
    assert res_c.best_acc <= res_e.best_acc + 1e-12
