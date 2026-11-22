"""Pruebas del simulador sintético (semana 2, Persona A).

Definición de terminado: recupera la mejor configuración conocida en un caso
pequeño. Además se verifican las invariantes de la sección 8: conteo por
``QueryCounter``, cacheo de pares ``(cfg, instance)``, determinismo sin ruido y
reproducibilidad del ruido.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.counters import QueryCounter
from src.simulator import Simulator
from src.space import Space


def make_sim(seed: int, sizes=(3, 3), n=20, **kw) -> Simulator:
    rng = np.random.default_rng(seed)
    counter = QueryCounter()
    return Simulator(space=Space(sizes), n=n, rng=rng, counter=counter, **kw)


def test_recupera_el_optimo_en_caso_pequeno():
    """Fuerza bruta SIN ruido debe reencontrar el óptimo que reporta el simulador."""
    sim = make_sim(seed=0, sizes=(3, 4), n=30, noise_p=0.0)
    best_cfg, opt_acc = sim.optimum()

    # Barrido independiente con la precisión limpia: mismo óptimo.
    mejor_acc = max(sim.clean_accuracy(c) for c in sim.space)
    assert opt_acc == pytest.approx(mejor_acc)
    assert sim.clean_accuracy(best_cfg) == pytest.approx(opt_acc)
    # Ninguna configuración supera el óptimo.
    assert all(sim.clean_accuracy(c) <= opt_acc + 1e-12 for c in sim.space)


def test_optimo_es_satisfacible():
    """El generador asegura que exista una configuración con precisión alta."""
    sim = make_sim(seed=1, sizes=(4, 4, 3), n=40, noise_p=0.0)
    _, opt_acc = sim.optimum()
    assert opt_acc > 0.0


def test_cada_par_cuenta_una_consulta():
    sim = make_sim(seed=2, sizes=(2, 2), n=5)
    cfg = (0, 0)
    for i in range(5):
        sim.evaluate(cfg, i)
    assert sim.counter.queries == 5


def test_cacheo_no_recuenta_pares_repetidos():
    sim = make_sim(seed=3, sizes=(2, 2), n=5)
    cfg = (1, 1)
    primero = sim.evaluate(cfg, 0)
    for _ in range(10):
        repetido = sim.evaluate(cfg, 0)
        assert repetido == primero
    assert sim.counter.queries == 1


def test_sin_ruido_evaluate_coincide_con_semantica_limpia():
    sim = make_sim(seed=4, sizes=(3, 3), n=25, noise_p=0.0)
    for cfg in sim.space:
        for i in range(sim.n):
            assert sim.evaluate(cfg, i) == sim.passes_clean(cfg, i)


def test_ruido_es_reproducible_entre_simuladores_con_misma_semilla():
    a = make_sim(seed=7, sizes=(3, 3), n=25, noise_p=0.3)
    b = make_sim(seed=7, sizes=(3, 3), n=25, noise_p=0.3)
    for cfg in a.space:
        for i in range(a.n):
            assert a.evaluate(cfg, i) == b.evaluate(cfg, i)


def test_respeta_presupuesto():
    rng = np.random.default_rng(9)
    counter = QueryCounter(budget=3)
    sim = Simulator(space=Space((2, 2)), n=10, rng=rng, counter=counter, noise_p=0.0)
    from src.counters import BudgetExceeded

    sim.evaluate((0, 0), 0)
    sim.evaluate((0, 0), 1)
    sim.evaluate((0, 0), 2)
    with pytest.raises(BudgetExceeded):
        sim.evaluate((0, 0), 3)


def test_parametros_invalidos_rechazados():
    rng = np.random.default_rng(0)
    counter = QueryCounter()
    with pytest.raises(ValueError):
        Simulator(space=Space((2, 2)), n=0, rng=rng, counter=counter)
    with pytest.raises(ValueError):
        Simulator(space=Space((2, 2)), n=5, rng=rng, counter=counter, noise_p=1.5)
    with pytest.raises(ValueError):
        Simulator(space=Space((2, 2)), n=5, rng=rng, counter=counter, rules_per_instance=0)
