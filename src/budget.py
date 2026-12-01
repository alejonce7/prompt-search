"""Algoritmo 4: reparto de presupuesto, uniforme vs adaptativo (Persona B).

Dado un presupuesto total de ``B`` consultas, ¿cómo repartirlo entre las ``|C|``
configuraciones para elegir la mejor?

* **Uniforme** (``run_uniform``): ``m = B // |C|`` consultas por configuración, las
  mismas instancias ``0 .. m-1`` para todas. Se elige la de mayor precisión
  empírica. Si ``m`` es pequeño la varianza es alta (pocas instancias por config)
  y con ``m = 0`` (``B < |C|``) no alcanza ni para una consulta por config.
* **Adaptativo** (``run_adaptive``): da más consultas a las prometedoras. Se
  implementa como *Successive Halving acotado por B*: se corren rondas de halving
  mientras el presupuesto lo permita; al agotarse ``B`` se decide con lo medido.
  La variante UCB1 vive en ``ucb.py`` (sección 3 del contexto).

Ambos comparten la firma ``run(...)`` (sección 8) y cuentan toda evaluación por el
``QueryCounter``, que además impone el tope duro ``B`` (lanza ``BudgetExceeded``).
"""
from __future__ import annotations

import math
import time

import numpy as np

from .counters import BudgetExceeded, QueryCounter
from .halving import instances_at_round
from .oracle import Oracle
from .result import Result
from .space import Config, Space


def _accuracy_capped(
    oracle: Oracle,
    cfg: Config,
    n_eval: int,
) -> tuple[int, int]:
    """Evalúa ``cfg`` en las instancias ``0 .. n_eval-1``; para si no hay presupuesto.

    Returns:
        ``(aciertos, evaluadas)`` con ``evaluadas <= n_eval`` (menos si ``B`` se
        agota a mitad de camino).
    """
    aciertos = 0
    evaluadas = 0
    for i in range(n_eval):
        try:
            ok = oracle.evaluate(cfg, i)
        except BudgetExceeded:
            break
        evaluadas += 1
        if ok:
            aciertos += 1
    return aciertos, evaluadas


def run_uniform(
    space: Space,
    oracle: Oracle,
    n: int,
    counter: QueryCounter,
    rng: np.random.Generator | None = None,
    *,
    budget: int,
    **params: object,
) -> Result:
    """Reparto uniforme: ``m = budget // |C|`` instancias por configuración.

    Args:
        budget: presupuesto total ``B`` de consultas.

    Returns:
        ``Result`` con la configuración de mayor precisión empírica. ``best_acc``
        se mide sobre las ``m`` instancias usadas (0 si ``m == 0``).
    """
    del params
    if budget < 0:
        raise ValueError("budget debe ser >= 0")
    if n < 1:
        raise ValueError("n debe ser >= 1")

    rng = rng if rng is not None else np.random.default_rng()
    inicio = time.perf_counter()

    c_size = space.size
    m = min(budget // c_size, n) if c_size > 0 else 0

    best_cfg: Config | None = None
    best_acc = -1.0
    best_tie = -1.0
    visitados = 0

    for cfg in space:
        visitados += 1
        if m == 0:
            # Sin presupuesto para evaluar: la precisión es indefinida -> 0.
            acc = 0.0
        else:
            aciertos, evaluadas = _accuracy_capped(oracle, cfg, m)
            acc = aciertos / evaluadas if evaluadas > 0 else 0.0
        tie = float(rng.random())
        if acc > best_acc or (acc == best_acc and tie > best_tie):
            best_acc, best_tie, best_cfg = acc, tie, cfg

    assert best_cfg is not None
    elapsed = time.perf_counter() - inicio
    return Result(
        best_config=best_cfg,
        best_acc=max(best_acc, 0.0),
        queries=counter.queries,
        nodes_visited=visitados,
        nodes_pruned=0,
        elapsed_s=elapsed,
    )


def run_adaptive(
    space: Space,
    oracle: Oracle,
    n: int,
    counter: QueryCounter,
    rng: np.random.Generator | None = None,
    *,
    budget: int,
    n0: int = 2,
    **params: object,
) -> Result:
    """Reparto adaptativo: Successive Halving acotado por ``budget``.

    Corre rondas de halving (descarta la peor mitad por ronda) mientras el gasto
    acumulado no supere ``budget``. Si una ronda no cabe entera, se decide con la
    información ya medida. Da más consultas a las configuraciones que sobreviven.

    Args:
        budget: presupuesto total ``B`` de consultas.
        n0: muestra inicial por configuración en la ronda 0.
    """
    del params
    if budget < 0:
        raise ValueError("budget debe ser >= 0")
    if n < 1:
        raise ValueError("n debe ser >= 1")
    if n0 < 1:
        raise ValueError("n0 debe ser >= 1")

    rng = rng if rng is not None else np.random.default_rng()
    inicio = time.perf_counter()

    vivos: list[Config] = list(space)
    acc_por_cfg: dict[Config, float] = {}
    visitados = 0
    podados = 0
    r = 0
    gastado = 0  # consultas NETAS ya cobradas (prefijo de instancias reusado).

    while len(vivos) > 1:
        n_r = instances_at_round(r, n0, n)
        # Costo neto de esta ronda: cada vivo añade (n_r - n_{r-1}) instancias.
        n_prev = instances_at_round(r - 1, n0, n) if r > 0 else 0
        nuevas_por_cfg = n_r - n_prev
        costo_ronda = len(vivos) * nuevas_por_cfg
        if gastado + costo_ronda > budget:
            break  # no cabe otra ronda completa; decidir con lo medido.

        puntuados: list[tuple[float, float, Config]] = []
        for cfg in vivos:
            aciertos, _ = _accuracy_capped(oracle, cfg, n_r)
            acc = aciertos / n_r if n_r > 0 else 0.0
            acc_por_cfg[cfg] = acc
            visitados += 1
            puntuados.append((acc, float(rng.random()), cfg))

        gastado += costo_ronda
        puntuados.sort(key=lambda t: (t[0], t[1]), reverse=True)
        conservar = math.ceil(len(vivos) / 2)
        podados += len(vivos) - conservar
        vivos = [cfg for _, _, cfg in puntuados[:conservar]]
        r += 1

    # Ganador: mejor precisión medida; si nunca se midió nada (budget ínfimo),
    # el primero del orden actual.
    if acc_por_cfg:
        best_cfg = max(vivos, key=lambda c: acc_por_cfg.get(c, -1.0))
        best_acc = acc_por_cfg.get(best_cfg, 0.0)
    else:
        best_cfg = vivos[0]
        best_acc = 0.0

    elapsed = time.perf_counter() - inicio
    return Result(
        best_config=best_cfg,
        best_acc=best_acc,
        queries=counter.queries,
        nodes_visited=visitados,
        nodes_pruned=podados,
        elapsed_s=elapsed,
    )


def run(
    space: Space,
    oracle: Oracle,
    n: int,
    counter: QueryCounter,
    rng: np.random.Generator | None = None,
    *,
    budget: int,
    strategy: str = "uniform",
    **params: object,
) -> Result:
    """Despachador: elige ``strategy`` entre ``"uniform"`` y ``"adaptive"``."""
    if strategy == "uniform":
        return run_uniform(space, oracle, n, counter, rng, budget=budget, **params)
    if strategy == "adaptive":
        return run_adaptive(space, oracle, n, counter, rng, budget=budget, **params)
    raise ValueError(f"strategy desconocida: {strategy!r}")
