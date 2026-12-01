"""Variante adaptativa del Algoritmo 4: UCB1 (bandidos multi-brazo).

Persona B, semana 7. Reparte un presupuesto ``B`` de consultas entre las ``|C|``
configuraciones tratando cada una como un *brazo* de un bandido:

* Tirar el brazo ``cfg`` = evaluarlo en una instancia nueva; la recompensa es
  binaria (``1`` si pasa, ``0`` si no).
* Índice UCB1 del brazo: ``media_i + c * sqrt(ln(t) / s_i)``, con ``s_i`` tiradas
  del brazo ``i``, ``t`` tiradas totales y ``c`` el peso de exploración
  (``sqrt(2)`` por defecto). Se elige en cada paso el brazo de mayor índice.
* Un brazo se tira con instancias frescas ``0, 1, 2, ...``; al agotar las ``n``
  instancias ese brazo ya no puede tirarse más (su media queda fija). Así cada
  par ``(cfg, instance)`` se consulta una sola vez (caché, sección 8) y el conteo
  del ``QueryCounter`` coincide con las tiradas realizadas.

Coste: exactamente ``min(B, |C| * n)`` consultas (se detiene al agotar ``B`` o al
quedarse sin instancias frescas en todos los brazos).

Frente al reparto uniforme (``budget.run_uniform``), UCB1 concentra las tiradas en
las configuraciones prometedoras con el mismo ``B`` (comparación de la sección 11).
"""
from __future__ import annotations

import math
import time

import numpy as np

from .counters import BudgetExceeded, QueryCounter
from .oracle import Oracle
from .result import Result
from .space import Config, Space


def run(
    space: Space,
    oracle: Oracle,
    n: int,
    counter: QueryCounter,
    rng: np.random.Generator | None = None,
    *,
    budget: int,
    c: float = math.sqrt(2.0),
    **params: object,
) -> Result:
    """Ejecuta UCB1 sobre las configuraciones como brazos.

    Args:
        budget: presupuesto total ``B`` de consultas (tiradas).
        c: peso de exploración del índice UCB1.
        **params: ignorados; uniformidad de firma.

    Returns:
        ``Result`` con la configuración de mayor media empírica. ``nodes_visited``
        cuenta las tiradas (consultas) realizadas; ``nodes_pruned`` queda en 0.
    """
    del params
    if budget < 0:
        raise ValueError("budget debe ser >= 0")
    if n < 1:
        raise ValueError("n debe ser >= 1")
    if c < 0:
        raise ValueError("c debe ser >= 0")

    rng = rng if rng is not None else np.random.default_rng()
    inicio = time.perf_counter()

    brazos: list[Config] = list(space)
    m = len(brazos)
    sumas = np.zeros(m, dtype=float)      # recompensa acumulada por brazo
    tiradas = np.zeros(m, dtype=int)      # s_i: nº de tiradas del brazo i
    siguiente = np.zeros(m, dtype=int)    # próxima instancia fresca del brazo i
    total = 0                             # t: tiradas totales

    def _tirar(i: int) -> bool:
        """Evalúa el brazo ``i`` en su siguiente instancia fresca. Cuenta 1 consulta."""
        nonlocal total
        inst = int(siguiente[i])
        ok = oracle.evaluate(brazos[i], inst)
        siguiente[i] += 1
        sumas[i] += 1.0 if ok else 0.0
        tiradas[i] += 1
        total += 1
        return ok

    def _hay_instancias(i: int) -> bool:
        return siguiente[i] < n

    presupuesto_restante = budget
    try:
        # Fase de arranque: una tirada por brazo (hasta donde alcance B).
        for i in range(m):
            if presupuesto_restante <= 0:
                break
            if not _hay_instancias(i):
                continue
            _tirar(i)
            presupuesto_restante -= 1

        # Fase UCB1: elegir el brazo de mayor índice mientras quede B e instancias.
        while presupuesto_restante > 0:
            # Candidatos: brazos con instancias frescas disponibles.
            disponibles = [i for i in range(m) if _hay_instancias(i)]
            if not disponibles:
                break

            # Índice UCB1. Un brazo sin tiradas (no arrancado por falta de B al
            # inicio) tiene prioridad infinita para explorarse primero.
            ln_t = math.log(total) if total > 0 else 0.0
            mejor_i = -1
            mejor_indice = -math.inf
            mejor_desempate = -1.0
            for i in disponibles:
                if tiradas[i] == 0:
                    indice = math.inf
                else:
                    media = sumas[i] / tiradas[i]
                    indice = media + c * math.sqrt(ln_t / tiradas[i])
                desempate = float(rng.random())
                if indice > mejor_indice or (indice == mejor_indice and desempate > mejor_desempate):
                    mejor_indice, mejor_desempate, mejor_i = indice, desempate, i

            _tirar(mejor_i)
            presupuesto_restante -= 1
    except BudgetExceeded:
        # Salvaguarda: el contador impone el tope duro aunque la cuenta local falle.
        pass

    # Mejor brazo por media empírica (entre los que tienen al menos una tirada).
    with np.errstate(invalid="ignore", divide="ignore"):
        medias = np.where(tiradas > 0, sumas / np.maximum(tiradas, 1), -1.0)
    best_i = int(np.argmax(medias))
    best_acc = float(medias[best_i]) if tiradas[best_i] > 0 else 0.0

    elapsed = time.perf_counter() - inicio
    return Result(
        best_config=brazos[best_i],
        best_acc=max(best_acc, 0.0),
        queries=counter.queries,
        nodes_visited=int(total),
        nodes_pruned=0,
        elapsed_s=elapsed,
    )
