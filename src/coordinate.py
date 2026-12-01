"""Algoritmo 3: descenso de coordenadas (Persona B, semana 5).

Idea
----
Parte de una configuración inicial y mejora una categoría (coordenada) a la vez:
fija las otras ``d-1`` categorías, evalúa todas las opciones de la categoría
actual con ``n0`` instancias, se queda con la mejor y pasa a la siguiente. Un
*barrido* recorre las ``d`` categorías una vez; se hacen hasta ``max_iters``
barridos o hasta que un barrido completo no mejora (convergencia a un óptimo
local respecto a cambios de una sola coordenada).

Complejidad (sección 3 del contexto)
------------------------------------
Cada barrido evalúa ``Σ_i k_i`` opciones, cada una con ``n0`` instancias:
``T = O(I · Σ_i k_i · n0) ≈ O(I · k_max · n0 · d)`` consultas, donde ``I`` es el
número de barridos efectivos. Es independiente de ``|C|`` (no lo recorre).

Riesgo: óptimos locales
-----------------------
Si las categorías no son independientes (la cobertura de una instancia exige una
*combinación* concreta de opciones de dos o más categorías), ningún cambio de una
sola coordenada mejora desde ciertas configuraciones, aunque exista una mejor.
El descenso se queda atrapado. El contraejemplo está en las pruebas.

Conteo: toda evaluación pasa por el ``QueryCounter`` (caché de ``(cfg, instance)``).
Por eso reevaluar la opción actual de una categoría no cuesta consultas nuevas.
"""
from __future__ import annotations

import time

import numpy as np

from .counters import QueryCounter
from .oracle import Oracle
from .result import Result
from .space import Config, Space


def _accuracy(oracle: Oracle, cfg: Config, n_eval: int) -> float:
    """Precisión empírica de ``cfg`` sobre las primeras ``n_eval`` instancias."""
    if n_eval <= 0:
        return 0.0
    aciertos = sum(1 for i in range(n_eval) if oracle.evaluate(cfg, i))
    return aciertos / n_eval


def run(
    space: Space,
    oracle: Oracle,
    n: int,
    counter: QueryCounter,
    rng: np.random.Generator | None = None,
    *,
    n0: int = 2,
    max_iters: int = 10,
    start: Config | None = None,
    **params: object,
) -> Result:
    """Ejecuta el descenso de coordenadas.

    Args:
        n0: instancias usadas para evaluar cada opción (muestra por coordenada).
        max_iters: número máximo de barridos completos sobre las ``d`` categorías.
        start: configuración inicial; si es ``None`` se elige una al azar con ``rng``.
        **params: ignorados; uniformidad de firma.

    Returns:
        ``Result`` con el óptimo local alcanzado. ``nodes_visited`` cuenta las
        evaluaciones de opción (candidatas probadas); ``nodes_pruned`` queda en 0
        (este algoritmo no poda).
    """
    del params
    if n0 < 1:
        raise ValueError("n0 debe ser >= 1")
    if n < 1:
        raise ValueError("n debe ser >= 1")
    if max_iters < 1:
        raise ValueError("max_iters debe ser >= 1")

    rng = rng if rng is not None else np.random.default_rng()
    n_eval = min(n0, n)
    inicio = time.perf_counter()

    # Configuración inicial.
    if start is not None:
        if start not in space:
            raise ValueError(f"start fuera del espacio: {start}")
        actual = list(start)
    else:
        actual = [int(rng.integers(0, k)) for k in space.sizes]

    visitados = 0
    best_acc = _accuracy(oracle, tuple(actual), n_eval)

    for _ in range(max_iters):
        mejoro_en_barrido = False
        for c in range(space.d):
            mejor_opcion = actual[c]
            mejor_acc_c = best_acc
            for opcion in range(space.sizes[c]):
                if opcion == actual[c]:
                    continue  # la opción actual ya está medida en best_acc
                candidata = actual.copy()
                candidata[c] = opcion
                acc = _accuracy(oracle, tuple(candidata), n_eval)
                visitados += 1
                if acc > mejor_acc_c:
                    mejor_acc_c = acc
                    mejor_opcion = opcion
            if mejor_opcion != actual[c]:
                actual[c] = mejor_opcion
                best_acc = mejor_acc_c
                mejoro_en_barrido = True
        if not mejoro_en_barrido:
            break  # óptimo local: ningún cambio de una coordenada mejora.

    elapsed = time.perf_counter() - inicio
    return Result(
        best_config=tuple(actual),
        best_acc=best_acc,
        queries=counter.queries,
        nodes_visited=visitados,
        nodes_pruned=0,
        elapsed_s=elapsed,
    )
