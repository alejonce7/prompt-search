"""Algoritmo 1: backtracking con poda por cota superior (Persona A, semana 3).

Asigna las categorías en orden (``0, 1, ..., d-1``). En cada nodo interno calcula
una cota superior optimista de la precisión alcanzable al completar las
categorías restantes (vía ``BoundOracle.upper_bound``) y poda el subárbol si esa
cota no mejora la mejor precisión encontrada hasta el momento. En cada hoja
(configuración completa) mide la precisión empírica consultando al oráculo.

Complejidad (sección 3 del contexto):
* Peor caso (sin poda efectiva): evalúa las ``|C|`` configuraciones sobre ``n``
  instancias, ``T = O(|C| * n)`` consultas.
* Es lineal en ``|C|``, pero ``|C| = ∏ k_i`` es exponencial en el número de
  categorías ``d``.

Si el oráculo no implementa ``BoundOracle`` se usa la cota trivial ``1.0``: el
algoritmo sigue siendo exacto (encuentra el mismo óptimo que fuerza bruta) pero
no poda.

Admisibilidad de la poda y ruido
--------------------------------
La cota optimista se calcula sobre la semántica *determinista* del problema
(cobertura sin ruido). La poda es admisible (no descarta el óptimo) cuando la
precisión que se optimiza también es la determinista, es decir con
``noise_p = 0``. Ese es el régimen del algoritmo "exacto" y el usado para probar
la equivalencia con fuerza bruta. Con ruido el óptimo empírico deja de estar bien
definido (depende de los flips), por lo que el exacto se evalúa sin ruido.

Métricas registradas: consultas (``QueryCounter``), nodos visitados y podados.
"""
from __future__ import annotations

import time

import numpy as np

from .counters import QueryCounter
from .oracle import BoundOracle, Oracle
from .result import Result
from .space import Config, Space


def _empirical_accuracy(oracle: Oracle, cfg: Config, n: int) -> float:
    """Precisión empírica de ``cfg``: fracción de instancias que pasa el oráculo.

    Consume hasta ``n`` consultas (con caché del oráculo); por eso pasa por el
    contador dentro de ``oracle.evaluate``.
    """
    if n <= 0:
        return 0.0
    aciertos = sum(1 for i in range(n) if oracle.evaluate(cfg, i))
    return aciertos / n


def run(
    space: Space,
    oracle: Oracle,
    n: int,
    counter: QueryCounter,
    rng: np.random.Generator | None = None,
    **params: object,
) -> Result:
    """Ejecuta el backtracking exacto con poda por cota superior.

    Args:
        space: espacio de configuraciones.
        oracle: oráculo a consultar (idealmente también ``BoundOracle``).
        n: número de instancias sobre el que se mide la precisión.
        counter: contador de consultas (toda evaluación pasa por él vía el oráculo).
        rng: no se usa (el algoritmo es determinista); se acepta por uniformidad
            de la firma ``run`` de la sección 8.
        **params: ignorados; presentes por uniformidad de firma.

    Returns:
        ``Result`` con la mejor configuración, su precisión y las métricas.
    """
    del rng, params  # firma uniforme; este algoritmo es determinista.

    tiene_cota = isinstance(oracle, BoundOracle)
    inicio = time.perf_counter()

    best_cfg: Config | None = None
    best_acc = -1.0
    nodos_visitados = 0
    nodos_podados = 0

    prefijo: list[int] = []

    def expandir(nivel: int) -> None:
        nonlocal best_cfg, best_acc, nodos_visitados, nodos_podados

        if nivel == space.d:
            cfg: Config = tuple(prefijo)
            acc = _empirical_accuracy(oracle, cfg, n)
            if acc > best_acc:
                best_acc = acc
                best_cfg = cfg
            return

        for opcion in range(space.sizes[nivel]):
            prefijo.append(opcion)
            nodos_visitados += 1

            # Cota optimista del subárbol bajo este prefijo (sin consumir consultas).
            cota = oracle.upper_bound(tuple(prefijo), n) if tiene_cota else 1.0
            # Poda: si ni en el mejor caso supera a la mejor solución, descartar.
            # Se usa > estricto para no podar empates (preserva exactitud).
            if best_cfg is not None and cota <= best_acc:
                nodos_podados += 1
                prefijo.pop()
                continue

            expandir(nivel + 1)
            prefijo.pop()

    expandir(0)
    elapsed = time.perf_counter() - inicio

    assert best_cfg is not None, "El espacio no puede estar vacío"
    return Result(
        best_config=best_cfg,
        best_acc=best_acc,
        queries=counter.queries,
        nodes_visited=nodos_visitados,
        nodes_pruned=nodos_podados,
        elapsed_s=elapsed,
    )
