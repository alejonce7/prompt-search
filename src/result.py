"""Resultado común que devuelven todos los algoritmos de búsqueda.

La firma acordada (sección 8 del contexto) es:
    run(space, oracle, n, counter, rng, **params) -> Result
con los campos de métricas que luego se vuelcan al CSV de ``results/``.
"""
from __future__ import annotations

from dataclasses import dataclass

from .space import Config


@dataclass(frozen=True)
class Result:
    """Salida de un algoritmo de búsqueda.

    Attributes:
        best_config: mejor configuración encontrada.
        best_acc: precisión empírica (medida con el oráculo) de ``best_config``.
        queries: consultas al oráculo consumidas (= ``counter.queries``).
        nodes_visited: nodos del árbol de búsqueda visitados (algoritmos de árbol).
        nodes_pruned: nodos podados por cota (0 si el algoritmo no poda).
        elapsed_s: tiempo real de ejecución en segundos (``time.perf_counter``).
    """

    best_config: Config
    best_acc: float
    queries: int
    nodes_visited: int = 0
    nodes_pruned: int = 0
    elapsed_s: float = 0.0
