"""Interfaz común del oráculo: simulador sintético o LLM real."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from .space import Config


class Oracle(Protocol):
    def evaluate(self, cfg: Config, instance: int) -> bool:
        """True si la configuración cumple todas las reglas en la instancia.

        Cada llamada debe contar como UNA consulta (usar QueryCounter).
        """
        ...


@runtime_checkable
class BoundOracle(Protocol):
    """Oráculo que además expone una cota superior optimista SIN consultar.

    El backtracking exacto (Algoritmo 1) necesita, en cada nodo parcial del
    árbol, una cota superior de la precisión alcanzable al completar las
    categorías restantes. Esa cota es información estructural del problema
    (p. ej. qué reglas puede llegar a cubrir cada categoría), NO una consulta al
    oráculo, por lo que NO debe incrementar ``QueryCounter``.

    Un oráculo que no implemente este protocolo fuerza al backtracking a usar la
    cota trivial 1.0 (sigue siendo exacto, pero sin poda efectiva).
    """

    def upper_bound(self, partial: Config, n: int) -> float:
        """Cota superior optimista de la precisión para toda hoja bajo ``partial``.

        Args:
            partial: prefijo de configuración con las primeras ``len(partial)``
                categorías ya asignadas (las restantes quedan libres).
            n: número de instancias sobre el que se mide la precisión.

        Returns:
            Valor en [0, 1] que ninguna configuración completa compatible con
            ``partial`` puede superar. Debe ser *admisible* (nunca subestimar la
            precisión real) para que la poda preserve la exactitud.
        """
        ...
