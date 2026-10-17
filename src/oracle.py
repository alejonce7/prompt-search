"""Interfaz común del oráculo: simulador sintético o LLM real."""
from __future__ import annotations

from typing import Protocol

from .space import Config


class Oracle(Protocol):
    def evaluate(self, cfg: Config, instance: int) -> bool:
        """True si la configuración cumple todas las reglas en la instancia.

        Cada llamada debe contar como UNA consulta (usar QueryCounter).
        """
        ...
