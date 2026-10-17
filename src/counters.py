"""Contador de consultas al oráculo (la 'operación' cuyo costo se analiza)."""
from __future__ import annotations


class BudgetExceeded(RuntimeError):
    pass


class QueryCounter:
    def __init__(self, budget: int | None = None) -> None:
        self.budget = budget
        self.queries = 0

    def tick(self, k: int = 1) -> None:
        if self.budget is not None and self.queries + k > self.budget:
            raise BudgetExceeded(f"Presupuesto {self.budget} excedido")
        self.queries += k

    @property
    def remaining(self) -> int | None:
        return None if self.budget is None else self.budget - self.queries
