"""Espacio de configuraciones C = producto cartesiano de las categorías.

Una configuración es una tupla de índices de opción, una por categoría,
p. ej. (2, 0, 5, 1, 3).

El problema real (repo del curso, ``oraculo.py``) tiene 5 ranuras de 8 opciones:
``REAL_SIZES = (8, 8, 8, 8, 8)``, |C| = 8^5 = 32768 (x3 si se incluye la
temperatura). Los tamaños (4, 6, 8, 5, 4), |C| = 3840, eran el supuesto inicial
del enunciado y se conservan en algunas pruebas.
"""
from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product

# Orden de las ranuras del oráculo real (``oraculo.RANURAS``).
CATEGORY_NAMES = ("rol", "estrategia", "formato", "estilo", "cierre")

# Tamaños reales: 8 opciones por ranura, una sola "limpia" en cada una.
REAL_SIZES: tuple[int, ...] = (8, 8, 8, 8, 8)

Config = tuple[int, ...]


@dataclass(frozen=True)
class Space:
    sizes: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.sizes or any(k < 1 for k in self.sizes):
            raise ValueError("Cada categoría debe tener al menos una opción")

    @property
    def d(self) -> int:
        """Número de categorías."""
        return len(self.sizes)

    @property
    def size(self) -> int:
        """|C| = producto de los tamaños de categoría."""
        return math.prod(self.sizes)

    @property
    def k_max(self) -> int:
        return max(self.sizes)

    def __iter__(self) -> Iterator[Config]:
        return product(*(range(k) for k in self.sizes))

    def __contains__(self, cfg: object) -> bool:
        return (
            isinstance(cfg, tuple)
            and len(cfg) == self.d
            and all(isinstance(x, int) and 0 <= x < k for x, k in zip(cfg, self.sizes))
        )

    def index(self, cfg: Config) -> int:
        """Posición de cfg en el orden lexicográfico (base mixta)."""
        if cfg not in self:
            raise ValueError(f"Configuración fuera del espacio: {cfg}")
        idx = 0
        for x, k in zip(cfg, self.sizes):
            idx = idx * k + x
        return idx

    def config(self, idx: int) -> Config:
        """Inversa de index()."""
        if not 0 <= idx < self.size:
            raise ValueError(f"Índice fuera de rango: {idx}")
        out = []
        for k in reversed(self.sizes):
            idx, r = divmod(idx, k)
            out.append(r)
        return tuple(reversed(out))
