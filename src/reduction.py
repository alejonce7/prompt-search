"""Reducción polinomial desde Maximum Coverage (Persona A, semana 6).

Se usa para demostrar la NP-dureza de la versión GENERALIZADA del problema de
búsqueda de prompts, en la que el número de categorías ``d`` es parte de la
entrada (con ``d`` fijo, p. ej. ``d = 5``, el problema es de tiempo constante y no
tiene sentido hablar de dureza).

Maximum Coverage (problema de decisión / optimización)
------------------------------------------------------
Entrada: universo ``U``, familia de subconjuntos ``S = (S_1, ..., S_m)`` con
``S_j ⊆ U``, y un entero ``k``. Objetivo: elegir ``k`` subconjuntos cuya unión
cubra el mayor número de elementos de ``U``.

Construcción (reducción)
------------------------
Dado ``(U, S, k)`` se construye una instancia del problema de prompts:

* ``d = k`` categorías (una por cada subconjunto que hay que elegir).
* Cada categoría tiene ``m`` opciones, las mismas en todas: la opción ``j``
  representa "elegir ``S_j``". Luego ``k_i = m`` para toda categoría.
* Una instancia por cada elemento ``u ∈ U`` (``n = |U|``).
* Semántica OR: una configuración ``cfg = (j_1, ..., j_k)`` PASA la instancia del
  elemento ``u`` si y solo si ``u ∈ S_{j_1} ∪ ... ∪ S_{j_k}`` (algún subconjunto
  elegido lo contiene).

Preservación del objetivo
--------------------------
La precisión empírica de ``cfg`` es ``|cubiertos(cfg)| / |U|``, donde
``cubiertos(cfg) = ∪_c S_{cfg[c]}``. Maximizar la precisión equivale a maximizar
los elementos cubiertos por ``k`` subconjuntos: exactamente Maximum Coverage.
Repetir un subconjunto (``cfg`` con opciones iguales) no aumenta la unión, así que
el óptimo del problema de prompts coincide con el de Maximum Coverage, incluso
permitiendo repetición. La construcción es polinomial: ``k`` categorías de ``m``
opciones y ``|U|`` instancias, más una tabla de pertenencia ``m x |U|``.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from .counters import QueryCounter
from .space import Config, Space


@dataclass
class MaxCoverageInstance:
    """Instancia de Maximum Coverage.

    Attributes:
        universe: elementos del universo ``U`` (se usan sus índices de posición).
        subsets: familia ``S``; cada subconjunto es un conjunto de elementos de U.
        k: número de subconjuntos a elegir.
    """

    universe: tuple[int, ...]
    subsets: tuple[frozenset[int], ...]
    k: int

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError("k debe ser >= 1")
        if not self.subsets:
            raise ValueError("S no puede ser vacío")
        universo = set(self.universe)
        for s in self.subsets:
            if not s <= universo:
                raise ValueError("Todo subconjunto debe estar contenido en U")

    def coverage(self, eleccion: Sequence[int]) -> int:
        """Nº de elementos de U cubiertos al elegir los subconjuntos ``eleccion``."""
        cubiertos: frozenset[int] = frozenset()
        for j in eleccion:
            cubiertos |= self.subsets[j]
        return len(cubiertos)

    def optimum_coverage(self) -> int:
        """Cobertura óptima por fuerza bruta (solo para casos pequeños / pruebas)."""
        from itertools import product

        m = len(self.subsets)
        mejor = 0
        for eleccion in product(range(m), repeat=self.k):
            mejor = max(mejor, self.coverage(eleccion))
        return mejor


@dataclass
class PromptReductionOracle:
    """Oráculo del problema de prompts construido a partir de Maximum Coverage.

    Implementa el ``Protocol Oracle``: ``evaluate(cfg, instance)`` responde si la
    configuración cubre el elemento ``instance``-ésimo del universo, con semántica
    OR. Cada par ``(cfg, instance)`` cuenta UNA consulta la primera vez (caché).
    """

    instance: MaxCoverageInstance
    counter: QueryCounter
    _cache: dict[tuple[Config, int], bool] = field(init=False, default_factory=dict)

    @property
    def space(self) -> Space:
        """Espacio de configuraciones: ``k`` categorías de ``m`` opciones."""
        m = len(self.instance.subsets)
        return Space(tuple(m for _ in range(self.instance.k)))

    @property
    def n(self) -> int:
        """Número de instancias = ``|U|``."""
        return len(self.instance.universe)

    def passes_clean(self, cfg: Config, instance: int) -> bool:
        """Semántica OR determinista: ¿algún subconjunto elegido cubre el elemento?"""
        elemento = self.instance.universe[instance]
        return any(elemento in self.instance.subsets[j] for j in cfg)

    def accuracy(self, cfg: Config) -> float:
        """Precisión = fracción de elementos de U cubiertos por ``cfg``."""
        if self.n == 0:
            return 0.0
        return self.instance.coverage(cfg) / self.n

    def evaluate(self, cfg: Config, instance: int) -> bool:
        """Una consulta: ¿la configuración cubre el elemento ``instance``?"""
        if len(cfg) != self.instance.k:
            raise ValueError(f"cfg debe tener k={self.instance.k} categorías")
        if not 0 <= instance < self.n:
            raise ValueError(f"Instancia fuera de rango: {instance}")

        clave = (cfg, instance)
        cached = self._cache.get(clave)
        if cached is not None:
            return cached

        self.counter.tick()
        resultado = self.passes_clean(cfg, instance)
        self._cache[clave] = resultado
        return resultado


def reduce_max_coverage(
    instance: MaxCoverageInstance,
    counter: QueryCounter | None = None,
) -> PromptReductionOracle:
    """Construye el oráculo de prompts equivalente a la instancia de Max Coverage.

    Returns:
        ``PromptReductionOracle`` cuyo óptimo de precisión por ``k`` opciones
        coincide con la cobertura óptima de ``instance`` dividida por ``|U|``.
    """
    counter = counter if counter is not None else QueryCounter()
    return PromptReductionOracle(instance=instance, counter=counter)
