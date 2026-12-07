"""Simulador sintético con modelo de DAÑO: imita al oráculo real del curso.

Por qué otro simulador
----------------------
El ``Simulator`` original usa un modelo de *cobertura*: cada opción aporta reglas
y una instancia pasa si la unión de opciones cubre lo que pide. El oráculo real
(``oraculo.py`` del repo del curso) funciona al revés:

* Hay 5 ranuras (rol, estrategia, formato, estilo, cierre) con 8 opciones cada una.
* En cada ranura hay **una sola opción limpia**, que no rompe nada. Las otras son
  directivas sobre la forma de la salida (prefijos, largo, viñetas, mayúsculas,
  sufijos) que **rompen** algunas familias de restricciones del verificador.
* Cada instancia trae 2 o 3 restricciones y se califica **todo-o-nada**.
* Cada ranura ataca una "superficie" de la respuesta y las superficies se
  solapan a medias con la vecina, así que el daño se compone.
* Aun con la configuración ideal el modelo falla muchas instancias (el techo
  real está cerca del 24%): hay instancias que el LLM no logra de todos modos.

Modelo
------
* ``n_familias`` familias de restricciones, repartidas en ``d`` superficies
  (una por ranura).
* Cada ranura ``c`` tiene una opción limpia ``limpia[c]`` (índice al azar, no el
  mismo en todas las ranuras) que no daña nada. Las demás opciones son "pesadas"
  (dos por ranura) o "medias", y dañan familias de su superficie y, con la mitad
  de probabilidad, de la superficie vecina.
* Cada instancia ``i`` exige 2 o 3 familias (``required[i]``) y puede ser
  ``dificil[i]``: el modelo la falla aunque el prompt sea perfecto.
* Sin ruido, ``cfg`` pasa ``i`` si y solo si ``i`` no es difícil y ninguna
  opción de ``cfg`` daña una familia de ``required[i]``.
* El ruido (``noise_p``), el caché por par ``(cfg, instance)`` y el conteo de
  consultas se heredan de ``Simulator``.

Óptimo conocido
---------------
La configuración con todas las opciones limpias no daña ninguna familia, así que
pasa todas las instancias no difíciles. Cualquier otra configuración solo puede
dañar más, nunca menos (el daño es monótono). Por lo tanto la configuración
limpia es óptima y ``optimum()`` la devuelve sin barrer el espacio.

Cota para el backtracking
-------------------------
Con un prefijo fijo, las ranuras restantes pueden elegir su opción limpia, que no
daña nada. Así que la mejor precisión posible bajo el prefijo es la fracción de
instancias no difíciles que el prefijo no daña. Esa cota es exacta en el modelo
sin ruido, luego es admisible y la poda conserva el óptimo.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .simulator import Simulator
from .space import Config


@dataclass
class DamageSimulator(Simulator):
    """Oráculo sintético con modelo de daño (implementa ``Oracle`` y ``BoundOracle``).

    Args (además de los de ``Simulator``; ``m_rules``, ``coverage_p`` y
    ``rules_per_instance`` no se usan aquí):
        n_familias: número de familias de restricciones.
        p_dificil: probabilidad de que una instancia falle aunque el prompt sea ideal.
        p_pesada: probabilidad de que una opción pesada dañe cada familia de su superficie.
        p_media: lo mismo para una opción media.
    """

    n_familias: int = 15
    p_dificil: float = 0.5
    p_pesada: float = 0.7
    p_media: float = 0.3

    limpia: tuple[int, ...] = field(init=False)
    dano: tuple[tuple[frozenset[int], ...], ...] = field(init=False)
    dificil: tuple[bool, ...] = field(init=False)

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError("n debe ser >= 1")
        if self.n_familias < self.space.d:
            raise ValueError("n_familias debe ser >= número de ranuras")
        for nombre in ("noise_p", "p_dificil", "p_pesada", "p_media"):
            if not 0.0 <= getattr(self, nombre) <= 1.0:
                raise ValueError(f"{nombre} debe estar en [0, 1]")

        self._gen_dano()
        self._gen_instancias()
        self._noise_seed = int(self.rng.integers(0, 2**63 - 1))

    # ------------------------------------------------------------------ #
    # Generación del problema
    # ------------------------------------------------------------------ #
    def _superficies(self) -> list[list[int]]:
        """Reparte las familias en ``d`` superficies contiguas (una por ranura)."""
        return [list(map(int, s)) for s in np.array_split(np.arange(self.n_familias), self.space.d)]

    def _gen_dano(self) -> None:
        d = self.space.d
        sup = self._superficies()
        limpia: list[int] = []
        dano: list[tuple[frozenset[int], ...]] = []
        for c, k in enumerate(self.space.sizes):
            idx_limpia = int(self.rng.integers(0, k))
            sucias = [o for o in range(k) if o != idx_limpia]
            pesadas = set(self.rng.choice(sucias, size=min(2, len(sucias)), replace=False).tolist()) if sucias else set()
            propias = sup[c]
            vecina = sup[(c + 1) % d] if d > 1 else []
            opciones: list[frozenset[int]] = []
            for o in range(k):
                if o == idx_limpia:
                    opciones.append(frozenset())
                    continue
                p = self.p_pesada if o in pesadas else self.p_media
                rotas = {f for f in propias if self.rng.random() < p}
                rotas |= {f for f in vecina if self.rng.random() < p / 2}
                if not rotas:  # toda opción no limpia rompe al menos una familia
                    rotas = {int(self.rng.choice(propias))}
                opciones.append(frozenset(rotas))
            limpia.append(idx_limpia)
            dano.append(tuple(opciones))
        self.limpia = tuple(limpia)
        self.dano = tuple(dano)

    def _gen_instancias(self) -> None:
        req: list[frozenset[int]] = []
        dificil: list[bool] = []
        for _ in range(self.n):
            k = int(self.rng.integers(2, 4))  # 2 o 3 restricciones, como el split real
            k = min(k, self.n_familias)
            req.append(frozenset(int(x) for x in self.rng.choice(self.n_familias, size=k, replace=False)))
            dificil.append(bool(self.rng.random() < self.p_dificil))
        self.required = tuple(req)
        self.dificil = tuple(dificil)

    # ------------------------------------------------------------------ #
    # Semántica determinista, trazas y óptimo
    # ------------------------------------------------------------------ #
    def _rotas(self, partial: Config) -> frozenset[int]:
        """Familias que rompen las opciones elegidas en ``partial``."""
        u: frozenset[int] = frozenset()
        for c, o in enumerate(partial):
            u |= self.dano[c][o]
        return u

    def passes_clean(self, cfg: Config, instance: int) -> bool:
        if self.dificil[instance]:
            return False
        return not (self.required[instance] & self._rotas(cfg))

    def violo(self, cfg: Config, instance: int) -> int | None:
        """Familia que tumba la instancia (como ``traza['violo']`` del oráculo real).

        Devuelve la menor familia requerida que alguna opción rompe, ``-1`` si la
        instancia es difícil y no la rompe ninguna opción, o ``None`` si pasa.
        No cuenta consulta.
        """
        rotas = sorted(self.required[instance] & self._rotas(cfg))
        if rotas:
            return rotas[0]
        return -1 if self.dificil[instance] else None

    def upper_bound(self, partial: Config, n: int) -> float:
        if n <= 0:
            return 0.0
        n = min(n, self.n)
        rotas = self._rotas(partial)
        posibles = sum(
            1 for i in range(n) if not self.dificil[i] and not (self.required[i] & rotas)
        )
        return posibles / n

    def optimum(self) -> tuple[Config, float]:
        """La configuración limpia es óptima (ver docstring del módulo)."""
        return self.limpia, self.clean_accuracy(self.limpia)
