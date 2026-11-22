"""Simulador sintético del oráculo (Persona A, semana 2).

Modelo de cobertura con ruido
-----------------------------
El simulador genera un problema de prompts con óptimo conocido, para poder medir
calidad y *regret* sin un LLM real:

* Hay ``m_rules`` reglas atómicas, numeradas ``0..m_rules-1``.
* Cada instancia ``i`` (de ``n`` instancias) exige un subconjunto de reglas
  ``R_i`` (su "conjunto requerido").
* Cada opción ``o`` de cada categoría ``c`` *cubre* un subconjunto de reglas
  ``cover[c][o]``.
* Una configuración ``cfg`` cubre la unión de lo que cubren sus opciones:
  ``U(cfg) = ∪_c cover[c][cfg[c]]``.
* En ausencia de ruido, la configuración **pasa** la instancia ``i`` si y solo si
  ``R_i ⊆ U(cfg)`` (semántica de cobertura por unión descrita en la sección 5 del
  contexto del proyecto).
* El ruido ``noise_p`` modela fallos aleatorios del oráculo: con probabilidad
  ``noise_p`` el resultado determinista se invierte. El ruido es *determinista por
  par* ``(cfg, instance)`` dada la semilla, de modo que repetir la misma consulta
  devuelve siempre lo mismo (coherente con el cacheo de ``(cfg, instance)`` que
  exige la sección 8).

Óptimo conocido
---------------
La precisión *limpia* (sin ruido) de una configuración es la fracción de
instancias que satisface por cobertura. El simulador la calcula de forma exacta
y exhaustiva (sin pasar por el contador, porque es información del problema, no
una consulta al oráculo) y expone ``best_config`` / ``opt_acc``. Esto permite que
los algoritmos de búsqueda se comparen contra el óptimo real.

Conteo de consultas
-------------------
``evaluate(cfg, instance)`` es UNA consulta. Se cachea el par ``(cfg, instance)``
y solo la **primera** vez se invoca ``counter.tick()`` (sección 8). Así el conteo
de ``QueryCounter`` coincide con el número de pares distintos evaluados, que es lo
que miden las fórmulas de T(n).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .counters import QueryCounter
from .space import Config, Space


@dataclass
class Simulator:
    """Oráculo sintético con óptimo conocido (implementa el Protocol ``Oracle``).

    Args:
        space: espacio de configuraciones.
        n: número de instancias.
        rng: generador de aleatoriedad (semilla explícita; sección 8).
        counter: contador de consultas; toda evaluación pasa por ``tick()``.
        m_rules: número de reglas atómicas del problema.
        noise_p: probabilidad de invertir el resultado determinista (ruido).
        coverage_p: probabilidad de que una opción cubra cada regla al generarse.
        rules_per_instance: número de reglas requeridas por cada instancia.
    """

    space: Space
    n: int
    rng: np.random.Generator
    counter: QueryCounter
    m_rules: int = 12
    noise_p: float = 0.05
    coverage_p: float = 0.35
    rules_per_instance: int = 3

    # Estado generado en __post_init__.
    cover: tuple[tuple[frozenset[int], ...], ...] = field(init=False)
    required: tuple[frozenset[int], ...] = field(init=False)
    _cache: dict[tuple[Config, int], bool] = field(init=False, default_factory=dict)
    _noise_seed: int = field(init=False)

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError("n debe ser >= 1")
        if self.m_rules < 1:
            raise ValueError("m_rules debe ser >= 1")
        if not 0.0 <= self.noise_p <= 1.0:
            raise ValueError("noise_p debe estar en [0, 1]")
        if not 0.0 <= self.coverage_p <= 1.0:
            raise ValueError("coverage_p debe estar en [0, 1]")
        if not 1 <= self.rules_per_instance <= self.m_rules:
            raise ValueError("rules_per_instance debe estar en [1, m_rules]")

        self._gen_coverage()
        self._gen_instances()
        # Semilla fija para el ruido determinista por par (cfg, instance).
        self._noise_seed = int(self.rng.integers(0, 2**63 - 1))

    # ------------------------------------------------------------------ #
    # Generación del problema
    # ------------------------------------------------------------------ #
    def _gen_coverage(self) -> None:
        """Genera ``cover[c][o]``: reglas que cubre cada opción de cada categoría."""
        cover: list[tuple[frozenset[int], ...]] = []
        for k in self.space.sizes:
            opciones: list[frozenset[int]] = []
            for _ in range(k):
                mask = self.rng.random(self.m_rules) < self.coverage_p
                reglas = frozenset(int(r) for r in np.flatnonzero(mask))
                opciones.append(reglas)
            cover.append(tuple(opciones))
        self.cover = tuple(cover)

    def _gen_instances(self) -> None:
        """Genera el conjunto requerido ``R_i`` de cada instancia.

        Para garantizar que el problema sea satisfacible (que exista al menos una
        configuración con cobertura total posible), las reglas requeridas se
        eligen del conjunto de reglas *alcanzables*: la unión de todo lo que puede
        cubrir alguna opción.
        """
        alcanzables = sorted(set().union(*(frozenset().union(*cat) for cat in self.cover)))
        if not alcanzables:
            # Ninguna opción cubre nada: toda instancia con reglas sería imposible.
            self.required = tuple(frozenset() for _ in range(self.n))
            return
        pool = np.array(alcanzables, dtype=int)
        k = min(self.rules_per_instance, pool.size)
        req: list[frozenset[int]] = []
        for _ in range(self.n):
            elegidas = self.rng.choice(pool, size=k, replace=False)
            req.append(frozenset(int(x) for x in elegidas))
        self.required = tuple(req)

    # ------------------------------------------------------------------ #
    # Semántica determinista (sin ruido) y óptimo
    # ------------------------------------------------------------------ #
    def _union(self, cfg: Config) -> frozenset[int]:
        """Reglas cubiertas por la configuración (unión de sus opciones)."""
        u: frozenset[int] = frozenset()
        for c, o in enumerate(cfg):
            u |= self.cover[c][o]
        return u

    def passes_clean(self, cfg: Config, instance: int) -> bool:
        """Resultado determinista, sin ruido: ``R_i ⊆ U(cfg)``. No cuenta consulta."""
        return self.required[instance] <= self._union(cfg)

    def clean_accuracy(self, cfg: Config) -> float:
        """Precisión limpia (fracción de instancias satisfechas sin ruido).

        No consume presupuesto: es información del problema, no una consulta.
        """
        if self.n == 0:
            return 0.0
        aciertos = sum(1 for i in range(self.n) if self.passes_clean(cfg, i))
        return aciertos / self.n

    def _reachable_from(self, start: int) -> frozenset[int]:
        """Reglas que podrían cubrir las categorías ``start..d-1`` (cualquier opción)."""
        u: frozenset[int] = frozenset()
        for c in range(start, self.space.d):
            for reglas in self.cover[c]:
                u |= reglas
        return u

    def upper_bound(self, partial: Config, n: int) -> float:
        """Cota superior optimista de la precisión bajo el prefijo ``partial``.

        Reglas garantizadas por el prefijo más las *potencialmente* alcanzables
        por las categorías restantes. Una instancia solo puede llegar a pasar si
        su conjunto requerido cabe en esa unión optimista. La cota es admisible:
        toda hoja real cubre un subconjunto de lo potencial, luego nunca pasa más
        instancias que las que esta cota cuenta.

        No consume presupuesto (es estructura del problema, no una consulta).
        """
        if n <= 0:
            return 0.0
        n = min(n, self.n)
        garantizado: frozenset[int] = frozenset()
        for c, o in enumerate(partial):
            garantizado |= self.cover[c][o]
        potencial = garantizado | self._reachable_from(len(partial))
        posibles = sum(1 for i in range(n) if self.required[i] <= potencial)
        return posibles / n

    def optimum(self) -> tuple[Config, float]:
        """Devuelve ``(best_config, opt_acc)`` por barrido exhaustivo sin ruido.

        Es O(|C|·n) y se usa solo para medir *regret*; no pasa por el contador.
        """
        best_cfg: Config | None = None
        best_acc = -1.0
        for cfg in self.space:
            acc = self.clean_accuracy(cfg)
            if acc > best_acc:
                best_acc = acc
                best_cfg = cfg
        assert best_cfg is not None
        return best_cfg, best_acc

    # ------------------------------------------------------------------ #
    # Interfaz de oráculo (con ruido y conteo)
    # ------------------------------------------------------------------ #
    def _noise_flip(self, cfg: Config, instance: int) -> bool:
        """True si el ruido debe invertir el resultado de este par (determinista)."""
        if self.noise_p <= 0.0:
            return False
        # Generador local sembrado con (semilla, hash del par): reproducible y
        # estable entre llamadas, sin estado global.
        h = hash((self._noise_seed, cfg, instance)) & (2**63 - 1)
        local = np.random.default_rng(h)
        return bool(local.random() < self.noise_p)

    def evaluate(self, cfg: Config, instance: int) -> bool:
        """Una consulta al oráculo: ¿la configuración pasa la instancia?

        Cuenta exactamente UNA consulta la primera vez que se evalúa el par
        ``(cfg, instance)``; las repeticiones devuelven el valor cacheado sin
        volver a invocar ``counter.tick()`` (sección 8).
        """
        if cfg not in self.space:
            raise ValueError(f"Configuración fuera del espacio: {cfg}")
        if not 0 <= instance < self.n:
            raise ValueError(f"Instancia fuera de rango: {instance}")

        clave = (cfg, instance)
        cached = self._cache.get(clave)
        if cached is not None:
            return cached

        self.counter.tick()
        resultado = self.passes_clean(cfg, instance)
        if self._noise_flip(cfg, instance):
            resultado = not resultado
        self._cache[clave] = resultado
        return resultado
