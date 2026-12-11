"""Algoritmo 2: Successive Halving (Persona B, semana 4).

Idea
----
Parte de los ``|C|`` candidatos y procede por rondas. En la ronda ``r`` hay
``|C_r|`` candidatos vivos; cada uno se evalúa sobre un prefijo creciente de
instancias ``0 .. n_r - 1`` con ``n_r = min(n0 * 2**r, n)``; se ordena por
precisión empírica y se conserva la mejor mitad (techo ``⌈|C_r| / 2⌉``, porque
``|C|`` no es potencia de 2). Se repite hasta que queda un único candidato.

Rondas: ``R = ⌈log2 |C|⌉``.

Conteo de consultas (sección 8: caché de ``(cfg, instance)`` y contar solo la
primera vez)
------------------------------------------------------------------------------
Como ``n_r`` crece y cada ronda reusa el prefijo de instancias de la anterior,
un candidato que sobrevive a la ronda ``r`` ya tenía evaluadas sus primeras
``n_{r-1}`` instancias. Hay entonces dos magnitudes:

* **Costo bruto** (fórmula del enunciado, sección 3):
  ``T_bruto = Σ_{r=0}^{R-1} |C_r| * n_r``.
  Cuenta cada par candidato×instancia de cada ronda como si fuera nuevo.
  ``queries_formula`` lo calcula de forma cerrada, sin ejecutar nada.

* **Costo neto** (lo que marca ``QueryCounter`` con caché): cada par
  ``(cfg, instance)`` se cobra una sola vez. Para un candidato vivo en la ronda
  ``r`` eso son ``n_r - n_{r-1}`` instancias nuevas (``n_{-1} = 0``).
  ``run`` consume exactamente este costo; ``net_queries_formula`` lo reproduce
  de forma cerrada para contrastarlo contra el contador en las pruebas.

Cota de T(n) (semana 4, "con y sin tope")
-----------------------------------------
Sin el tope ``min(., n)`` y suponiendo que la mitad se descarta exacta,
``|C_r| ≈ |C| / 2^r`` y ``n_r = n0 * 2^r``, luego cada ronda cuesta ``≈ |C| * n0``
y hay ``log2 |C|`` rondas: ``T ≈ |C| * n0 * log2 |C|`` (independiente de ``n``).
Con el tope ``n_r ≤ n`` el costo por ronda deja de crecer al alcanzar ``n``.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .counters import QueryCounter
from .oracle import Oracle
from .result import Result
from .space import Config, Space


def instances_at_round(r: int, n0: int, n: int) -> int:
    """Instancias usadas en la ronda ``r``: ``min(n0 * 2**r, n)``."""
    return min(n0 * (2**r), n)


# Alias interno histórico (se mantiene para no tocar el resto del módulo).
_n_r = instances_at_round


def queries_formula(c_size: int, n: int, n0: int) -> int:
    """Costo BRUTO teórico ``Σ_r |C_r| * n_r`` del enunciado (sección 3).

    Reproduce el número de pares candidato×instancia evaluados por ronda SIN
    descontar el caché. ``|C_r|`` sigue la regla del techo ``⌈|C_r| / 2⌉``.
    """
    if c_size < 1:
        raise ValueError("c_size debe ser >= 1")
    total = 0
    vivos = c_size
    r = 0
    while vivos > 1:
        total += vivos * _n_r(r, n0, n)
        vivos = math.ceil(vivos / 2)
        r += 1
    return total


def net_queries_formula(c_size: int, n: int, n0: int) -> int:
    """Costo NETO teórico (con caché): cada par ``(cfg, instance)`` una sola vez.

    Un candidato vivo en la ronda ``r`` solo añade ``n_r - n_{r-1}`` instancias
    nuevas respecto a la ronda anterior (``n_{-1} = 0``). El ganador reporta la
    precisión de su última ronda, sin consultas extra. Caso límite ``|C| == 1``:
    no hay rondas y el único candidato se evalúa sobre ``n``.
    """
    if c_size < 1:
        raise ValueError("c_size debe ser >= 1")
    if c_size == 1:
        return n
    total = 0
    vivos = c_size
    r = 0
    prev_nr = 0
    while vivos > 1:
        nr = _n_r(r, n0, n)
        total += vivos * (nr - prev_nr)
        prev_nr = nr
        vivos = math.ceil(vivos / 2)
        r += 1
    return total


def num_rounds(c_size: int) -> int:
    """Número de rondas ``R = ⌈log2 |C|⌉`` (0 si ``|C| == 1``)."""
    if c_size < 1:
        raise ValueError("c_size debe ser >= 1")
    return math.ceil(math.log2(c_size)) if c_size > 1 else 0


def _accuracy(oracle: Oracle, cfg: Config, n_r: int) -> float:
    """Precisión empírica de ``cfg`` sobre las primeras ``n_r`` instancias."""
    if n_r <= 0:
        return 0.0
    aciertos = sum(1 for i in range(n_r) if oracle.evaluate(cfg, i))
    return aciertos / n_r


def run(
    space: Space,
    oracle: Oracle,
    n: int,
    counter: QueryCounter,
    rng: np.random.Generator | None = None,
    *,
    n0: int = 2,
    regla: int | None = None,
    **params: object,
) -> Result:
    """Ejecuta Successive Halving (eliminación sucesiva).

    Args:
        space: espacio de configuraciones.
        oracle: oráculo a consultar.
        n: número de instancias disponibles (tope de ``n_r``).
        counter: contador de consultas (toda evaluación pasa por él).
        rng: desempata de forma reproducible entre candidatos con igual precisión.
        n0: muestra inicial de instancias en la ronda 0.
        regla: cómo se decide qué pasa de una ronda a la siguiente (sustentación):

            * ``None``: lo entregado. Se conserva la mejor mitad hasta que queda uno.
            * ``1``: al salir de la última ronda, búsqueda local sobre la ganadora:
              se prueba cambiar el índice de UNA ranura; si la precisión sobre las
              ``n`` instancias sube, se acepta, hasta que ningún cambio suba.
            * ``2``: la última ronda conserva las DOS de mayor precisión y se
              devuelve la mejor de esas dos (medidas sobre las ``n`` instancias).
            * ``3``: las configuraciones se parten en dos listas, la eliminación
              corre en cada una y se devuelve la ganadora de mayor precisión.

            Con ``regla`` 1, 2 o 3, ``best_acc`` es la precisión sobre las ``n``.
        **params: ignorados; uniformidad de firma.

    Returns:
        ``Result`` con el candidato superviviente y las métricas. ``nodes_visited``
        cuenta las evaluaciones de candidato; ``nodes_pruned``, los descartados.
    """
    del params
    if n0 < 1:
        raise ValueError("n0 debe ser >= 1")
    if n < 1:
        raise ValueError("n debe ser >= 1")
    if regla not in (None, 1, 2, 3):
        raise ValueError("regla debe ser None, 1, 2 o 3")

    rng = rng if rng is not None else np.random.default_rng()
    inicio = time.perf_counter()

    acc_por_cfg: dict[Config, float] = {}
    nodos = {"visitados": 0, "podados": 0}

    def eliminar(vivos: list[Config], quedan: int = 1) -> list[Config]:
        """Rondas de eliminación hasta que queden ``quedan`` candidatos."""
        r = 0
        while len(vivos) > quedan:
            n_r = _n_r(r, n0, n)
            # Precisión de cada candidato vivo sobre el prefijo 0..n_r-1.
            puntuados: list[tuple[float, float, Config]] = []
            for cfg in vivos:
                acc = _accuracy(oracle, cfg, n_r)
                acc_por_cfg[cfg] = acc  # precisión sobre el mayor n_r que vio el cfg
                nodos["visitados"] += 1
                # Clave de orden: precisión desc, desempate aleatorio reproducible.
                puntuados.append((acc, float(rng.random()), cfg))
            # Conservar la mejor mitad (techo), nunca menos de ``quedan``.
            puntuados.sort(key=lambda t: (t[0], t[1]), reverse=True)
            conservar = max(quedan, math.ceil(len(vivos) / 2))
            nodos["podados"] += len(vivos) - conservar
            vivos = [cfg for _, _, cfg in puntuados[:conservar]]
            r += 1
        return vivos

    def precision_n(cfg: Config) -> float:
        nodos["visitados"] += 1
        return _accuracy(oracle, cfg, n)

    if regla is None:
        best_cfg = eliminar(list(space))[0]
        # El ganador reporta la precisión que ya midió en su última ronda. No se
        # gastan consultas extra: el conteo coincide con net_queries_formula.
        if best_cfg in acc_por_cfg:
            best_acc = acc_por_cfg[best_cfg]
        else:
            # Caso |C| == 1: no hubo rondas; medir sobre n.
            best_acc = _accuracy(oracle, best_cfg, n)

    elif regla == 1:
        best_cfg = eliminar(list(space))[0]
        best_acc = precision_n(best_cfg)
        mejoro = True
        while mejoro:
            mejoro = False
            for s, k_s in enumerate(space.sizes):
                for k in range(k_s):
                    if k == best_cfg[s]:
                        continue
                    vecino = best_cfg[:s] + (k,) + best_cfg[s + 1:]
                    acc = precision_n(vecino)
                    if acc > best_acc:
                        best_cfg, best_acc = vecino, acc
                        mejoro = True

    elif regla == 2:
        finalistas = eliminar(list(space), quedan=2)
        medidas = [(precision_n(cfg), cfg) for cfg in finalistas]
        # Empate: gana la que quedó primera en la última ronda (max es estable).
        best_acc, best_cfg = max(medidas, key=lambda t: t[0])

    else:  # regla == 3
        todos = list(space)
        mitad = len(todos) // 2
        listas = [lista for lista in (todos[:mitad], todos[mitad:]) if lista]
        ganadores = [eliminar(lista)[0] for lista in listas]
        medidas = [(precision_n(cfg), cfg) for cfg in ganadores]
        best_acc, best_cfg = max(medidas, key=lambda t: t[0])

    elapsed = time.perf_counter() - inicio

    return Result(
        best_config=best_cfg,
        best_acc=best_acc,
        queries=counter.queries,
        nodes_visited=nodos["visitados"],
        nodes_pruned=nodos["podados"],
        elapsed_s=elapsed,
    )
