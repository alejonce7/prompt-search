"""Algoritmo 3: descenso de coordenadas (Persona B, semana 5).

Idea
----
Parte de una configuración inicial y mejora una categoría (coordenada) a la vez:
fija las otras ``d-1`` categorías, evalúa todas las opciones de la categoría
actual con ``n0`` instancias, se queda con la mejor y pasa a la siguiente. Un
*barrido* recorre las ``d`` categorías una vez; se hacen hasta ``max_iters``
barridos o hasta que un barrido completo no mejora (convergencia a un óptimo
local respecto a cambios de una sola coordenada).

Complejidad (sección 3 del contexto)
------------------------------------
Cada barrido evalúa ``Σ_i k_i`` opciones, cada una con ``n0`` instancias:
``T = O(I · Σ_i k_i · n0) ≈ O(I · k_max · n0 · d)`` consultas, donde ``I`` es el
número de barridos efectivos. Es independiente de ``|C|`` (no lo recorre).

Riesgo: óptimos locales
-----------------------
Si las categorías no son independientes (la cobertura de una instancia exige una
*combinación* concreta de opciones de dos o más categorías), ningún cambio de una
sola coordenada mejora desde ciertas configuraciones, aunque exista una mejor.
El descenso se queda atrapado. El contraejemplo está en las pruebas.

Sustentación individual (variante 2): parámetro ``regla``
---------------------------------------------------------
La función que elige el índice de la ranura en turno es ``elegir_indice``. Según
la guía de sustentación, recibe un parámetro ``regla`` (1, 2 o 3) con tres
variantes de cómo se decide el siguiente candidato:

* ``regla = 1`` — tras cada barrido se prueba un índice nuevo en CUALQUIER ranura
  (no solo la del turno); si la precisión sube, se acepta.
* ``regla = 2`` — en cada ranura se guardan los DOS mejores índices y se siguen
  los dos caminos (búsqueda en haz de ancho 2); se devuelve el mejor.
* ``regla = 3`` — las ranuras se parten en DOS grupos; la búsqueda corre en cada
  grupo con el otro fijo; se devuelve la mejor configuración.

``regla = None`` (por defecto) mantiene el descenso de coordenadas clásico, para
no alterar el resto del repositorio ni las pruebas existentes.

Conteo: toda evaluación pasa por el ``QueryCounter`` (caché de ``(cfg, instance)``).
Por eso reevaluar la opción actual de una categoría no cuesta consultas nuevas.
"""
from __future__ import annotations

import time

import numpy as np

from .counters import QueryCounter
from .oracle import Oracle
from .result import Result
from .space import Config, Space


def _accuracy(oracle: Oracle, cfg: Config, n_eval: int) -> float:
    """Precisión empírica de ``cfg`` sobre las primeras ``n_eval`` instancias."""
    if n_eval <= 0:
        return 0.0
    aciertos = sum(1 for i in range(n_eval) if oracle.evaluate(cfg, i))
    return aciertos / n_eval


def elegir_indice(
    oracle: Oracle,
    actual: list[int],
    c: int,
    space: Space,
    n_eval: int,
    best_acc: float,
) -> tuple[int, float]:
    """Elige el mejor índice para la ranura ``c`` dejando las demás fijas.

    Esta es la función que la sustentación pide modificar: con las otras ranuras
    fijas, prueba todas las opciones de la ranura ``c`` y devuelve ``(mejor_opcion,
    mejor_acc)``. No cambia ``actual``.
    """
    mejor_opcion = actual[c]
    mejor_acc = best_acc
    for opcion in range(space.sizes[c]):
        if opcion == actual[c]:
            continue  # la opción actual ya está medida en best_acc
        candidata = actual.copy()
        candidata[c] = opcion
        acc = _accuracy(oracle, tuple(candidata), n_eval)
        if acc > mejor_acc:
            mejor_acc = acc
            mejor_opcion = opcion
    return mejor_opcion, mejor_acc


def _dos_mejores_indices(
    oracle: Oracle,
    actual: list[int],
    c: int,
    space: Space,
    n_eval: int,
) -> list[tuple[int, float]]:
    """Los DOS índices de mayor precisión para la ranura ``c`` (regla 2).

    Devuelve hasta dos pares ``(indice, acc)`` ordenados de mayor a menor acc.
    """
    puntuados: list[tuple[int, float]] = []
    for opcion in range(space.sizes[c]):
        candidata = actual.copy()
        candidata[c] = opcion
        acc = _accuracy(oracle, tuple(candidata), n_eval)
        puntuados.append((opcion, acc))
    puntuados.sort(key=lambda t: t[1], reverse=True)
    return puntuados[:2]


def _descenso_simple(
    oracle: Oracle,
    space: Space,
    actual: list[int],
    rangos: list[int],
    n_eval: int,
    max_iters: int,
) -> tuple[list[int], float, int]:
    """Descenso de coordenadas clásico sobre las ranuras de ``rangos``.

    Usa ``elegir_indice`` para cada ranura. Devuelve ``(config, acc, evaluadas)``.
    """
    visitados = 0
    best_acc = _accuracy(oracle, tuple(actual), n_eval)
    for _ in range(max_iters):
        mejoro = False
        for c in rangos:
            mejor_opcion, mejor_acc = elegir_indice(
                oracle, actual, c, space, n_eval, best_acc
            )
            visitados += space.sizes[c] - 1
            if mejor_opcion != actual[c]:
                actual[c] = mejor_opcion
                best_acc = mejor_acc
                mejoro = True
        if not mejoro:
            break
    return actual, best_acc, visitados


def run(
    space: Space,
    oracle: Oracle,
    n: int,
    counter: QueryCounter,
    rng: np.random.Generator | None = None,
    *,
    n0: int = 2,
    max_iters: int = 10,
    start: Config | None = None,
    regla: int | None = None,
    **params: object,
) -> Result:
    """Ejecuta el descenso de coordenadas (variante 2).

    Args:
        n0: instancias usadas para evaluar cada opción (muestra por coordenada).
        max_iters: número máximo de barridos completos sobre las ``d`` categorías.
        start: configuración inicial; si es ``None`` se elige una al azar con ``rng``.
        regla: 1, 2 o 3 para las variantes de la sustentación; ``None`` = clásico.
        **params: ignorados; uniformidad de firma.

    Returns:
        ``Result`` con el óptimo local alcanzado. ``nodes_visited`` cuenta las
        evaluaciones de opción; ``nodes_pruned`` queda en 0 (no poda).
    """
    del params
    if n0 < 1:
        raise ValueError("n0 debe ser >= 1")
    if n < 1:
        raise ValueError("n debe ser >= 1")
    if max_iters < 1:
        raise ValueError("max_iters debe ser >= 1")
    if regla is not None and regla not in (1, 2, 3):
        raise ValueError("regla debe ser 1, 2, 3 o None")

    rng = rng if rng is not None else np.random.default_rng()
    n_eval = min(n0, n)
    inicio = time.perf_counter()

    if start is not None:
        if start not in space:
            raise ValueError(f"start fuera del espacio: {start}")
        inicial = list(start)
    else:
        inicial = [int(rng.integers(0, k)) for k in space.sizes]

    if regla == 2:
        best_config, best_acc, visitados = _run_regla2(
            oracle, space, inicial, n_eval, max_iters
        )
    elif regla == 3:
        best_config, best_acc, visitados = _run_regla3(
            oracle, space, inicial, n_eval, max_iters
        )
    else:
        # Clásico (regla None) y regla 1 comparten el descenso base; la regla 1
        # añade un pulido global al final.
        actual, best_acc, visitados = _descenso_simple(
            oracle, space, inicial, list(range(space.d)), n_eval, max_iters
        )
        if regla == 1:
            actual, best_acc, extra = _pulido_global(
                oracle, space, actual, n_eval, best_acc
            )
            visitados += extra
        best_config = tuple(actual)

    elapsed = time.perf_counter() - inicio
    return Result(
        best_config=tuple(best_config),
        best_acc=best_acc,
        queries=counter.queries,
        nodes_visited=visitados,
        nodes_pruned=0,
        elapsed_s=elapsed,
    )


def _pulido_global(
    oracle: Oracle,
    space: Space,
    actual: list[int],
    n_eval: int,
    best_acc: float,
) -> tuple[list[int], float, int]:
    """Regla 1: tras el descenso, probar un índice nuevo en CUALQUIER ranura.

    Repite mientras algún cambio de una sola ranura (en todo el espacio de
    ranuras) mejore la precisión. Es un pulido que no se limita a la ranura en
    turno, a diferencia del barrido normal.
    """
    visitados = 0
    mejoro = True
    while mejoro:
        mejoro = False
        mejor_c, mejor_opcion, mejor_acc = -1, -1, best_acc
        for c in range(space.d):
            opcion, acc = elegir_indice(oracle, actual, c, space, n_eval, best_acc)
            visitados += space.sizes[c] - 1
            if acc > mejor_acc:
                mejor_c, mejor_opcion, mejor_acc = c, opcion, acc
        if mejor_c >= 0:
            actual[mejor_c] = mejor_opcion
            best_acc = mejor_acc
            mejoro = True
    return actual, best_acc, visitados


def _run_regla2(
    oracle: Oracle,
    space: Space,
    inicial: list[int],
    n_eval: int,
    max_iters: int,
) -> tuple[Config, float, int]:
    """Regla 2: en cada ranura guardar los DOS mejores índices y seguir ambos.

    Búsqueda en haz (beam) de ancho 2: en cada ranura, cada configuración viva se
    expande a sus dos mejores índices; se conservan las dos mejores configuraciones
    globales y se continúa. Se devuelve la mejor al final.
    """
    visitados = 0
    # Haz inicial: una sola configuración.
    haz: list[tuple[list[int], float]] = [
        (inicial.copy(), _accuracy(oracle, tuple(inicial), n_eval))
    ]
    for _ in range(max_iters):
        mejor_antes = max(acc for _, acc in haz)
        for c in range(space.d):
            candidatos: list[tuple[list[int], float]] = []
            for cfg, _ in haz:
                for opcion, acc in _dos_mejores_indices(oracle, cfg, c, space, n_eval):
                    visitados += 1
                    nueva = cfg.copy()
                    nueva[c] = opcion
                    candidatos.append((nueva, acc))
            # Conservar las dos mejores configuraciones (sin duplicados).
            candidatos.sort(key=lambda t: t[1], reverse=True)
            haz = _sin_duplicados(candidatos)[:2]
        mejor_ahora = max(acc for _, acc in haz)
        if mejor_ahora <= mejor_antes:
            break  # un barrido completo no mejoró: converge.
    mejor_cfg, mejor_acc = max(haz, key=lambda t: t[1])
    return tuple(mejor_cfg), mejor_acc, visitados


def _run_regla3(
    oracle: Oracle,
    space: Space,
    inicial: list[int],
    n_eval: int,
    max_iters: int,
) -> tuple[Config, float, int]:
    """Regla 3: partir las ranuras en DOS grupos; buscar en cada uno con el otro fijo.

    El grupo A son las primeras ⌈d/2⌉ ranuras; el grupo B, el resto. Se corre el
    descenso simple sobre A (con B fijo), luego sobre B (con A ya mejorado). Se
    devuelve la configuración final.
    """
    mitad = (space.d + 1) // 2
    grupo_a = list(range(mitad))
    grupo_b = list(range(mitad, space.d))

    actual = inicial.copy()
    actual, _, vis_a = _descenso_simple(oracle, space, actual, grupo_a, n_eval, max_iters)
    actual, best_acc, vis_b = _descenso_simple(oracle, space, actual, grupo_b, n_eval, max_iters)
    return tuple(actual), best_acc, vis_a + vis_b


def _sin_duplicados(
    candidatos: list[tuple[list[int], float]],
) -> list[tuple[list[int], float]]:
    """Quita configuraciones repetidas conservando el orden (mejor primero)."""
    vistos: set[tuple[int, ...]] = set()
    out: list[tuple[list[int], float]] = []
    for cfg, acc in candidatos:
        clave = tuple(cfg)
        if clave not in vistos:
            vistos.add(clave)
            out.append((cfg, acc))
    return out
