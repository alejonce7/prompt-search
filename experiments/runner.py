"""Núcleo de ejecución de experimentos: corre un algoritmo y produce una fila CSV.

Separa la lógica reutilizable (una ejecución -> una fila con métricas y regret) de
los scripts de barrido. Respeta las convenciones de la sección 8: aleatoriedad por
``numpy.random.Generator`` con semilla explícita, todo el conteo por
``QueryCounter`` y el esquema de CSV acordado.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from src.backtracking import run as run_backtracking
from src.budget import run_adaptive, run_uniform
from src.coordinate import run as run_coordinate
from src.counters import BudgetExceeded, QueryCounter
from src.halving import run as run_halving
from src.result import Result
from src.simulator import Simulator
from src.simulator_dano import DamageSimulator
from src.space import Space
from src.ucb import run as run_ucb

# Esquema del CSV (sección 8). El orden de las columnas es el del archivo.
CSV_FIELDS: tuple[str, ...] = (
    "algorithm",
    "params",
    "seed",
    "n",
    "C_size",
    "d",
    "k_max",
    "budget",
    "queries",
    "time_s",
    "nodes_visited",
    "nodes_pruned",
    "best_config",
    "best_acc",
    "opt_acc",
    "regret",
)

# Un "runner" recibe (space, oracle, n, counter, rng, budget) y devuelve Result.
AlgoRunner = Callable[[Space, Simulator, int, QueryCounter, np.random.Generator, int], Result]


def _r_backtracking(space, oracle, n, counter, rng, budget):
    # El exacto no usa presupuesto (lo encuentra todo); budget se ignora.
    return run_backtracking(space, oracle, n, counter, rng)


class _SinCota:
    """Oculta ``upper_bound`` del oráculo: el backtracking no puede podar.

    Sirve para medir el PEOR caso del Algoritmo 1, ``T = |C| * n`` consultas.
    """

    def __init__(self, oracle):
        self._oracle = oracle

    def evaluate(self, cfg, instance):
        return self._oracle.evaluate(cfg, instance)


def _r_backtracking_sin_poda(space, oracle, n, counter, rng, budget):
    return run_backtracking(space, _SinCota(oracle), n, counter, rng)


def _r_halving(space, oracle, n, counter, rng, budget):
    return run_halving(space, oracle, n, counter, rng, n0=2)


def _r_coordinate(space, oracle, n, counter, rng, budget, n0=5):
    return run_coordinate(space, oracle, n, counter, rng, n0=n0, max_iters=10)


def _r_uniform(space, oracle, n, counter, rng, budget):
    return run_uniform(space, oracle, n, counter, rng, budget=budget)


def _r_adaptive(space, oracle, n, counter, rng, budget):
    return run_adaptive(space, oracle, n, counter, rng, budget=budget, n0=2)


def _r_ucb(space, oracle, n, counter, rng, budget):
    return run_ucb(space, oracle, n, counter, rng, budget=budget)


ALGORITHMS: dict[str, AlgoRunner] = {
    "backtracking": _r_backtracking,
    "backtracking_sin_poda": _r_backtracking_sin_poda,
    "halving": _r_halving,
    "coordinate": _r_coordinate,
    "uniform": _r_uniform,
    "adaptive": _r_adaptive,
    "ucb": _r_ucb,
}


SIMULADORES: dict[str, type[Simulator]] = {
    "dano": DamageSimulator,
    "cobertura": Simulator,
}


@dataclass(frozen=True)
class RunConfig:
    """Parámetros de una sola ejecución del experimento."""

    algorithm: str
    sizes: tuple[int, ...]
    n: int
    seed: int
    budget: int | None
    noise_p: float = 0.05
    # "dano" imita al oráculo real (una opción limpia por ranura, las demás
    # rompen restricciones); "cobertura" es el simulador original.
    modelo: str = "dano"
    # Parámetros extra del algoritmo, p. ej. (("n0", 25),) para coordenadas.
    params: tuple[tuple[str, object], ...] = ()


def run_one(cfg: RunConfig) -> dict[str, object]:
    """Ejecuta una combinación (algoritmo, |C|, n, semilla) y devuelve la fila CSV.

    Calcula ``opt_acc`` con el óptimo conocido del simulador (precisión limpia) y
    ``regret = opt_acc - best_acc``. El presupuesto se impone con un
    ``QueryCounter`` acotado; si el algoritmo intenta pasarse, se captura
    ``BudgetExceeded`` y se reporta lo alcanzado.
    """
    if cfg.algorithm not in ALGORITHMS:
        raise ValueError(f"Algoritmo desconocido: {cfg.algorithm}")

    space = Space(cfg.sizes)
    # Semilla derivada de forma reproducible: el simulador y el algoritmo comparten
    # el mismo generador base por semilla, pero con flujos independientes.
    base = np.random.default_rng(cfg.seed)
    rng_sim, rng_algo = base.spawn(2)

    counter = QueryCounter(budget=cfg.budget)
    if cfg.modelo not in SIMULADORES:
        raise ValueError(f"Modelo de simulador desconocido: {cfg.modelo}")
    sim = SIMULADORES[cfg.modelo](
        space=space,
        n=cfg.n,
        rng=rng_sim,
        counter=counter,
        noise_p=cfg.noise_p,
    )
    _, opt_acc = sim.optimum()

    runner = ALGORITHMS[cfg.algorithm]
    budget_val = cfg.budget if cfg.budget is not None else space.size * cfg.n
    try:
        res = runner(space, sim, cfg.n, counter, rng_algo, budget_val, **dict(cfg.params))
        best_config = res.best_config
        nodes_visited = res.nodes_visited
        nodes_pruned = res.nodes_pruned
        elapsed = res.elapsed_s
        # La CALIDAD comparable es la precisión real de la config elegida sobre las
        # n instancias (precisión limpia del simulador), no la estimación parcial o
        # ruidosa que el algoritmo usó internamente. Así todos los algoritmos se
        # miden en la misma escala que opt_acc y regret = opt_acc - best_acc >= 0.
        best_acc = sim.clean_accuracy(best_config) if best_config else float("nan")
    except BudgetExceeded:
        # El algoritmo tocó el tope: no hay un best fiable; se marca con NaN.
        best_config = ()
        best_acc = float("nan")
        nodes_visited = 0
        nodes_pruned = 0
        elapsed = 0.0

    regret = opt_acc - best_acc if best_acc == best_acc else float("nan")

    return {
        "algorithm": cfg.algorithm,
        "params": ";".join(f"{k}={v}" for k, v in cfg.params),
        "seed": cfg.seed,
        "n": cfg.n,
        "C_size": space.size,
        "d": space.d,
        "k_max": space.k_max,
        "budget": cfg.budget if cfg.budget is not None else "",
        "queries": counter.queries,
        "time_s": round(elapsed, 6),
        "nodes_visited": nodes_visited,
        "nodes_pruned": nodes_pruned,
        "best_config": "-".join(str(x) for x in best_config),
        "best_acc": round(best_acc, 6) if best_acc == best_acc else "",
        "opt_acc": round(opt_acc, 6),
        "regret": round(regret, 6) if regret == regret else "",
    }


def iter_rows(configs: list[RunConfig]) -> list[Mapping[str, object]]:
    """Ejecuta una lista de configuraciones y devuelve sus filas."""
    return [run_one(c) for c in configs]
