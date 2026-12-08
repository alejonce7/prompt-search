"""Corre los tres barridos del informe y escribe sus CSV en ``results/``.

Uso (desde la raíz del repo):

    python -m experiments.run_all            # completo (varios minutos)
    python -m experiments.run_all --rapido   # 3 semillas, para probar

Barridos
--------
1. ``crecimiento_C.csv``: |C| ∈ {512, 1024, 2048, 4096, 8192} con n = 100 fijo.
   Mide cómo crecen consultas y tiempo con |C| (validación de T(|C|, n)).
2. ``crecimiento_n.csv``: n ∈ {25, 50, 75, 100, 150} con |C| = 4096 fijo.
   Mide cómo crecen consultas y tiempo con n.
3. ``presupuesto.csv``: |C| = 4096, n = 100 y B = f·|C|·n para varias
   fracciones f. Compara el reparto uniforme contra el adaptativo y UCB1 con el
   mismo B (Algoritmo 4).
4. ``coordenadas_n0.csv``: tamaño REAL (|C| = 32768, n = 100) y descenso de
   coordenadas con N0 ∈ {5, 10, 25, 50, 100} instancias por evaluación: con pocas,
   el todo-o-nada deja muchas configs en 0.0 y el descenso elige mal.
5. ``tamano_real.csv``: todos los algoritmos en el tamaño real del curso
   (|C| = 32768, n = 100, B = 10%), con pocas semillas.

Los barridos 1 y 2 van sin ruido (``noise_p = 0``) para que el exacto tenga
regret 0 y el conteo de consultas sea el de la teoría. El 3 lleva ruido 0.05,
que es lo que hace difícil repartir bien el presupuesto.

El backtracking sin poda (peor caso, |C|·n consultas) es determinista en su
conteo y lento en Python, así que corre con menos semillas.

Todas las corridas fijan su semilla y el CSV guarda todos los parámetros.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from experiments.runner import RunConfig, run_one
from experiments.sweep import SIZES_BY_CSIZE, write_csv

CSIZES = (512, 1024, 2048, 4096, 8192)
NS = (25, 50, 75, 100, 150)
C_FIJO = 4096
N_FIJO = 100
FRACCIONES_B = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4)
C_REAL = 32768
N0S = (5, 10, 25, 50, 100)

ALGOS_CRECIMIENTO = ("backtracking", "backtracking_sin_poda", "halving", "coordinate",
                     "uniform", "adaptive", "ucb")
ALGOS_PRESUPUESTO = ("uniform", "adaptive", "ucb")
CON_PRESUPUESTO = {"uniform", "adaptive", "ucb"}
FRAC_CRECIMIENTO = 0.1  # B = 10% del costo exhaustivo en los barridos 1 y 2


def _semillas(algo: str, n_semillas: int) -> range:
    return range(min(3, n_semillas)) if algo == "backtracking_sin_poda" else range(n_semillas)


def configs_crecimiento(por: str, n_semillas: int) -> list[RunConfig]:
    """``por = "C"`` varía |C| con n fijo; ``por = "n"`` varía n con |C| fijo."""
    puntos = [(c, N_FIJO) for c in CSIZES] if por == "C" else [(C_FIJO, n) for n in NS]
    out: list[RunConfig] = []
    for c_size, n in puntos:
        budget = int(FRAC_CRECIMIENTO * c_size * n)
        for algo in ALGOS_CRECIMIENTO:
            for seed in _semillas(algo, n_semillas):
                out.append(RunConfig(
                    algorithm=algo, sizes=SIZES_BY_CSIZE[c_size], n=n, seed=seed,
                    budget=budget if algo in CON_PRESUPUESTO else None, noise_p=0.0,
                ))
    return out


def configs_presupuesto(n_semillas: int) -> list[RunConfig]:
    out: list[RunConfig] = []
    for f in FRACCIONES_B:
        budget = int(f * C_FIJO * N_FIJO)
        for algo in ALGOS_PRESUPUESTO:
            for seed in range(n_semillas):
                out.append(RunConfig(
                    algorithm=algo, sizes=SIZES_BY_CSIZE[C_FIJO], n=N_FIJO, seed=seed,
                    budget=budget, noise_p=0.05,
                ))
    return out


def configs_coordenadas_n0(n_semillas: int) -> list[RunConfig]:
    return [RunConfig(algorithm="coordinate", sizes=SIZES_BY_CSIZE[C_REAL], n=N_FIJO, seed=seed,
                      budget=None, noise_p=0.05, params=(("n0", n0),))
            for n0 in N0S for seed in range(n_semillas)]


def configs_tamano_real(n_semillas: int) -> list[RunConfig]:
    budget = int(FRAC_CRECIMIENTO * C_REAL * N_FIJO)
    out = []
    for algo in ALGOS_CRECIMIENTO:
        k = 1 if algo == "backtracking_sin_poda" else n_semillas
        for seed in range(k):
            out.append(RunConfig(algorithm=algo, sizes=SIZES_BY_CSIZE[C_REAL], n=N_FIJO, seed=seed,
                                 budget=budget if algo in CON_PRESUPUESTO else None, noise_p=0.0))
    return out


def _correr(nombre: str, configs: list[RunConfig], out_dir: Path) -> None:
    print(f"[{nombre}] {len(configs)} corridas")
    t0 = time.perf_counter()
    filas = []
    for i, cfg in enumerate(configs, 1):
        filas.append(run_one(cfg))
        if i % 100 == 0 or i == len(configs):
            print(f"  {i}/{len(configs)}  ({time.perf_counter() - t0:.0f} s)")
    write_csv(filas, out_dir / f"{nombre}.csv")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--semillas", type=int, default=20)
    parser.add_argument("--rapido", action="store_true", help="3 semillas")
    parser.add_argument("--solo", choices=("crecimiento_C", "crecimiento_n", "presupuesto",
                                           "coordenadas_n0", "tamano_real"))
    args = parser.parse_args(argv)
    n_sem = 3 if args.rapido else args.semillas

    barridos = {
        "crecimiento_C": lambda: configs_crecimiento("C", n_sem),
        "crecimiento_n": lambda: configs_crecimiento("n", n_sem),
        "presupuesto": lambda: configs_presupuesto(n_sem),
        "coordenadas_n0": lambda: configs_coordenadas_n0(n_sem),
        "tamano_real": lambda: configs_tamano_real(min(n_sem, 5)),
    }
    for nombre, hacer in barridos.items():
        if args.solo and nombre != args.solo:
            continue
        _correr(nombre, hacer(), args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
