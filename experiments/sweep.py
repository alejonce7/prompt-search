"""Barrido experimental: ejecuta los algoritmos sobre el simulador y escribe CSV.

Uso (desde la raíz del repo, con el entorno activado):

    python -m experiments.sweep --out results/sweep.csv

Barridos por defecto (sección 11 del contexto):
* ``|C| ∈ {512, 1024, 2048, 4096, 8192}`` vía familias de tamaños con ``d = 5``
  y opciones de a 8, como el oráculo real (|C| real = 8^5 = 32768).
* ``n ∈ {25, 50, 75, 100, 150}`` (al menos 5 valores; el lote real de búsqueda es 100).
* ``--modelo dano`` (por defecto) imita al oráculo real; ``cobertura`` es el original.
* 20 semillas por punto (configurable; la sección pide 20-30).

Para que el barrido completo sea ejecutable en minutos, los valores por defecto
son modestos; se pueden ampliar por línea de comandos. Cada ejecución fija su
semilla y el CSV guarda todos los parámetros (CONTRIBUTING, punto 5).

El esquema de columnas es el de la sección 8 (ver ``runner.CSV_FIELDS``).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from experiments.runner import ALGORITHMS, CSV_FIELDS, RunConfig, run_one

# Familias de tamaños con d = 5 que producen los |C| objetivo (derivadas de
# (4,6,8,5,4) = 3840). La categoría de tamaño 1 es degenerada pero mantiene d=5
# constante para que |C| sea la única variable estructural del barrido.
SIZES_BY_CSIZE: dict[int, tuple[int, ...]] = {
    240: (4, 6, 2, 5, 1),
    480: (4, 6, 4, 5, 1),
    960: (4, 6, 8, 5, 1),
    1920: (4, 6, 8, 5, 2),
    3840: (4, 6, 8, 5, 4),
    # Familias con opciones de a 8, como el oráculo real. Las ranuras de tamaño 1
    # o 2 mantienen d = 5 fijo para que |C| sea la única variable del barrido.
    512: (8, 8, 8, 1, 1),
    1024: (8, 8, 8, 2, 1),
    2048: (8, 8, 8, 4, 1),
    4096: (8, 8, 8, 8, 1),
    8192: (8, 8, 8, 8, 2),
    16384: (8, 8, 8, 8, 4),
    32768: (8, 8, 8, 8, 8),
}

DEFAULT_CSIZES = (512, 1024, 2048, 4096, 8192)
DEFAULT_NS = (25, 50, 75, 100, 150)
DEFAULT_SEEDS = tuple(range(20))
DEFAULT_ALGOS = ("backtracking", "halving", "coordinate", "uniform", "adaptive", "ucb")


def build_configs(
    algorithms: tuple[str, ...],
    csizes: tuple[int, ...],
    ns: tuple[int, ...],
    seeds: tuple[int, ...],
    budget_frac: float,
    noise_p: float,
    modelo: str = "dano",
) -> list[RunConfig]:
    """Producto cartesiano de (algoritmo, |C|, n, semilla) como lista de RunConfig.

    El presupuesto de los algoritmos acotados es ``budget_frac * |C| * n``
    (p. ej. 0.1 = 10% del costo exhaustivo). El exacto ignora el presupuesto.
    """
    configs: list[RunConfig] = []
    for c_size in csizes:
        sizes = SIZES_BY_CSIZE[c_size]
        for n in ns:
            exhaustivo = c_size * n
            budget = max(1, int(budget_frac * exhaustivo))
            for algo in algorithms:
                usa_presupuesto = algo in {"uniform", "adaptive", "ucb"}
                for seed in seeds:
                    configs.append(
                        RunConfig(
                            algorithm=algo,
                            sizes=sizes,
                            n=n,
                            seed=seed,
                            budget=budget if usa_presupuesto else None,
                            noise_p=noise_p,
                            modelo=modelo,
                        )
                    )
    return configs


def write_csv(rows: list[dict[str, object]], out_path: Path) -> None:
    """Escribe las filas con el esquema fijo de la sección 8."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(CSV_FIELDS))
        writer.writeheader()
        writer.writerows(rows)


def _parse_int_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split(",") if x.strip())


def _parse_str_tuple(text: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in text.split(",") if x.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Barrido experimental de prompt-search.")
    parser.add_argument("--out", type=Path, default=Path("results/sweep.csv"))
    parser.add_argument(
        "--algorithms",
        type=_parse_str_tuple,
        default=DEFAULT_ALGOS,
        help="Lista separada por comas. Opciones: " + ", ".join(ALGORITHMS),
    )
    parser.add_argument("--csizes", type=_parse_int_tuple, default=DEFAULT_CSIZES,
                        help="Valores de |C|; deben estar en " + str(tuple(SIZES_BY_CSIZE)))
    parser.add_argument("--ns", type=_parse_int_tuple, default=DEFAULT_NS)
    parser.add_argument("--seeds", type=int, default=len(DEFAULT_SEEDS),
                        help="Número de semillas (0..seeds-1).")
    parser.add_argument("--budget-frac", type=float, default=0.1,
                        help="Fracción del costo exhaustivo como presupuesto B.")
    parser.add_argument("--noise-p", type=float, default=0.05)
    parser.add_argument("--modelo", choices=("dano", "cobertura"), default="dano",
                        help="Simulador: dano (imita el oráculo real) o cobertura.")
    args = parser.parse_args(argv)

    for c in args.csizes:
        if c not in SIZES_BY_CSIZE:
            parser.error(f"|C|={c} no tiene familia de tamaños definida")
    for a in args.algorithms:
        if a not in ALGORITHMS:
            parser.error(f"Algoritmo desconocido: {a}")

    seeds = tuple(range(args.seeds))
    configs = build_configs(
        algorithms=tuple(args.algorithms),
        csizes=tuple(args.csizes),
        ns=tuple(args.ns),
        seeds=seeds,
        budget_frac=args.budget_frac,
        noise_p=args.noise_p,
        modelo=args.modelo,
    )

    print(f"Ejecutando {len(configs)} combinaciones...")
    rows = []
    for i, cfg in enumerate(configs, 1):
        rows.append(run_one(cfg))
        if i % 50 == 0 or i == len(configs):
            print(f"  {i}/{len(configs)}")

    write_csv(rows, args.out)
    print(f"Escrito {len(rows)} filas en {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
