"""Pruebas del runner de experimentos (escritura de CSV y métricas)."""
from __future__ import annotations

import csv

from experiments.runner import ALGORITHMS, CSV_FIELDS, RunConfig, run_one
from experiments.sweep import SIZES_BY_CSIZE, build_configs, write_csv


def test_run_one_produce_el_esquema_completo():
    cfg = RunConfig(algorithm="halving", sizes=(3, 3), n=20, seed=0, budget=None, noise_p=0.0)
    row = run_one(cfg)
    assert set(row.keys()) == set(CSV_FIELDS)
    assert row["algorithm"] == "halving"
    assert row["C_size"] == 9
    assert row["d"] == 2
    assert row["k_max"] == 3
    assert row["n"] == 20


def test_regret_coherente_y_no_negativo_sin_ruido():
    # Sin ruido, best_acc <= opt_acc, luego regret >= 0.
    for algo in ("backtracking", "halving", "coordinate"):
        cfg = RunConfig(algorithm=algo, sizes=(3, 3, 2), n=20, seed=1, budget=None, noise_p=0.0)
        row = run_one(cfg)
        assert float(row["regret"]) >= -1e-9


def test_exacto_tiene_regret_cero_sin_ruido():
    cfg = RunConfig(algorithm="backtracking", sizes=(3, 3, 2), n=20, seed=2, budget=None, noise_p=0.0)
    row = run_one(cfg)
    assert abs(float(row["regret"])) < 1e-9
    assert abs(float(row["best_acc"]) - float(row["opt_acc"])) < 1e-9


def test_presupuesto_respetado_en_la_fila():
    cfg = RunConfig(algorithm="uniform", sizes=(3, 3), n=30, seed=0, budget=45, noise_p=0.0)
    row = run_one(cfg)
    assert row["budget"] == 45
    assert int(row["queries"]) <= 45


def test_build_configs_cardinalidad():
    cfgs = build_configs(
        algorithms=("halving", "uniform"),
        csizes=(240,),
        ns=(25, 50),
        seeds=(0, 1, 2),
        budget_frac=0.1,
        noise_p=0.05,
    )
    # 2 algoritmos * 1 |C| * 2 n * 3 semillas = 12.
    assert len(cfgs) == 12
    # El exacto no usa presupuesto; uniform sí.
    halvings = [c for c in cfgs if c.algorithm == "halving"]
    uniforms = [c for c in cfgs if c.algorithm == "uniform"]
    assert all(c.budget is None for c in halvings)
    assert all(c.budget is not None for c in uniforms)


def test_write_csv_tiene_cabecera_y_filas(tmp_path):
    cfgs = build_configs(
        algorithms=("coordinate",),
        csizes=(240,),
        ns=(25,),
        seeds=(0, 1),
        budget_frac=0.1,
        noise_p=0.0,
    )
    rows = [run_one(c) for c in cfgs]
    out = tmp_path / "mini.csv"
    write_csv(rows, out)

    with out.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == list(CSV_FIELDS)
        leidas = list(reader)
    assert len(leidas) == 2


def test_todos_los_algoritmos_registrados_corren():
    for algo in ALGORITHMS:
        budget = None if algo == "backtracking" else 100
        cfg = RunConfig(algorithm=algo, sizes=(3, 3), n=20, seed=0, budget=budget, noise_p=0.05)
        row = run_one(cfg)
        assert row["algorithm"] == algo
        assert row["C_size"] == 9


def test_sizes_by_csize_producen_el_objetivo():
    import math

    for c_size, sizes in SIZES_BY_CSIZE.items():
        assert math.prod(sizes) == c_size
        assert len(sizes) == 5  # d = 5 constante
