"""Gráficas del informe a partir de los CSV de ``experiments.run_all``.

Uso (desde la raíz del repo):

    python -m experiments.plots                      # lee results/, escribe report/figuras/
    python -m experiments.plots --results otra/carpeta

Cada figura contrasta lo MEDIDO contra lo que predice la función T teórica
deducida en el informe (sección "Validación experimental").

Figuras
-------
* ``consultas_vs_C.png``  consultas medidas vs |C| (log-log) con las curvas T teóricas.
* ``tiempo_vs_C.png``     tiempo medido vs |C| con c·T(|C|, n) ajustado (una constante por algoritmo).
* ``tiempo_vs_n.png``     lo mismo variando n con |C| fijo.
* ``razon_tiempo_T.png``  tiempo / T teórico: si la deducción es correcta, la razón es ~constante.
* ``poda.png``            consultas del backtracking con poda vs su peor caso |C|·n.
* ``presupuesto.png``     regret vs presupuesto B: uniforme vs adaptativo vs UCB1.
* ``regret.png``          regret por algoritmo con |C| = 4096, n = 100.

Además escribe ``report/figuras/resumen.md`` con las tablas de medias que
acompañan a las figuras (el color nunca es el único canal: cada serie tiene
marcador propio, leyenda y tabla).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.halving import instances_at_round, net_queries_formula  # noqa: E402

# Color y marcador FIJOS por algoritmo (paleta categórica validada, en orden).
ESTILO: dict[str, tuple[str, str, str]] = {
    "backtracking": ("#257de0", "o", "Backtracking (poda)"),
    "halving": ("#f47230", "s", "Successive Halving"),
    "coordinate": ("#00b894", "^", "Coordenadas"),
    "uniform": ("#f2a600", "D", "Reparto uniforme"),
    "adaptive": ("#ee7fac", "v", "Reparto adaptativo"),
    "ucb": ("#008a17", "P", "UCB1"),
    "backtracking_sin_poda": ("#6a4ce2", "X", "Backtracking sin poda"),
}
TINTA = "#1f1f1f"
TINTA_2 = "#6b6b6b"
REJILLA = "#e6e6e6"
N0_HALVING = 2


def _estilo_base() -> None:
    plt.rcParams.update({
        "figure.dpi": 130,
        "savefig.dpi": 160,
        "font.size": 10,
        "axes.edgecolor": TINTA_2,
        "axes.labelcolor": TINTA,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": TINTA,
        "axes.grid": True,
        "grid.color": REJILLA,
        "grid.linewidth": 0.8,
        "xtick.color": TINTA_2,
        "ytick.color": TINTA_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "lines.markersize": 7,
    })


def _halving_acotado(c_size: int, n: int, n0: int, budget: int) -> int:
    """Costo neto de las rondas de halving que caben enteras en ``budget``."""
    total, vivos, r, prev = 0, c_size, 0, 0
    while vivos > 1:
        n_r = instances_at_round(r, n0, n)
        costo = vivos * (n_r - prev)
        if total + costo > budget:
            break
        total, prev, vivos, r = total + costo, n_r, math.ceil(vivos / 2), r + 1
    return total


def T_teorico(algo: str, c_size: float, n: float, budget: float) -> float:
    """Consultas que predice la deducción del informe para cada algoritmo."""
    if algo == "backtracking_sin_poda":
        return c_size * n
    if algo == "halving":
        return net_queries_formula(int(c_size), int(n), N0_HALVING)
    if algo == "ucb":
        return min(budget, c_size * n)
    if algo == "uniform":
        # m = ⌊B/|C|⌋ instancias enteras por configuración (a lo sumo n).
        return c_size * min(int(budget) // int(c_size), n)
    if algo == "adaptive":
        # Rondas completas de halving mientras la siguiente quepa en B.
        return _halving_acotado(int(c_size), int(n), N0_HALVING, int(budget))
    return float("nan")  # backtracking con poda y coordenadas dependen de la instancia


def T_operaciones(algo: str, c_size: float, n: float, budget: float) -> float:
    """Operaciones de CPU (para el tiempo). Igual a T salvo UCB1: cada tirada
    calcula el índice de los |C| brazos, así que su trabajo es O(B · |C|)."""
    if algo == "ucb":
        return min(budget, c_size * n) * c_size
    return T_teorico(algo, c_size, n, budget)


def _medias(df: pd.DataFrame, x: str) -> pd.DataFrame:
    agregados = {
        "queries": ("queries", "mean"),
        "time_s": ("time_s", "mean"),
        "regret": ("regret", "mean"),
        "regret_sd": ("regret", "std"),
        "budget": ("budget", "first"),
        "n": ("n", "first"),
        "C_size": ("C_size", "first"),
        "semillas": ("seed", "nunique"),
    }
    agregados.pop(x, None)  # la columna del eje x ya es parte del groupby
    out = df.groupby(["algorithm", x]).agg(**agregados).reset_index()
    filas = list(zip(out.algorithm, out.C_size, out.n, out.budget.fillna(0.0)))
    out["T"] = [T_teorico(a, c, n, b) for a, c, n, b in filas]
    out["T_ops"] = [T_operaciones(a, c, n, b) for a, c, n, b in filas]
    return out


def _leyenda(ax, fuera: bool = True) -> None:
    if fuera:
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), handlelength=2.4)
    else:
        ax.legend(fontsize=8, loc="best", handlelength=2.4)


def fig_consultas_vs_C(m: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for algo, (col, mk, nombre) in ESTILO.items():
        d = m[m.algorithm == algo].sort_values("C_size")
        if d.empty:
            continue
        ax.plot(d.C_size, d.queries, color=col, marker=mk, label=nombre, zorder=2)
        if d["T"].notna().all():
            ax.plot(d.C_size, d["T"], color=TINTA, linestyle=(0, (3, 2)), linewidth=1.1, zorder=3)
    ax.plot([], [], color=TINTA, linestyle=(0, (3, 2)), linewidth=1.1, label="T teórico")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("|C| (configuraciones)")
    ax.set_ylabel("consultas al oráculo")
    ax.set_title(f"Consultas vs |C|  (n = {int(m.n.iloc[0])}, B = 10% de |C|·n)")
    _leyenda(ax)
    fig.tight_layout()
    fig.savefig(out / "consultas_vs_C.png")
    plt.close(fig)


def _ajuste_constante(t: np.ndarray, T: np.ndarray) -> float:
    """c que minimiza Σ (t - c·T)^2: c = <t, T> / <T, T>."""
    return float(np.dot(t, T) / np.dot(T, T))


def fig_tiempo(m: pd.DataFrame, x: str, out: Path, nombre_archivo: str, titulo: str, xlabel: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for algo, (col, mk, nombre) in ESTILO.items():
        d = m[m.algorithm == algo].sort_values(x)
        if d.empty:
            continue
        ax.plot(d[x], d.time_s, color=col, marker=mk, label=nombre, zorder=2)
        if algo == "ucb":
            # Cada tirada cuesta a + b·|C| (costo fijo + índice de los |C| brazos):
            # tiempo ≈ c1·B + c2·B·|C|, dos constantes por mínimos cuadrados.
            b_ef = np.minimum(d.budget.to_numpy(float), (d.C_size * d.n).to_numpy(float))
            X = np.column_stack([b_ef, b_ef * d.C_size.to_numpy(float)])
            coef, *_ = np.linalg.lstsq(X, d.time_s.to_numpy(), rcond=None)
            ax.plot(d[x], X @ coef, color=TINTA, linestyle=(0, (3, 2)), linewidth=1.1, zorder=3)
        elif d["T_ops"].notna().all() and (d["T_ops"] > 0).all():
            c = _ajuste_constante(d.time_s.to_numpy(), d["T_ops"].to_numpy())
            ax.plot(d[x], c * d["T_ops"], color=TINTA, linestyle=(0, (3, 2)), linewidth=1.1, zorder=3)
    ax.plot([], [], color=TINTA, linestyle=(0, (3, 2)), linewidth=1.1,
            label="c·T ajustado\n(UCB1: c₁·B + c₂·B·|C|)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    xs = sorted(m[x].unique())
    ax.set_xticks(xs, [f"{int(v):,}" for v in xs])
    ax.minorticks_off()
    ax.set_xlabel(xlabel)
    ax.set_ylabel("tiempo medio (s)")
    ax.set_title(titulo)
    _leyenda(ax)
    fig.tight_layout()
    fig.savefig(out / nombre_archivo)
    plt.close(fig)


def fig_razon(m: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for algo, (col, mk, nombre) in ESTILO.items():
        d = m[m.algorithm == algo].sort_values("C_size")
        if d.empty or not d["T_ops"].notna().all() or algo == "ucb":
            continue  # UCB1 tiene otra escala (B·|C|): va en su propia línea del informe
        r = d.time_s / d["T"] * 1e6
        ax.plot(d.C_size, r, color=col, marker=mk, label=nombre)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("|C|")
    ax.set_ylabel("µs por consulta teórica  (tiempo / T)")
    ax.set_title("Si T está bien deducido, tiempo / T es casi constante")
    ax.set_ylim(bottom=0)
    _leyenda(ax)
    fig.tight_layout()
    fig.savefig(out / "razon_tiempo_T.png")
    plt.close(fig)


def fig_poda(df: pd.DataFrame, out: Path) -> None:
    d = df[df.algorithm == "backtracking"].groupby("C_size").agg(
        queries=("queries", "mean"), n=("n", "first"),
        visit=("nodes_visited", "mean"), pod=("nodes_pruned", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(9, 4.4))
    col, mk, _ = ESTILO["backtracking"]
    col2, mk2, _ = ESTILO["backtracking_sin_poda"]
    ax.plot(d.C_size, d.C_size * d.n, color=col2, marker=mk2, label="Peor caso |C|·n (sin poda)")
    ax.plot(d.C_size, d.queries, color=col, marker=mk, label="Con poda (medido)")
    for x, y, v, p in zip(d.C_size, d.queries, d.visit, d.pod):
        ax.annotate(f"{100 * p / v:.0f}% nodos podados", (x, y), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=7.5, color=TINTA_2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("|C|")
    ax.set_ylabel("consultas")
    ax.set_title("Backtracking: efecto de la poda por cota superior")
    _leyenda(ax)
    fig.tight_layout()
    fig.savefig(out / "poda.png")
    plt.close(fig)


def fig_presupuesto(df: pd.DataFrame, out: Path) -> None:
    d = df.groupby(["algorithm", "budget"]).agg(
        regret=("regret", "mean"), sd=("regret", "std"), k=("seed", "nunique"),
        C=("C_size", "first"), n=("n", "first")).reset_index()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    # Desplazamiento multiplicativo en x para que las barras de error no se tapen.
    for algo, dx in (("uniform", 0.9), ("adaptive", 1.0), ("ucb", 1.1)):
        col, mk, nombre = ESTILO[algo]
        e = d[d.algorithm == algo].sort_values("budget")
        err = 1.96 * e.sd / np.sqrt(e.k)
        ax.errorbar(e.budget * dx, e.regret, yerr=err, color=col, marker=mk, capsize=3,
                    elinewidth=1.2, label=nombre)
    ax.set_xscale("log")
    ax.set_xlabel("presupuesto B (consultas)")
    ax.set_ylabel("regret medio  (óptimo − elegida)")
    ax.set_title(f"Mismo B, distinto reparto  (|C| = {int(d.C.iloc[0])}, n = {int(d.n.iloc[0])}, IC 95%)")
    ax.set_ylim(bottom=0)
    _leyenda(ax)
    fig.tight_layout()
    fig.savefig(out / "presupuesto.png")
    plt.close(fig)


def fig_regret(df: pd.DataFrame, out: Path, c_size: int, n: int) -> None:
    d = df[(df.C_size == c_size) & (df.n == n)]
    algos = [a for a in ESTILO if a in set(d.algorithm)]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    datos = [d[d.algorithm == a].regret.dropna().to_numpy() for a in algos]
    bp = ax.boxplot(datos, patch_artist=True, widths=0.55,
                    medianprops={"color": TINTA, "linewidth": 1.5})
    for caja, a in zip(bp["boxes"], algos):
        caja.set_facecolor(ESTILO[a][0])
        caja.set_alpha(0.85)
        caja.set_edgecolor("white")
    ax.set_xticks(range(1, len(algos) + 1), [ESTILO[a][2] for a in algos], rotation=20, ha="right")
    ax.set_ylabel("regret  (óptimo − elegida)")
    ax.set_title(f"Calidad de la configuración elegida  (|C| = {c_size}, n = {n}, sin ruido)")
    fig.tight_layout()
    fig.savefig(out / "regret.png")
    plt.close(fig)


def fig_coordenadas_n0(df: pd.DataFrame, out: Path) -> None:
    """Dos paneles (no doble eje): regret y consultas contra N0."""
    df = df.assign(n0=df.params.str.extract(r"n0=(\d+)")[0].astype(int))
    d = df.groupby("n0").agg(regret=("regret", "mean"), sd=("regret", "std"), k=("seed", "nunique"),
                             queries=("queries", "mean"), C=("C_size", "first")).reset_index()
    col, mk, _ = ESTILO["coordinate"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.errorbar(d.n0, d.regret, yerr=1.96 * d.sd / np.sqrt(d.k), color=col, marker=mk, capsize=3)
    a1.set_xscale("log")
    a1.set_xticks(d.n0, [str(v) for v in d.n0])
    a1.set_ylim(bottom=0)
    a1.set_xlabel("N0 (instancias por evaluación)")
    a1.set_ylabel("regret medio (IC 95%)")
    a1.set_title("Calidad")
    a2.plot(d.n0, d.queries, color=col, marker=mk)
    a2.set_xscale("log")
    a2.set_yscale("log")
    a2.set_xticks(d.n0, [str(v) for v in d.n0])
    a2.set_xlabel("N0 (instancias por evaluación)")
    a2.set_ylabel("consultas")
    a2.set_title("Costo  (T = O(I · Σkᵢ · N0))")
    fig.suptitle(f"Descenso de coordenadas en el tamaño real (|C| = {int(d.C.iloc[0])}, n = 100, ruido 0.05)",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "coordenadas_n0.png")
    plt.close(fig)


def _tabla_md(m: pd.DataFrame, x: str, columnas: list[tuple[str, str, str]]) -> str:
    cab = "| Algoritmo | " + x + " | " + " | ".join(c[1] for c in columnas) + " |"
    sep = "|---|---:|" + "---:|" * len(columnas)
    filas = [cab, sep]
    for algo in ESTILO:
        for _, r in m[m.algorithm == algo].sort_values(x).iterrows():
            vals = []
            for col, _, fmt in columnas:
                v = r[col]
                vals.append("—" if v != v else format(v, fmt))
            filas.append(f"| {ESTILO[algo][2]} | {int(r[x])} | " + " | ".join(vals) + " |")
    return "\n".join(filas)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("report/figuras"))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    _estilo_base()

    cols = [("queries", "consultas", ",.0f"), ("T", "T teórico", ",.0f"),
            ("time_s", "tiempo (s)", ".4f"), ("regret", "regret", ".3f")]
    partes = ["# Resumen de los barridos (medias por punto)\n"]

    f = args.results / "crecimiento_C.csv"
    if f.exists():
        df = pd.read_csv(f)
        m = _medias(df, "C_size")
        fig_consultas_vs_C(m, args.out)
        fig_tiempo(m, "C_size", args.out, "tiempo_vs_C.png",
                   f"Tiempo vs |C|  (n = {int(df.n.iloc[0])})", "|C| (configuraciones)")
        fig_razon(m, args.out)
        fig_poda(df, args.out)
        partes += ["## Crecimiento con |C| (n = 100)\n", _tabla_md(m, "C_size", cols), ""]

    f = args.results / "crecimiento_n.csv"
    if f.exists():
        df = pd.read_csv(f)
        m = _medias(df, "n")
        fig_tiempo(m, "n", args.out, "tiempo_vs_n.png",
                   f"Tiempo vs n  (|C| = {int(df.C_size.iloc[0])})", "n (instancias)")
        fig_regret(df, args.out, c_size=int(df.C_size.iloc[0]), n=100)
        partes += [f"## Crecimiento con n (|C| = {int(df.C_size.iloc[0])})\n",
                   _tabla_md(m, "n", cols), ""]

    f = args.results / "presupuesto.csv"
    if f.exists():
        df = pd.read_csv(f)
        fig_presupuesto(df, args.out)
        m = df.groupby(["algorithm", "budget"]).agg(
            queries=("queries", "mean"), regret=("regret", "mean"),
            regret_sd=("regret", "std")).reset_index()
        partes += ["## Reparto del presupuesto (|C| = 4096, n = 100, ruido 0.05)\n",
                   _tabla_md(m, "budget", [("queries", "consultas", ",.0f"),
                                           ("regret", "regret medio", ".3f"),
                                           ("regret_sd", "desv. est.", ".3f")]), ""]

    f = args.results / "coordenadas_n0.csv"
    if f.exists():
        df = pd.read_csv(f)
        fig_coordenadas_n0(df, args.out)
        df = df.assign(n0=df.params.str.extract(r"n0=(\d+)")[0].astype(int))
        t = df.groupby("n0").agg(queries=("queries", "mean"), regret=("regret", "mean"),
                                 sd=("regret", "std")).reset_index()
        partes += ["## Coordenadas: efecto de N0 (|C| = 32768, n = 100, ruido 0.05)\n",
                   "| N0 | consultas | regret medio | desv. est. |", "|---:|---:|---:|---:|"]
        partes += [f"| {int(r.n0)} | {r.queries:,.0f} | {r.regret:.3f} | {r.sd:.3f} |"
                   for r in t.itertuples()] + [""]

    f = args.results / "tamano_real.csv"
    if f.exists():
        df = pd.read_csv(f)
        m = _medias(df, "C_size")
        partes += ["## Tamaño real del curso (|C| = 32768, n = 100, B = 10%, sin ruido)\n",
                   _tabla_md(m, "C_size", cols), ""]

    (args.out / "resumen.md").write_text("\n".join(partes), encoding="utf-8")
    print(f"Figuras y resumen en {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
