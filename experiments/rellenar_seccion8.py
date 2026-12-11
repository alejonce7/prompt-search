"""Rellena la sección 8 del informe con los datos de la corrida real en Colab.

Flujo
-----
1. Correr ``notebooks/colab_oraculo_real.ipynb`` en la T4; descarga
   ``registro_colab.json``.
2. Copiar ese archivo a ``results/registro_colab.json``.
3. Ejecutar (desde la raíz del repo):

       python -m experiments.rellenar_seccion8

El script lee el JSON, arma la tabla y el párrafo de lectura de la sección 8 y los
inserta en ``report/informe.md`` entre los marcadores ``SECCION8:INICIO`` y
``SECCION8:FIN``. Es idempotente: se puede volver a correr si se regenera el JSON.

Las claves esperadas en el JSON son las que escribe el cuaderno: ``modelo``,
``algoritmo``, ``N0``, ``max_iters``, ``semilla``, ``config``,
``precision_busqueda``, ``precision_validacion``, ``n_validacion``,
``consultas_algoritmo``, ``generaciones_gpu``, ``evaluaciones_config``,
``tiempo_busqueda_s`` e ``historial``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

INICIO = "<!-- SECCION8:INICIO -->"
FIN = "<!-- SECCION8:FIN -->"


def _pct(x: object) -> str:
    """Formatea una fracción en [0, 1] como porcentaje; '_pendiente_' si falta."""
    if not isinstance(x, (int, float)):
        return "_pendiente_"
    return f"{x:.1%}"


def _config_str(config: object) -> str:
    """Config del registro (lista de índices o dict de ranuras) -> texto legible."""
    if isinstance(config, dict):
        pares = [f"{k}={v}" for k, v in config.items() if k != "temperatura"]
        temp = config.get("temperatura")
        if temp is not None:
            pares.append(f"temperatura={temp}")
        return ", ".join(pares)
    if isinstance(config, (list, tuple)):
        return "(" + ", ".join(str(x) for x in config) + ")"
    return str(config)


def _n_busqueda(reg: dict) -> str:
    """Instancias sobre las que se midió la precisión de búsqueda: min(N0, 100)."""
    n0 = reg.get("N0")
    return str(min(n0, 100)) if isinstance(n0, int) else "_pendiente_"


def construir_bloque(reg: dict) -> str:
    """Arma el bloque Markdown (tabla + lectura) a partir del registro."""
    g = reg.get  # atajo

    tiempo = g("tiempo_busqueda_s")
    tiempo_txt = f"{tiempo:.1f}" if isinstance(tiempo, (int, float)) else "_pendiente_"

    filas = [
        ("Modelo", str(g("modelo", "_pendiente_"))),
        ("Configuración elegida (índices por ranura)", _config_str(g("config", "_pendiente_"))),
        ("Consultas del algoritmo", str(g("consultas_algoritmo", "_pendiente_"))),
        ("Generaciones en GPU", str(g("generaciones_gpu", "_pendiente_"))),
        ("Evaluaciones de configuración", str(g("evaluaciones_config", "_pendiente_"))),
        (f"Precisión en búsqueda ({_n_busqueda(reg)} de las 100 instancias)",
         _pct(g("precision_busqueda"))),
        (f"Precisión en validación ({g('n_validacion', 87)} instancias)",
         _pct(g("precision_validacion"))),
        ("Tiempo de búsqueda en la T4 (s)", tiempo_txt),
    ]

    tabla = ["| Medida | Valor |", "|---|---|"]
    tabla += [f"| {k} | {v} |" for k, v in filas]

    # Párrafo de lectura.
    pb = g("precision_busqueda")
    pv = g("precision_validacion")
    cons = g("consultas_algoritmo")
    gpu = g("generaciones_gpu")
    n0 = g("N0")
    partes = []
    if isinstance(pb, (int, float)) and isinstance(pv, (int, float)):
        delta = pb - pv
        tendencia = (
            "se mantiene" if abs(delta) < 0.02
            else ("baja" if delta > 0 else "sube")
        )
        partes.append(
            f"El descenso de coordenadas con $n_0 = {n0}$ eligió una configuración con "
            f"{_pct(pb)} en búsqueda y {_pct(pv)} en validación; la precisión {tendencia} "
            f"al pasar a instancias no vistas."
        )
        # Con n0 pequeño y calificación todo-o-nada, muchas evaluaciones empatan en
        # 0.0 y el descenso elige casi a ciegas: hay que decirlo en vez de leer la
        # baja precisión como un éxito.
        if isinstance(n0, (int, float)) and n0 < 50 and pb < 0.5:
            partes.append(
                f"La precisión es baja porque con $n_0 = {n0}$ instancias por evaluación "
                f"y la calificación todo-o-nada casi todas las configuraciones empatan en "
                f"0.0 y el descenso apenas distingue entre ellas (lo mismo que muestra la "
                f"sección 7.4 del simulador); una corrida con $n_0 = 100$ reduciría el "
                f"regret a costa de ~7 100 generaciones."
            )
    if isinstance(cons, (int, float)) and isinstance(gpu, (int, float)):
        partes.append(
            f"Costó {cons} consultas del algoritmo y {gpu} generaciones en la GPU, muy por "
            f"debajo de las {32768 * 100} de la fuerza bruta, confirmando que contar consultas "
            f"es la medida que importa cuando cada una es una generación en la T4."
        )
    lectura = " ".join(partes) if partes else (
        "_Lectura pendiente: se genera junto con la tabla a partir de "
        "`registro_colab.json`._"
    )

    return "\n".join([INICIO, "", *tabla, "", lectura, "", FIN])


def rellenar(informe: Path, registro: Path) -> bool:
    """Inserta el bloque en el informe. Devuelve True si hubo cambios."""
    texto = informe.read_text(encoding="utf-8")
    if INICIO not in texto or FIN not in texto:
        raise RuntimeError(
            f"No encuentro los marcadores {INICIO} / {FIN} en {informe}"
        )

    if registro.exists():
        # utf-8-sig tolera un BOM al inicio (lo que a veces añaden editores o
        # PowerShell al guardar) y también archivos utf-8 normales sin BOM.
        reg = json.loads(registro.read_text(encoding="utf-8-sig"))
    else:
        reg = {}  # sin JSON: el bloque queda con '_pendiente_'.

    bloque = construir_bloque(reg)
    antes, _, resto = texto.partition(INICIO)
    _, _, despues = resto.partition(FIN)
    nuevo = antes + bloque + despues
    if nuevo != texto:
        informe.write_text(nuevo, encoding="utf-8")
        return True
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rellena la sección 8 del informe.")
    parser.add_argument("--informe", type=Path, default=Path("report/informe.md"))
    parser.add_argument("--registro", type=Path, default=Path("results/registro_colab.json"))
    args = parser.parse_args(argv)

    if not args.registro.exists():
        print(f"Aviso: no existe {args.registro}; la sección 8 queda como '_pendiente_'.")

    cambio = rellenar(args.informe, args.registro)
    print("Sección 8 actualizada." if cambio else "Sección 8 sin cambios.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
