"""Pruebas del relleno de la sección 8 del informe desde registro_colab.json."""
from __future__ import annotations

import json

import pytest

from experiments.rellenar_seccion8 import FIN, INICIO, construir_bloque, rellenar

REGISTRO_EJEMPLO = {
    "modelo": "Qwen2.5-0.5B-Instruct",
    "algoritmo": "coordinate",
    "N0": 100,
    "max_iters": 2,
    "semilla": 1,
    "config": [3, 0, 5, 1, 7],
    "precision_busqueda": 0.74,
    "precision_validacion": 0.71,
    "n_validacion": 87,
    "consultas_algoritmo": 7100,
    "generaciones_gpu": 7100,
    "evaluaciones_config": 71,
    "tiempo_busqueda_s": 1832.4,
    "historial": [0.1, 0.4, 0.74],
}


def _informe_minimo() -> str:
    return f"## 8\n\n{INICIO}\n\nvieja tabla\n\n{FIN}\n\n## 9\n"


def test_bloque_con_datos_incluye_valores():
    bloque = construir_bloque(REGISTRO_EJEMPLO)
    assert bloque.startswith(INICIO)
    assert bloque.rstrip().endswith(FIN)
    assert "Qwen2.5-0.5B-Instruct" in bloque
    assert "(3, 0, 5, 1, 7)" in bloque
    assert "74.0%" in bloque       # precisión búsqueda
    assert "71.0%" in bloque       # precisión validación
    assert "7100" in bloque        # consultas
    assert "1832.4" in bloque      # tiempo


def test_bloque_sin_datos_queda_pendiente():
    bloque = construir_bloque({})
    assert "_pendiente_" in bloque
    assert INICIO in bloque and FIN in bloque


def test_config_dict_se_formatea():
    reg = dict(REGISTRO_EJEMPLO)
    reg["config"] = {"rol": 3, "estrategia": 0, "formato": 5, "temperatura": 0.0}
    bloque = construir_bloque(reg)
    assert "rol=3" in bloque
    assert "temperatura=0.0" in bloque


def test_rellenar_reemplaza_entre_marcadores(tmp_path):
    informe = tmp_path / "informe.md"
    informe.write_text(_informe_minimo(), encoding="utf-8")
    registro = tmp_path / "registro.json"
    registro.write_text(json.dumps(REGISTRO_EJEMPLO), encoding="utf-8")

    assert rellenar(informe, registro) is True
    texto = informe.read_text(encoding="utf-8")
    assert "vieja tabla" not in texto
    assert "Qwen2.5-0.5B-Instruct" in texto
    assert texto.count(INICIO) == 1 and texto.count(FIN) == 1
    # Conserva lo de fuera de los marcadores.
    assert "## 8" in texto and "## 9" in texto


def test_rellenar_es_idempotente(tmp_path):
    informe = tmp_path / "informe.md"
    informe.write_text(_informe_minimo(), encoding="utf-8")
    registro = tmp_path / "registro.json"
    registro.write_text(json.dumps(REGISTRO_EJEMPLO), encoding="utf-8")

    rellenar(informe, registro)
    primero = informe.read_text(encoding="utf-8")
    assert rellenar(informe, registro) is False  # segunda vez: sin cambios
    assert informe.read_text(encoding="utf-8") == primero


def test_rellenar_sin_json_deja_pendiente(tmp_path):
    informe = tmp_path / "informe.md"
    informe.write_text(_informe_minimo(), encoding="utf-8")
    registro = tmp_path / "no_existe.json"

    rellenar(informe, registro)
    assert "_pendiente_" in informe.read_text(encoding="utf-8")


def test_rellenar_tolera_json_con_bom(tmp_path):
    # Un editor o PowerShell puede guardar el JSON con BOM utf-8; no debe fallar.
    informe = tmp_path / "informe.md"
    informe.write_text(_informe_minimo(), encoding="utf-8")
    registro = tmp_path / "registro.json"
    registro.write_text(json.dumps(REGISTRO_EJEMPLO), encoding="utf-8-sig")

    assert rellenar(informe, registro) is True
    assert "Qwen2.5-0.5B-Instruct" in informe.read_text(encoding="utf-8")


def test_rellenar_falla_sin_marcadores(tmp_path):
    informe = tmp_path / "informe.md"
    informe.write_text("sin marcadores aqui", encoding="utf-8")
    registro = tmp_path / "r.json"
    registro.write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError):
        rellenar(informe, registro)
