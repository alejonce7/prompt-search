# prompt-search

Proyecto semestral ADA 2026-2 (UNAL): optimización de la configuración de prompts
bajo presupuesto de consultas. Equipo de dos personas.

## Instalación

Requiere Python 3.11. Desde la raíz del repo:

```bash
python -m venv .venv
# activar el entorno:
#   Windows (Git Bash):  source .venv/Scripts/activate
#   Linux / macOS:       source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Comprobaciones

`make` no está disponible en el entorno del equipo (Windows); usa los comandos directos:

```bash
ruff check src tests experiments     # lint
python -m pytest -q                  # pruebas
```

## Experimentos

```bash
python -m experiments.run_all            # barridos completos (varios minutos)
python -m experiments.run_all --rapido   # versión rápida (3 semillas)
```

## Estructura
- `src/` algoritmos y simulador · `tests/` pruebas · `experiments/` scripts que escriben CSV en `results/`
- `notebooks/` validación con LLM real (Colab) · `report/` informe · `slides/` sustentación
- `configs/` parámetros (YAML) · `docs/` formalización y notas

## Estado
Ver el tablero de GitHub Projects y `CONTRIBUTING.md`.
