# Código para pegar en la CELDA 4 del notebook del curso (proyecto_oraculo.ipynb).
#
# Corre nuestro descenso de coordenadas (src/coordinate.py) sobre el LLM real a
# través del adaptador src/oraculo_real.py. Requiere haber corrido las celdas
# 1–3 (que definen `oraculo`, `busqueda` y `validacion`).
#
# Costo: cada barrido evalúa 5 ranuras × 7 opciones = 35 configs × N0
# instancias. Con N0 = 100 son ~3500 generaciones por barrido: en una T4 con
# qwen17b y lote=16 cuenten con media hora o más por barrido. Monten el caché en
# Drive (celda 3) para no perder nada si Colab se desconecta.

!git clone -q https://github.com/alejonce7/prompt-search  # noqa: E999  (sintaxis de Colab)

import sys

import numpy as np

sys.path.insert(0, "prompt-search")

from ayudas import curva  # noqa: E402
from src import coordinate  # noqa: E402
from src.counters import QueryCounter  # noqa: E402
from src.oraculo_real import OraculoReal  # noqa: E402
from src.space import REAL_SIZES, Space  # noqa: E402

INSTANCIAS = busqueda      # las 100 de búsqueda; NO usar validación para buscar
N0 = 100                   # instancias por evaluación (con pocas, todo marca 0.0)
MAX_ITERS = 2              # barridos completos sobre las 5 ranuras
SEMILLA = 0

counter = QueryCounter()   # QueryCounter(budget=B) para imponer un presupuesto
orc = OraculoReal(oraculo, INSTANCIAS, counter, bloque=16)

res = coordinate.run(
    Space(REAL_SIZES), orc, n=len(INSTANCIAS), counter=counter,
    rng=np.random.default_rng(SEMILLA), n0=N0, max_iters=MAX_ITERS,
)

mejor = (res.best_acc, orc.a_dict(res.best_config))   # lo usan las celdas siguientes
print("mejor configuración:", mejor[1])
print(f"precisión en búsqueda: {res.best_acc:.1%}")
print(f"consultas del algoritmo: {counter.queries}   generaciones en GPU: {orc.generaciones}")

# Curva "mejor hasta ahora", config por config, en el orden en que se probaron.
historial = []
vistas = []
for (cfg, i) in orc._resultados:
    if cfg not in vistas:
        vistas.append(cfg)
for cfg in vistas:
    oks = [orc._resultados[(cfg, i)][0] for i in range(min(N0, orc.n)) if (cfg, i) in orc._resultados]
    historial.append(sum(oks) / len(oks))
curva(historial)
