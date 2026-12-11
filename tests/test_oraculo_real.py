"""Pruebas del adaptador al oráculo real, con un oráculo falso (sin GPU)."""
from __future__ import annotations

import numpy as np
import pytest

from src import coordinate
from src.counters import BudgetExceeded, QueryCounter
from src.oraculo_real import OraculoReal
from src.space import REAL_SIZES, Space


class _Resultado:
    def __init__(self, precision, trazas, n):
        self.precision, self.trazas, self.n = precision, trazas, n


class OraculoFalso:
    """Misma firma que ``oraculo.Oraculo.evaluar``: pasa si rol == 5 y formato == 0."""

    def __init__(self):
        self.llamadas = []

    def evaluar(self, config, instancias, semilla=1):
        self.llamadas.append((dict(config), [x["id"] for x in instancias]))
        trazas = []
        for x in instancias:
            if config["rol"] != 5:
                trazas.append({"id": x["id"], "violo": "startend:quotation", "salida": ""})
            elif config["formato"] != 0:
                trazas.append({"id": x["id"], "violo": "detectable_format:title", "salida": ""})
        n = len(instancias)
        return _Resultado((n - len(trazas)) / n if n else 0.0, trazas, n)


INSTANCIAS = [{"id": 100 + j, "prompt": "p"} for j in range(10)]


def test_a_dict_usa_las_ranuras_del_curso():
    o = OraculoReal(OraculoFalso(), INSTANCIAS, QueryCounter())
    assert o.a_dict((5, 2, 0, 6, 3)) == {
        "rol": 5, "estrategia": 2, "formato": 0, "estilo": 6, "cierre": 3, "temperatura": 0.0,
    }


def test_evaluate_traduce_trazas_y_violo():
    o = OraculoReal(OraculoFalso(), INSTANCIAS, QueryCounter())
    assert o.evaluate((5, 0, 0, 0, 0), 0) is True
    assert o.evaluate((1, 0, 0, 0, 0), 0) is False
    assert o.violo((1, 0, 0, 0, 0), 0) == "startend:quotation"
    assert o.violo((5, 0, 0, 0, 0), 0) is None


def test_pide_en_bloques_y_cuenta_solo_lo_pedido_por_el_algoritmo():
    falso = OraculoFalso()
    c = QueryCounter()
    o = OraculoReal(falso, INSTANCIAS, c, bloque=4)
    cfg = (5, 0, 0, 0, 0)
    for i in range(6):
        o.evaluate(cfg, i)
    o.evaluate(cfg, 2)  # repetida: ni consulta ni generación nuevas
    assert c.queries == 6
    assert [ids for _, ids in falso.llamadas] == [[100, 101, 102, 103], [104, 105, 106, 107]]
    assert o.generaciones == 8


def test_respeta_el_presupuesto():
    o = OraculoReal(OraculoFalso(), INSTANCIAS, QueryCounter(budget=2))
    o.evaluate((5, 0, 0, 0, 0), 0)
    o.evaluate((5, 0, 0, 0, 0), 1)
    with pytest.raises(BudgetExceeded):
        o.evaluate((5, 0, 0, 0, 0), 2)


def test_coordenadas_corre_sobre_el_adaptador():
    c = QueryCounter()
    o = OraculoReal(OraculoFalso(), INSTANCIAS, c, bloque=10)
    res = coordinate.run(Space(REAL_SIZES), o, n=10, counter=c,
                         rng=np.random.default_rng(0), n0=10, max_iters=3,
                         start=(0, 0, 0, 0, 0))
    assert res.best_config[0] == 5 and res.best_config[2] == 0
    assert res.best_acc == 1.0


def test_meseta_del_todo_o_nada_atrapa_a_coordenadas():
    # Con rol Y formato mal, arreglar una sola ranura no sube la precisión
    # (sigue en 0): el descenso de coordenadas no ve por dónde subir.
    c = QueryCounter()
    o = OraculoReal(OraculoFalso(), INSTANCIAS, c, bloque=10)
    res = coordinate.run(Space(REAL_SIZES), o, n=10, counter=c,
                         rng=np.random.default_rng(0), n0=10, max_iters=3,
                         start=(1, 0, 3, 0, 0))
    assert res.best_acc == 0.0


def test_historial_en_orden_de_prueba():
    o = OraculoReal(OraculoFalso(), INSTANCIAS, QueryCounter(), bloque=10)
    for cfg in [(5, 0, 0, 0, 0), (1, 0, 0, 0, 0), (5, 0, 0, 0, 0)]:
        for i in range(10):
            o.evaluate(cfg, i)
    assert o.historial(10) == [1.0, 0.0]


def test_subespacio_traduce_indices_y_cuenta_en_el_oraculo_base():
    import numpy as np

    from src.counters import QueryCounter
    from src.oraculo_real import OraculoSubespacio, subespacio_aleatorio
    from src.simulator_dano import DamageSimulator
    from src.space import REAL_SIZES, Space

    counter = QueryCounter()
    sim = DamageSimulator(space=Space(REAL_SIZES), n=10, rng=np.random.default_rng(0),
                          counter=counter, noise_p=0.0)
    opciones = subespacio_aleatorio(np.random.default_rng(1), REAL_SIZES, 2)
    sub = OraculoSubespacio(sim, opciones)
    assert sub.sizes == (2, 2, 2, 2, 2)
    assert all(len(set(o)) == 2 and all(0 <= x < 8 for x in o) for o in opciones)
    cfg = (1, 0, 1, 0, 1)
    real = sub.a_real(cfg)
    assert real == tuple(opciones[s][x] for s, x in enumerate(cfg))
    assert sub.evaluate(cfg, 3) == sim.evaluate(real, 3)
    assert counter.queries >= 1
