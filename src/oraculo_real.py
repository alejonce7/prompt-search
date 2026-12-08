"""Adaptador: el ``Oraculo`` del curso (LLM real en Colab) con la interfaz ``Oracle``.

Los algoritmos de ``src/`` consultan ``oracle.evaluate(cfg, i) -> bool`` con
``cfg`` una tupla de índices e ``i`` el número de instancia. El oráculo del curso
(``oraculo.py`` del repo ADA-2026-2-GP01) recibe en cambio un dict
``{rol, estrategia, formato, estilo, cierre, temperatura}`` y una lista de
instancias, y devuelve ``Resultado(precision, trazas, n)``. Este módulo traduce
entre los dos, así los mismos algoritmos corren sobre el simulador y sobre el LLM.

Conteo
------
``counter.tick()`` se llama una vez por par ``(cfg, i)`` que el ALGORITMO pide por
primera vez: eso es lo que miden las fórmulas de T(n). Aparte, ``generaciones``
cuenta lo que de verdad se le pidió a la GPU.

Lotes
-----
Generar de a una instancia desperdicia la GPU. Cuando falta el par ``(cfg, i)``
se piden de una vez las instancias ``i, i+1, ..., i+bloque-1`` de esa config (las
que no estén ya). Los algoritmos recorren las instancias en orden, así que casi
siempre las van a pedir después. ``bloque=1`` desactiva esto.

No usa ``LIMPIA`` ni nada interno de ``oraculo.py``: solo ``evaluar``.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .counters import QueryCounter
from .space import CATEGORY_NAMES, Config


class OraculoReal:
    """Envuelve ``oraculo.Oraculo`` para que cumpla el protocolo ``Oracle``.

    Args:
        oraculo: instancia de ``oraculo.Oraculo`` ya armada en el notebook.
        instancias: lista de instancias (dicts del JSON) sobre las que se busca;
            normalmente ``busqueda``. El índice ``i`` de ``evaluate`` es la posición aquí.
        counter: contador de consultas (puede llevar presupuesto B).
        semilla: semilla de ``oraculo.evaluar`` (solo importa con temperatura > 0).
        temperatura: temperatura fija de todas las configs (0.0 = greedy).
        bloque: instancias que se piden juntas a la GPU en cada fallo de caché.
    """

    def __init__(
        self,
        oraculo: Any,
        instancias: Sequence[dict],
        counter: QueryCounter,
        *,
        semilla: int = 1,
        temperatura: float = 0.0,
        bloque: int = 16,
    ) -> None:
        if bloque < 1:
            raise ValueError("bloque debe ser >= 1")
        self.oraculo = oraculo
        self.instancias = list(instancias)
        self.counter = counter
        self.semilla = semilla
        self.temperatura = temperatura
        self.bloque = bloque
        self.generaciones = 0
        # (cfg, i) -> (pasó, familia violada o None)
        self._resultados: dict[tuple[Config, int], tuple[bool, str | None]] = {}
        self._contados: set[tuple[Config, int]] = set()
        self._orden: list[Config] = []  # configs en el orden en que se probaron

    @property
    def n(self) -> int:
        return len(self.instancias)

    def a_dict(self, cfg: Config) -> dict:
        """Tupla de índices -> dict de config que entiende el oráculo del curso."""
        if len(cfg) != len(CATEGORY_NAMES):
            raise ValueError(f"Se esperaban {len(CATEGORY_NAMES)} ranuras: {cfg}")
        d: dict = {r: int(x) for r, x in zip(CATEGORY_NAMES, cfg)}
        d["temperatura"] = self.temperatura
        return d

    def _pedir(self, cfg: Config, desde: int) -> None:
        hasta = min(desde + self.bloque, self.n)
        faltan = [j for j in range(desde, hasta) if (cfg, j) not in self._resultados]
        lote = [self.instancias[j] for j in faltan]
        r = self.oraculo.evaluar(self.a_dict(cfg), lote, semilla=self.semilla)
        fallos = {t["id"]: t.get("violo") for t in r.trazas}
        for j, inst in zip(faltan, lote):
            self._resultados[(cfg, j)] = (inst["id"] not in fallos, fallos.get(inst["id"]))
        self.generaciones += len(faltan)

    def evaluate(self, cfg: Config, instance: int) -> bool:
        if not 0 <= instance < self.n:
            raise ValueError(f"Instancia fuera de rango: {instance}")
        clave = (tuple(cfg), instance)
        if not self._orden or self._orden[-1] != clave[0]:
            if clave[0] not in self._orden:
                self._orden.append(clave[0])
        if clave not in self._contados:
            self.counter.tick()
            self._contados.add(clave)
        if clave not in self._resultados:
            self._pedir(clave[0], instance)
        return self._resultados[clave][0]

    def violo(self, cfg: Config, instance: int) -> str | None:
        """Familia que tumbó la instancia (de las trazas), si ya se evaluó. No consulta."""
        res = self._resultados.get((tuple(cfg), instance))
        return None if res is None else res[1]

    def historial(self, n_eval: int) -> list[float]:
        """Precisión de cada config probada (en orden) sobre sus primeras ``n_eval``
        instancias ya evaluadas. Sirve para ``ayudas.curva(historial)``. No consulta."""
        out = []
        for cfg in self._orden:
            oks = [self._resultados[(cfg, i)][0] for i in range(min(n_eval, self.n))
                   if (cfg, i) in self._resultados]
            if oks:
                out.append(sum(oks) / len(oks))
        return out
