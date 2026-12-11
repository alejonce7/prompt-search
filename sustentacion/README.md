# Sustentación · Juan Fernando Martelo Duque · Variante 1: Eliminación sucesiva

Rama: `sustentacion-martelo` · Repo: https://github.com/alejonce7/prompt-search

* Código: `src/halving.py`, función `run`, parámetro `regla` (1, 2 o 3; `None` = lo entregado).
* Cuaderno: `notebooks/sustentacion_eliminacion.ipynb`.
* Datos: `datos/datos_visibles.json` (las 100 instancias de búsqueda), semilla 0, Qwen3-1.7B.
* Salidas: `salida_regla1.txt`, `salida_regla2.txt`, `salida_regla3.txt` (aquí).
* Pantallazos: `capturas/regla1.png`, `capturas/regla2.png`, `capturas/regla3.png`.

| Regla | Qué cambia en la eliminación |
|---|---|
| 1 | Tras la última ronda, búsqueda local: cambiar el índice de una ranura de la ganadora; si la precisión sobre las 100 sube, se acepta; hasta que ningún cambio suba. |
| 2 | La última ronda conserva las dos de mayor precisión y devuelve la mejor de las dos (medidas sobre las 100). |
| 3 | Las configuraciones se parten en dos listas; la eliminación corre en cada una; gana la de mayor precisión sobre las 100. |
