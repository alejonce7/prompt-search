# Sustentación individual — Alejandro Ospina Parra

**Variante 2 · Búsqueda local (descenso de coordenadas)**

La función modificada es `elegir_indice` en `src/coordinate.py` (la que, con las
otras ranuras fijas, elige el índice de la ranura en turno). `coordinate.run`
recibe el parámetro `regla` (1, 2 o 3). No se agregó ningún programa nuevo: el
cambio vive en el mismo archivo de la entrega.

## Las tres reglas (variante 2)

- **Regla 1.** Al terminar la pasada del descenso, se prueba un índice nuevo en
  *cualquier* ranura (no solo la del turno); si la precisión sobre las 100
  instancias sube, se acepta. Es un pulido global sobre el óptimo local.
- **Regla 2.** En cada ranura se guardan los *dos* mejores índices y se siguen los
  dos caminos (búsqueda en haz de ancho 2); se devuelve la configuración de mayor
  precisión.
- **Regla 3.** Las ranuras se parten en *dos* grupos (A = primeras 3, B = últimas
  2). La búsqueda corre en cada grupo con el otro fijo; se devuelve la mejor.

## Cómo se ejecuta

Cada regla se corre una vez sobre las 100 instancias de búsqueda, con el mismo
modelo y la misma semilla de la segunda entrega. En el cuaderno de Colab
(`notebooks/colab_oraculo_real.ipynb`), la celda de la sustentación individual
llama a `coordinate.run(..., regla=r)` para `r` en 1, 2, 3 y guarda cada salida.

## Qué hay en esta carpeta

- `salida_regla1.txt`, `salida_regla2.txt`, `salida_regla3.txt`: la configuración
  devuelta y la precisión sobre las 100 instancias de cada regla.
- `capturas/regla1.png`, `regla2.png`, `regla3.png`: pantallazos de respaldo.

El caché del oráculo (`cache_oraculo.json`) no se versiona (ver `.gitignore`).
