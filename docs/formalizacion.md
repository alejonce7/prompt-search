# Formalización (semana 1, actualizada con el repo del curso)

Fuente de los datos y del oráculo: repo del curso `JuManoel/ADA-2026-2-GP01`
(`oraculo.py`, `ayudas.py`, `datos_visibles.json`, `proyecto_oraculo.ipynb`).

- **Espacio C:** 5 ranuras (`rol`, `estrategia`, `formato`, `estilo`, `cierre`) con
  8 opciones cada una: |C| = 8^5 = **32 768** (98 304 con temperatura 0.0/0.3/0.7).
- **Tamaño de la entrada:** |C| y n, el número de instancias de búsqueda (**n = 100**;
  hay además 87 de validación y 263 descartadas en `datos_visibles.json`).
- **Entrada:** tamaños de ranura k_1..k_5, instancias I = i_1..i_n (cada una con
  2 o 3 restricciones verificables), oráculo, presupuesto B.
- **Salida:** configuración c* ∈ C (más el reparto de consultas m_j).
- **Objetivo:** maximizar la precisión todo-o-nada de c* sobre las instancias,
  con a lo sumo B consultas (una consulta = una config sobre una instancia).
- **Entrega real:** `entrega.json` con grupo, config y semana; el profesor la
  califica sobre un test privado.

## Modelo para los experimentos sintéticos

`src/simulator_dano.py` (`DamageSimulator`) imita al oráculo real: una sola
opción limpia por ranura, las demás rompen familias de restricciones de su
"superficie" (y a medias de la vecina), instancias de 2–3 restricciones,
todo-o-nada, y una fracción de instancias que el modelo falla siempre (techo < 1).
El `Simulator` original (modelo de cobertura) se conserva para la reducción
desde Maximum Coverage.

## Dudas para el profesor
1. ¿Valor de B?
2. ¿Cuál variante se elige? (UCB1 ya está implementada)
3. NP-dureza: ¿se acepta la versión generalizada con d como parte de la entrada?
