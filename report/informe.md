# Búsqueda algorítmica de la configuración de prompt bajo presupuesto de consultas

**Análisis y Diseño de Algoritmos · UNAL · 2026-2**
Repositorio: `alejonce7/prompt-search` · Oráculo y datos del curso: `JuManoel/ADA-2026-2-GP01`

> Borrador generado a partir del código y los experimentos del repositorio. Las cifras
> de las secciones 7 y 8 salen de `report/figuras/resumen.md` (barridos sintéticos) y de
> `results/registro_colab.json` (corrida con el LLM real), que se regeneran con
> `python -m experiments.run_all && python -m experiments.plots` y con el notebook
> `notebooks/colab_oraculo_real.ipynb`.

---

## 1. El problema

Un modelo de lenguaje debe responder instrucciones que traen restricciones verificables
de formato (número de párrafos, palabras clave, mayúsculas, prefijos, etc.). Sin
reentrenar el modelo, se le antepone y pospone texto instruccional elegido de un
catálogo de **5 ranuras** —`rol`, `estrategia`, `formato`, `estilo`, `cierre`— con
**8 opciones** cada una. Cada combinación es una *configuración*. Evaluar una
configuración sobre una instancia exige **generar texto en la GPU** (segundos por
instancia), así que el objetivo es encontrar una buena configuración **consultando el
modelo lo menos posible**.

En el catálogo del curso cada ranura tiene una sola opción "limpia"; las otras son
directivas sobre la forma de la salida (empezar con un saludo, inflar el texto, usar
viñetas, escribir en mayúsculas, añadir un P. S.) que rompen algunas familias de
restricciones. Una instancia se califica **todo-o-nada**: falla si viola una sola de
sus restricciones.

## 2. Formalización

**Tamaño de la entrada.** Dos magnitudes crecen cuando el problema se agranda:

* $|C| = \prod_{i=1}^{d} k_i$, el número de configuraciones candidatas
  ($d = 5$ ranuras, $k_i = 8$ opciones; en el problema real $|C| = 8^5 = 32\,768$, y
  $98\,304$ si se incluye la temperatura $\{0.0, 0.3, 0.7\}$).
* $n$, el número de instancias de búsqueda ($n = 100$ en `datos_visibles.json`; hay
  además 87 de validación y 263 descartadas).

**Entrada.** Tamaños de ranura $k_1,\dots,k_d$; instancias $I = \{i_1,\dots,i_n\}$, cada
una con 2 o 3 restricciones; un oráculo $\mathcal{O}(c, i) \in \{0,1\}$ que indica si la
respuesta del modelo con la configuración $c$ cumple todas las restricciones de $i$; y
un presupuesto $B$ de consultas.

**Salida.** Una configuración $c^\ast \in C$ (y, en los algoritmos de reparto, cuántas
consultas $m_j$ recibió cada configuración $c_j$).

**Objetivo.**

$$
\max_{c^\ast \in C}\ \mathrm{Acc}(c^\ast) = \frac{1}{n}\sum_{i \in I} \mathcal{O}(c^\ast, i)
\qquad \text{sujeto a} \qquad \sum_{j=1}^{|C|} m_j \le B .
$$

**Operación básica.** Contamos **consultas al oráculo**: un par (configuración,
instancia) evaluado por primera vez. Cada consulta es una generación en GPU, varios
órdenes de magnitud más cara que cualquier otra operación del algoritmo, así que $T$ se
expresa en consultas. Los pares repetidos se sirven de caché y no se cuentan
(`src/counters.py`, `src/simulator.py`). Cuando el trabajo de CPU deja de ser
despreciable (UCB1, sección 5.4) lo decimos aparte.

**Calidad.** En los experimentos sintéticos se conoce el óptimo, así que medimos el
*regret* $= \mathrm{Acc}(c_{\text{ópt}}) - \mathrm{Acc}(c^\ast)$.

## 3. Algoritmo 1: backtracking con poda por cota superior (exacto)

**Mecánica** (`src/backtracking.py`). Recorre en profundidad el árbol de decisiones: el
nivel $\ell$ fija la opción de la ranura $\ell$. En cada nodo interno calcula una cota
superior optimista $U(\text{prefijo})$ de la precisión de cualquier hoja debajo y poda el
subárbol si $U \le$ mejor precisión hallada. En cada hoja mide la precisión con $n$
consultas.

```
BACKTRACK(nivel, prefijo):
    si nivel = d:
        acc ← (1/n) Σ_i O(prefijo, i)            ▷ n consultas
        si acc > mejor: mejor ← acc, c* ← prefijo
        regresar
    para cada opción o de la ranura nivel:
        si U(prefijo + o) ≤ mejor: podar          ▷ 0 consultas
        si no: BACKTRACK(nivel + 1, prefijo + o)
```

**Deducción de $T(|C|, n)$ en el peor caso.** El peor caso es cuando la cota nunca poda
(por ejemplo, si no hay ninguna información estructural y $U \equiv 1$). Entonces:

1. Se visitan todas las hojas del árbol. El número de hojas es
   $\prod_{i=1}^{d} k_i = |C|$.
2. En cada hoja se ejecuta el ciclo `para i en I`, que hace **exactamente $n$
   consultas** (una por instancia).
3. Los nodos internos no consultan al oráculo (la cota es información estructural, no
   una consulta).

$$
T_{\text{consultas}}(|C|, n) = \sum_{\text{hojas}} n = |C| \cdot n \in \Theta(|C|\cdot n).
$$

Para el trabajo total incluimos los nodos internos: hay
$\sum_{\ell=1}^{d-1}\prod_{i\le \ell} k_i$ de ellos; con $k_i = k \ge 2$ esto es
$\frac{k^d - k}{k-1} \le |C|$, y cada cota recorre las $n$ instancias haciendo
operaciones de conjunto de tamaño $O(d)$. Así
$T_{\text{ops}} = O(|C|\cdot n\cdot d)$, que con $d$ fijo es $\Theta(|C|\cdot n)$.
Como $|C| = k^d$, el algoritmo es **lineal en $|C|$ pero exponencial en el número de
ranuras $d$**.

**Tamaño real.** $T = 32\,768 \cdot 100 = 3\,276\,800$ consultas (inviable en una GPU
T4: meses de cómputo). El árbol tiene $8 + 64 + 512 + 4096 = 4\,680$ nodos internos.

**La cota y por qué la poda no pierde el óptimo.** En el modelo del curso una opción no
limpia *rompe* familias de restricciones, y una instancia falla si alguna opción elegida
rompe alguna de sus restricciones. Dado un prefijo, las ranuras restantes pueden elegir
su opción limpia, que no rompe nada. Por eso

$$
U(\text{prefijo}) = \frac{1}{n}\,\bigl|\{\, i : i \text{ no es difícil y el prefijo no rompe ninguna restricción de } i \,\}\bigr|
$$

es una cota **admisible**: ninguna hoja bajo ese prefijo puede pasar una instancia que el
prefijo ya rompió. Como solo se poda cuando $U \le$ mejor (desigualdad no estricta sobre
algo que nunca subestima), el óptimo nunca se descarta y el resultado coincide con la
fuerza bruta (prueba `tests/test_simulator_dano.py::test_backtracking_encuentra_el_optimo_y_poda`).

## 4. Dificultad: reducción desde Cobertura Máxima

**Cobertura Máxima.** Dados un universo $U$, una familia $S = \{S_1,\dots,S_m\}$ de
subconjuntos de $U$ y un entero $k$, elegir $k$ subconjuntos que maximicen
$\bigl|\bigcup S_j\bigr|$. Es NP-difícil, y Feige (1998) probó que no se puede aproximar
mejor que $1 - 1/e$ en tiempo polinomial salvo que P = NP.

**Construcción** (`src/reduction.py`). Dada $(U, S, k)$:

* $d = k$ ranuras, cada una con las mismas $m$ opciones; la opción $j$ significa "elegir
  $S_j$".
* Una instancia por cada elemento $u \in U$, así que $n = |U|$.
* $\mathcal{O}(c, u) = 1$ si y solo si $u \in S_{c_1}\cup\dots\cup S_{c_k}$.

La construcción es polinomial: $k$ ranuras de $m$ opciones y una tabla de pertenencia
$m \times |U|$.

**Preservación del objetivo.** $\mathrm{Acc}(c) = \bigl|\bigcup_{\ell} S_{c_\ell}\bigr| / |U|$.
Maximizar la precisión es maximizar los elementos cubiertos con $k$ elecciones. Repetir
un subconjunto en dos ranuras no aumenta la unión, así que permitir repeticiones no
cambia el óptimo. Por lo tanto un algoritmo polinomial para nuestro problema resolvería
Cobertura Máxima: **la versión general (con $d$ como parte de la entrada) es
NP-difícil**, y como la reducción conserva el valor exacto del objetivo, también hereda
la inaproximabilidad $1 - 1/e$. La prueba
`tests/test_reduction.py` verifica en casos pequeños que el óptimo de prompts
coincide con la cobertura óptima.

**Precisión importante.** Con $d = 5$ fijo, $|C| = k^5$ es polinomial en $k$ y la fuerza
bruta es polinomial; la dificultad aparece cuando $d$ crece. Lo que hace inviable el
problema real no es la teoría de la complejidad sino la constante: cada consulta es una
generación en GPU.

## 5. Algoritmos aproximados y heurísticos

### 5.1 Algoritmo 2: Successive Halving (divide y vencerás por rondas)

**Mecánica** (`src/halving.py`). En la ronda $r$ quedan $|C_r|$ candidatos; cada uno se
mide sobre las primeras $n_r = \min(n_0 2^r, n)$ instancias; se conserva la mejor
mitad, $|C_{r+1}| = \lceil |C_r| / 2 \rceil$. Hay $R = \lceil \log_2 |C| \rceil$ rondas.

**Deducción (sin tope, $|C|$ potencia de 2).** Con $|C_r| = |C|/2^r$ y $n_r = n_0 2^r$:

$$
T(|C|, n_0) = \sum_{r=0}^{R-1} |C_r|\, n_r
           = \sum_{r=0}^{\log_2|C|-1} \frac{|C|}{2^r}\, n_0 2^r
           = \sum_{r=0}^{\log_2|C|-1} |C|\, n_0
           = |C|\, n_0 \log_2 |C| \in O(|C| \log |C|),
$$

independiente de $n$. Para el tamaño real, $|C| = 2^{15}$, $R = 15$ y
$T = 32\,768 \cdot 2 \cdot 15 = 983\,040$.

**Corrección al enunciado.** El enunciado pide demostrar $T(3840, 2) = 91\,444$. Pero
$\log_2 3840 \approx 11.907$ no es entero, así que no hay un número entero de rondas que
dé esa cifra: $3840 \cdot 2 \cdot \log_2 3840 = 91\,444.9$. Con
$R = \lceil\log_2 3840\rceil = 12$ rondas y el techo $\lceil |C_r|/2\rceil$, el costo
bruto exacto es $93\,696$ (`halving.queries_formula`).

**Con el tope $n_r \le n$.** Cuando $n_0 2^r > n$ la ronda usa $n$ instancias. Con
$n = 100$ y $n_0 = 2$ esto pasa desde $r = 6$ ($2 \cdot 2^6 = 128 > 100$), y el costo
bruto baja a $495\,416$.

**Con caché (lo que de verdad se consulta).** Un sobreviviente ya tiene evaluadas sus
primeras $n_{r-1}$ instancias, así que en la ronda $r$ solo añade $n_r - n_{r-1}$:

$$
T_{\text{neto}} = \sum_{r=0}^{R-1} |C_r|\,(n_r - n_{r-1}), \quad n_{-1} = 0 .
$$

Para el tamaño real:
$32768\cdot2 + 16384\cdot2 + 8192\cdot4 + 4096\cdot8 + 2048\cdot16 + 1024\cdot32 + 512\cdot36 = 247\,808$
consultas (7.6 % de la fuerza bruta). El contador del código coincide **exactamente** con
esta fórmula en todos los experimentos (sección 7).

**Garantía conocida.** Karnin, Koren y Somekh (2013) prueban que Successive Halving con
presupuesto $T$ identifica la mejor configuración con probabilidad de error a lo sumo
$3\log_2|C| \cdot \exp\!\bigl(-T / (8 H_2 \log_2 |C|)\bigr)$, donde
$H_2 = \max_i i/\Delta_i^2$ mide qué tan parecidas son las precisiones ($\Delta_i$ es la
brecha entre la mejor y la $i$-ésima). No es una razón de aproximación constante: la
garantía empeora cuando muchas configuraciones tienen precisiones casi iguales, que es
justo lo que produce el todo-o-nada con pocas instancias.

### 5.2 Algoritmo 3: descenso de coordenadas

**Mecánica** (`src/coordinate.py`). Desde una configuración inicial, fija $d-1$ ranuras y
prueba las $k_i - 1$ opciones nuevas de la ranura restante con $n_0$ instancias cada una;
se queda con la mejor y pasa a la siguiente ranura. Un barrido recorre las $d$ ranuras;
se repite hasta $I$ barridos o hasta que un barrido completo no mejora.

**Deducción.** La configuración inicial cuesta $n_0$ consultas. Cada barrido evalúa
$\sum_{i=1}^{d}(k_i - 1)$ configuraciones nuevas con $n_0$ consultas cada una
(re-evaluar la opción actual sale del caché). Con $I$ barridos:

$$
T(n_0) = n_0\Bigl(1 + I\sum_{i=1}^{d}(k_i - 1)\Bigr) \le n_0\bigl(1 + I\, d\,(k_{\max}-1)\bigr) \in O(I \cdot d \cdot k_{\max} \cdot n_0),
$$

**independiente de $|C|$**. En el tamaño real, $\sum (k_i - 1) = 35$; con $n_0 = 100$ e
$I = 2$, a lo sumo $100\,(1 + 70) = 7\,100$ consultas (0.2 % de la fuerza bruta). Es lo
único que cabe en una sesión de Colab, y por eso es lo que corremos con el LLM real.

**Riesgo: óptimos locales.** El descenso solo ve mejoras que vienen de cambiar **una**
ranura. Con calificación todo-o-nada, una instancia rota por dos ranuras a la vez no
mejora si se arregla solo una: el paso no se ve y el descenso puede detenerse en una
meseta aunque exista algo mejor. La prueba
`tests/test_oraculo_real.py::test_meseta_del_todo_o_nada_atrapa_a_coordenadas` construye
ese caso: con `rol` y `formato` mal, cambiar cualquiera de las dos por separado deja la
precisión en 0 y el algoritmo termina con 0 % aunque el óptimo es 100 %. Un $n_0$
pequeño agrava el problema: muchas configuraciones empatan en 0.0 por puro ruido
(sección 7.4). No existe una razón de aproximación constante para este método.

### 5.3 Algoritmo 4: reparto del presupuesto $B$

* **Uniforme** (`budget.run_uniform`): $m = \lfloor B/|C| \rfloor$ instancias para cada
  configuración, $T = |C| \cdot m \le B$, es decir $O(|C|\cdot m)$. Si $m$ es pequeño la
  varianza es enorme: con todo-o-nada muchas configuraciones buenas marcan 0.0.
* **Adaptativo** (`budget.run_adaptive`): Successive Halving que se detiene cuando la
  ronda siguiente no cabe en $B$; $T = \min\bigl(B, T_{\text{neto}}\bigr)$ y concentra
  las consultas en las configuraciones que sobreviven.

### 5.4 Variante: UCB1 (bandidos multibrazo)

**Mecánica** (`src/ucb.py`). Cada configuración es un brazo; tirarlo es evaluarlo en una
instancia nueva. En cada paso se tira el brazo de mayor índice
$\bar{x}_j + c\sqrt{\ln t / s_j}$ (media + bono de exploración). Usa exactamente
$T = \min(B, |C|\cdot n)$ consultas.

**Costo de CPU.** Cada tirada calcula el índice de los $|C|$ brazos, así que el trabajo
de CPU es $O(B\cdot |C|)$ aunque las consultas sean $O(B)$. En Python puro esto hacía
inviable el barrido; lo vectorizamos con numpy, pero el crecimiento sigue ahí y se ve en
los tiempos (sección 7.2). Con un montículo de prioridades bajaría a $O(B \log |C|)$,
pero en el problema real la GPU domina por varios órdenes de magnitud.

**Garantía conocida.** Auer, Cesa-Bianchi y Fischer (2002) acotan el regret
*acumulado* de UCB1 en $O\bigl(\sum_j \ln t / \Delta_j\bigr)$. Ojo: esa garantía es
sobre la suma de recompensas durante la búsqueda, no sobre identificar al final la mejor
configuración, que es lo que nos importa aquí. Por eso no la presentamos como cota de
nuestro objetivo.

## 6. Modelo sintético para los experimentos

El enunciado pide instancias sintéticas de tamaño creciente. `src/simulator_dano.py`
reproduce la estructura del oráculo del curso:

* 15 familias de restricciones repartidas en 5 "superficies" (prefijo, largo,
  estructura, caracteres, sufijo), una por ranura.
* En cada ranura, una opción limpia (en un índice al azar distinto por ranura) y las
  demás rompen familias de su superficie y, con la mitad de probabilidad, de la vecina
  (las superficies se solapan a medias, como en el catálogo real).
* Cada instancia exige 2 o 3 familias y la mitad son "difíciles": el modelo las falla
  aunque el prompt sea ideal (en el curso el techo real ronda el 24 %).
* Ruido opcional: con probabilidad $p$ el resultado se invierte (determinista por par,
  coherente con el caché).

La configuración limpia es óptima por construcción (el daño es monótono), así que el
regret se calcula sin barrer el espacio. Para variar $|C|$ con $d = 5$ fijo se usan
ranuras de tamaño 8, 4, 2 o 1 (de $|C| = 512$ a $32\,768$).

## 7. Validación experimental

Reproducible con `python -m experiments.run_all && python -m experiments.plots`
(semillas fijas; CSV con todos los parámetros en `results/`, figuras y tablas en
`report/figuras/`).

### 7.1 Consultas: lo medido coincide con $T$

![Consultas vs |C|](figuras/consultas_vs_C.png)

Barrido con $|C| \in \{512, 1024, 2048, 4096, 8192\}$ y $n = 100$, y con
$n \in \{25, 50, 75, 100, 150\}$ y $|C| = 4096$; 20 semillas por punto (3 para el
backtracking sin poda), $B = 10\%$ de $|C| \cdot n$, sin ruido.

Para los cinco algoritmos con $T$ cerrado (backtracking sin poda, Successive Halving,
reparto uniforme, reparto adaptativo y UCB1) las consultas medidas por `QueryCounter` son
**idénticas** a la fórmula en los 50 puntos, no solo parecidas: el contador cuenta pares
(configuración, instancia) nuevos, que es exactamente lo que suma la derivación.

| $\|C\|$ | sin poda $= \|C\| n$ | halving (neto, tope $n$) | uniforme | UCB1 |
|---:|---:|---:|---:|---:|
| 512 | 51 200 | 3 872 | 5 120 | 5 120 |
| 2 048 | 204 800 | 15 488 | 20 480 | 20 480 |
| 8 192 | 819 200 | 61 952 | 81 920 | 81 920 |
| 32 768 (real) | 3 276 800 | 247 808 | 327 680 | 327 680 |

En log-log todas las curvas tienen pendiente 1 en $|C|$. Halving tiene además el factor
$\log_2|C|$, pero con el tope $n = 100$ las rondas finales no pueden duplicar las
instancias, por eso su costo neto queda por debajo de $|C| \cdot n_0 \cdot \log_2|C|$.
Contra $n$, halving casi no cambia (22 784 → 33 472 de $n = 25$ a $150$) mientras el
uniforme y UCB1 crecen linealmente con $B$.

### 7.2 Tiempo contra $|C|$ y contra $n$

![Tiempo vs |C|](figuras/tiempo_vs_C.png)
![Tiempo vs n](figuras/tiempo_vs_n.png)
![tiempo / T](figuras/razon_tiempo_T.png)

La razón tiempo$/T$ es casi constante para cada algoritmo, entre 2 y 4,6 µs por
consulta en todos los tamaños: es la constante que la notación $O$ esconde y confirma que
el tiempo crece como $T$. La excepción es UCB1: sus consultas son $\min(B, |C|n)$ pero cada
tirada recorre los $|C|$ brazos para escoger el de mayor índice, así que la CPU hace
$O(B \cdot |C|)$. El ajuste $t \approx c_1 B + c_2 B|C|$ lo explica: en $|C| = 8192$ tarda
5,2 s contra 0,24 s de halving con menos consultas, y en el tamaño real 200 s contra 1,3 s.

Con el LLM real la constante pasa de microsegundos a cerca de un segundo por consulta (una
generación en la T4), así que el costo que importa es el número de consultas.

### 7.3 Efecto de la poda

![Poda](figuras/poda.png)

Sin poda el backtracking visita todas las hojas y gasta $|C| \cdot n$. Con la cota
superior admisible del simulador (la precisión que se alcanzaría si las ranuras libres se
llenaran con la mejor opción posible) poda entre el 62 % y el 76 % de los nodos visitados
y gasta entre 680 y 990 consultas para $|C| \le 8192$, y 1 480 en el tamaño real, con
regret 0 siempre: sigue siendo exacto.

| $\|C\|$ | nodos visitados | nodos podados | consultas con poda | sin poda |
|---:|---:|---:|---:|---:|
| 512 | 76 | 48 | 740 | 51 200 |
| 2 048 | 99 | 68 | 835 | 204 800 |
| 8 192 | 133 | 101 | 990 | 819 200 |

La poda no cambia el peor caso $O(|C| \cdot n)$: es una mejora del caso promedio que
depende de tener una cota buena. Con el oráculo real no hay cota admisible barata (no se
sabe qué tan bien va a ir una ranura sin generar), por eso el exacto no es la opción
práctica allá.

### 7.4 Calidad y reparto del presupuesto

![Regret por algoritmo](figuras/regret.png)
![Presupuesto](figuras/presupuesto.png)
![Coordenadas vs N0](figuras/coordenadas_n0.png)

**Calidad.** Con $|C| = 8192$: backtracking 0, halving y adaptativo 0,015, UCB1 0,085,
uniforme 0,149 y coordenadas ($n_0 = 5$) 0,299. En el tamaño real ($|C| = 32768$, 5
semillas):

| Algoritmo | consultas | % de $\|C\| n$ | tiempo (s) | regret |
|---|---:|---:|---:|---:|
| Backtracking con poda | 1 480 | 0,05 % | 0,009 | 0,000 |
| Successive Halving | 247 808 | 7,6 % | 1,3 | 0,004 |
| Reparto adaptativo | 247 808 | 7,6 % | 1,4 | 0,004 |
| UCB1 | 327 680 | 10 % | 200,5 | 0,150 |
| Reparto uniforme | 327 680 | 10 % | 0,9 | 0,218 |
| Coordenadas ($n_0 = 5$) | 201 | 0,006 % | 0,001 | 0,380 |
| Backtracking sin poda | 3 276 800 | 100 % | 10,5 | 0,000 |

**Reparto del presupuesto** ($|C| = 4096$, $n = 100$, ruido 0,05, 20 semillas). Con el
mismo $B$ el reparto adaptativo llega antes a un regret bajo: con $B = 40 960$ gasta
solo 30 976 consultas (completa todas las rondas de halving) y logra 0,026, mientras el
uniforme queda en 0,220 y UCB1 en 0,103. UCB1 solo supera al adaptativo con
$B = 163 840$ (0,014 contra 0,026), gastando cinco veces más consultas y $O(B|C|)$ de CPU.
Con $B < |C|$ el uniforme no alcanza a dar una instancia a cada configuración y el
adaptativo no completa la primera ronda ($|C| n_0 = 8192$): los tres eligen casi a ciegas
(regret $\approx 0{,}35$).

| $B$ | uniforme | adaptativo (consultas) | UCB1 |
|---:|---:|---:|---:|
| 8 192 | 0,344 | 0,344 (8 192) | 0,346 |
| 20 480 | 0,256 | 0,153 (20 480) | 0,240 |
| 40 960 | 0,220 | 0,026 (30 976) | 0,103 |
| 81 920 | 0,107 | 0,026 (30 976) | 0,067 |
| 163 840 | 0,065 | 0,026 (30 976) | 0,014 |

**Coordenadas contra $n_0$** ($|C| = 32768$, ruido 0,05, 20 semillas):

| $n_0$ | consultas | regret |
|---:|---:|---:|
| 5 | 237 | 0,388 |
| 10 | 568 | 0,340 |
| 25 | 1 521 | 0,271 |
| 50 | 3 798 | 0,158 |
| 100 | 7 975 | 0,038 |

Con $n_0 = 100$ el descenso gasta el 0,24 % de la fuerza bruta y queda a 4 puntos del
óptimo. Es el único método que cabe en una sesión de Colab, por eso es el que corrimos con
el LLM real.

## 8. Corrida con el LLM real (Colab)

El cuaderno `notebooks/colab_oraculo_real.ipynb` corre el descenso de coordenadas
sobre las 100 instancias de búsqueda (usando solo `evaluar` del oráculo del curso) y
después valida la configuración elegida sobre las 87 de validación. Los parámetros
($n_0$, número de barridos) son ajustables: subirlos mejora la calidad a costa de más
generaciones en la GPU (hasta ~7 100 con $n_0 = 100$ y 2 barridos). La corrida
registrada abajo usó los parámetros que indica la tabla.

> **Cómo completar esta sección.** Tras correr el cuaderno en la T4, se descarga
> `registro_colab.json`, se copia a `results/registro_colab.json` y se ejecuta
> `python -m experiments.rellenar_seccion8`. El script rellena la tabla y el
> párrafo de lectura de abajo con los números del JSON (entre los marcadores
> `SECCION8:INICIO` y `SECCION8:FIN`). Mientras no exista el JSON, los valores
> aparecen como `_pendiente_`.

<!-- SECCION8:INICIO -->

| Medida | Valor |
|---|---|
| Modelo | Qwen/Qwen3-1.7B |
| Configuración elegida (índices por ranura) | rol=3, estrategia=5, formato=4, estilo=2, cierre=0, temperatura=0.0 |
| Consultas del algoritmo | 360 |
| Generaciones en GPU | 360 |
| Evaluaciones de configuración | 36 |
| Precisión en búsqueda (10 de las 100 instancias) | 20.0% |
| Precisión en validación (87 instancias) | 11.5% |
| Tiempo de búsqueda en la T4 (s) | 542.6 |

El descenso de coordenadas con $n_0 = 10$ eligió una configuración con 20.0% en búsqueda y 11.5% en validación; la precisión baja al pasar a instancias no vistas. La precisión es baja porque con $n_0 = 10$ instancias por evaluación y la calificación todo-o-nada casi todas las configuraciones empatan en 0.0 y el descenso apenas distingue entre ellas (lo mismo que muestra la sección 7.4 del simulador); una corrida con $n_0 = 100$ reduciría el regret a costa de ~7 100 generaciones. Costó 360 consultas del algoritmo y 360 generaciones en la GPU, muy por debajo de las 3276800 de la fuerza bruta, confirmando que contar consultas es la medida que importa cuando cada una es una generación en la T4.

<!-- SECCION8:FIN -->

## 9. Conclusiones

1. **Contar consultas es la medida correcta.** En los cinco algoritmos con fórmula
   cerrada lo medido coincide exactamente con $T$; el tiempo de CPU sigue a $T$ con una
   constante de microsegundos, que con el LLM real pasa a ser de segundos.
2. **El exacto es viable solo con una buena cota.** El backtracking con poda encuentra el
   óptimo con menos del 0,1 % de las consultas en el simulador, pero su peor caso sigue
   siendo $|C| \cdot n$ y con el oráculo real no hay cota admisible barata. Además el
   problema es NP-difícil cuando $d$ es parte de la entrada (reducción desde Cobertura
   Máxima).
3. **Successive Halving es el mejor compromiso** cuando se pueden pagar
   $\approx |C| \cdot n_0 \cdot \log_2|C|$ consultas: 7,6 % de la fuerza bruta con
   regret 0,004 en el tamaño real.
4. **Repartir el presupuesto de forma adaptativa gana a repartirlo uniforme**, y UCB1 queda
   en medio en calidad pero paga $O(B \cdot |C|)$ de CPU.
5. **Coordenadas es lo único que cabe en una GPU gratuita**: no depende de $|C|$, pero se
   queda en mesetas cuando dos ranuras deben cambiar a la vez; con $n_0 = 100$ el error
   baja a 0,04 en el simulador.

## Referencias

* Auer, P., Cesa-Bianchi, N., y Fischer, P. (2002). Finite-time analysis of the
  multiarmed bandit problem. *Machine Learning*, 47, 235–256.
* Feige, U. (1998). A threshold of ln n for approximating set cover. *Journal of the
  ACM*, 45(4), 634–652.
* Karnin, Z., Koren, T., y Somekh, O. (2013). Almost optimal exploration in multi-armed
  bandits. *ICML 2013*.
* Repositorio del curso `JuManoel/ADA-2026-2-GP01` (oráculo, catálogo y datos), basado en
  los verificadores IFEval de `allenai/open-instruct`.
