# Resumen de los barridos (medias por punto)

## Crecimiento con |C| (n = 100)

| Algoritmo | C_size | consultas | T teórico | tiempo (s) | regret |
|---|---:|---:|---:|---:|---:|
| Backtracking (poda) | 512 | 740 | — | 0.0027 | 0.000 |
| Backtracking (poda) | 1024 | 680 | — | 0.0025 | 0.000 |
| Backtracking (poda) | 2048 | 835 | — | 0.0024 | 0.000 |
| Backtracking (poda) | 4096 | 915 | — | 0.0028 | 0.000 |
| Backtracking (poda) | 8192 | 990 | — | 0.0035 | 0.000 |
| Successive Halving | 512 | 3,872 | 3,872 | 0.0171 | 0.018 |
| Successive Halving | 1024 | 7,744 | 7,744 | 0.0359 | 0.008 |
| Successive Halving | 2048 | 15,488 | 15,488 | 0.0698 | 0.009 |
| Successive Halving | 4096 | 30,976 | 30,976 | 0.1074 | 0.017 |
| Successive Halving | 8192 | 61,952 | 61,952 | 0.2431 | 0.015 |
| Coordenadas | 512 | 151 | — | 0.0004 | 0.229 |
| Coordenadas | 1024 | 157 | — | 0.0005 | 0.229 |
| Coordenadas | 2048 | 179 | — | 0.0005 | 0.270 |
| Coordenadas | 4096 | 213 | — | 0.0005 | 0.253 |
| Coordenadas | 8192 | 217 | — | 0.0006 | 0.299 |
| Reparto uniforme | 512 | 5,120 | 5,120 | 0.0141 | 0.133 |
| Reparto uniforme | 1024 | 10,240 | 10,240 | 0.0273 | 0.140 |
| Reparto uniforme | 2048 | 20,480 | 20,480 | 0.0434 | 0.147 |
| Reparto uniforme | 4096 | 40,960 | 40,960 | 0.0829 | 0.148 |
| Reparto uniforme | 8192 | 81,920 | 81,920 | 0.1790 | 0.149 |
| Reparto adaptativo | 512 | 3,872 | 3,872 | 0.0134 | 0.018 |
| Reparto adaptativo | 1024 | 7,744 | 7,744 | 0.0346 | 0.008 |
| Reparto adaptativo | 2048 | 15,488 | 15,488 | 0.0520 | 0.009 |
| Reparto adaptativo | 4096 | 30,976 | 30,976 | 0.1191 | 0.017 |
| Reparto adaptativo | 8192 | 61,952 | 61,952 | 0.2431 | 0.015 |
| UCB1 | 512 | 5,120 | 5,120 | 0.1240 | 0.076 |
| UCB1 | 1024 | 10,240 | 10,240 | 0.2989 | 0.076 |
| UCB1 | 2048 | 20,480 | 20,480 | 0.5624 | 0.073 |
| UCB1 | 4096 | 40,960 | 40,960 | 1.7471 | 0.098 |
| UCB1 | 8192 | 81,920 | 81,920 | 5.2214 | 0.085 |
| Backtracking sin poda | 512 | 51,200 | 51,200 | 0.1165 | 0.000 |
| Backtracking sin poda | 1024 | 102,400 | 102,400 | 0.2659 | 0.000 |
| Backtracking sin poda | 2048 | 204,800 | 204,800 | 0.5118 | 0.000 |
| Backtracking sin poda | 4096 | 409,600 | 409,600 | 0.8388 | 0.000 |
| Backtracking sin poda | 8192 | 819,200 | 819,200 | 1.9500 | 0.000 |

## Crecimiento con n (|C| = 4096)

| Algoritmo | n | consultas | T teórico | tiempo (s) | regret |
|---|---:|---:|---:|---:|---:|
| Backtracking (poda) | 25 | 190 | — | 0.0008 | 0.000 |
| Backtracking (poda) | 50 | 468 | — | 0.0017 | 0.000 |
| Backtracking (poda) | 75 | 712 | — | 0.0023 | 0.000 |
| Backtracking (poda) | 100 | 915 | — | 0.0029 | 0.000 |
| Backtracking (poda) | 150 | 1,455 | — | 0.0045 | 0.000 |
| Successive Halving | 25 | 22,784 | 22,784 | 0.0871 | 0.010 |
| Successive Halving | 50 | 26,880 | 26,880 | 0.1021 | 0.014 |
| Successive Halving | 75 | 29,376 | 29,376 | 0.1142 | 0.016 |
| Successive Halving | 100 | 30,976 | 30,976 | 0.1198 | 0.017 |
| Successive Halving | 150 | 33,472 | 33,472 | 0.1176 | 0.017 |
| Coordenadas | 25 | 213 | — | 0.0005 | 0.230 |
| Coordenadas | 50 | 213 | — | 0.0005 | 0.245 |
| Coordenadas | 75 | 213 | — | 0.0006 | 0.253 |
| Coordenadas | 100 | 213 | — | 0.0005 | 0.253 |
| Coordenadas | 150 | 213 | — | 0.0005 | 0.262 |
| Reparto uniforme | 25 | 8,192 | 8,192 | 0.0200 | 0.314 |
| Reparto uniforme | 50 | 20,480 | 20,480 | 0.0430 | 0.244 |
| Reparto uniforme | 75 | 28,672 | 28,672 | 0.0646 | 0.216 |
| Reparto uniforme | 100 | 40,960 | 40,960 | 0.0801 | 0.148 |
| Reparto uniforme | 150 | 61,440 | 61,440 | 0.1242 | 0.081 |
| Reparto adaptativo | 25 | 8,192 | 8,192 | 0.0242 | 0.314 |
| Reparto adaptativo | 50 | 20,480 | 20,480 | 0.0690 | 0.099 |
| Reparto adaptativo | 75 | 29,376 | 29,376 | 0.1080 | 0.016 |
| Reparto adaptativo | 100 | 30,976 | 30,976 | 0.1092 | 0.017 |
| Reparto adaptativo | 150 | 33,472 | 33,472 | 0.1157 | 0.017 |
| UCB1 | 25 | 10,240 | 10,240 | 0.2934 | 0.294 |
| UCB1 | 50 | 20,480 | 20,480 | 0.7517 | 0.186 |
| UCB1 | 75 | 30,720 | 30,720 | 1.2151 | 0.123 |
| UCB1 | 100 | 40,960 | 40,960 | 1.6407 | 0.098 |
| UCB1 | 150 | 61,440 | 61,440 | 2.4922 | 0.045 |
| Backtracking sin poda | 25 | 102,400 | 102,400 | 0.2154 | 0.000 |
| Backtracking sin poda | 50 | 204,800 | 204,800 | 0.4583 | 0.000 |
| Backtracking sin poda | 75 | 307,200 | 307,200 | 0.6458 | 0.000 |
| Backtracking sin poda | 100 | 409,600 | 409,600 | 0.8513 | 0.000 |
| Backtracking sin poda | 150 | 614,400 | 614,400 | 1.3746 | 0.000 |

## Reparto del presupuesto (|C| = 4096, n = 100, ruido 0.05)

| Algoritmo | budget | consultas | regret medio | desv. est. |
|---|---:|---:|---:|---:|
| Reparto uniforme | 2048 | 0 | 0.376 | 0.085 |
| Reparto uniforme | 4096 | 4,096 | 0.351 | 0.101 |
| Reparto uniforme | 8192 | 8,192 | 0.344 | 0.078 |
| Reparto uniforme | 20480 | 20,480 | 0.256 | 0.090 |
| Reparto uniforme | 40960 | 40,960 | 0.220 | 0.122 |
| Reparto uniforme | 81920 | 81,920 | 0.107 | 0.072 |
| Reparto uniforme | 163840 | 163,840 | 0.065 | 0.061 |
| Reparto adaptativo | 2048 | 0 | 0.344 | 0.096 |
| Reparto adaptativo | 4096 | 0 | 0.344 | 0.096 |
| Reparto adaptativo | 8192 | 8,192 | 0.344 | 0.078 |
| Reparto adaptativo | 20480 | 20,480 | 0.153 | 0.077 |
| Reparto adaptativo | 40960 | 30,976 | 0.026 | 0.032 |
| Reparto adaptativo | 81920 | 30,976 | 0.026 | 0.032 |
| Reparto adaptativo | 163840 | 30,976 | 0.026 | 0.032 |
| UCB1 | 2048 | 2,048 | 0.358 | 0.088 |
| UCB1 | 4096 | 4,096 | 0.358 | 0.088 |
| UCB1 | 8192 | 8,192 | 0.346 | 0.084 |
| UCB1 | 20480 | 20,480 | 0.240 | 0.113 |
| UCB1 | 40960 | 40,960 | 0.103 | 0.080 |
| UCB1 | 81920 | 81,920 | 0.067 | 0.063 |
| UCB1 | 163840 | 163,840 | 0.014 | 0.022 |

## Coordenadas: efecto de N0 (|C| = 32768, n = 100, ruido 0.05)

| N0 | consultas | regret medio | desv. est. |
|---:|---:|---:|---:|
| 5 | 237 | 0.388 | 0.087 |
| 10 | 568 | 0.340 | 0.119 |
| 25 | 1,521 | 0.271 | 0.124 |
| 50 | 3,798 | 0.158 | 0.123 |
| 100 | 7,975 | 0.038 | 0.046 |

## Tamaño real del curso (|C| = 32768, n = 100, B = 10%, sin ruido)

| Algoritmo | C_size | consultas | T teórico | tiempo (s) | regret |
|---|---:|---:|---:|---:|---:|
| Backtracking (poda) | 32768 | 1,480 | — | 0.0086 | 0.000 |
| Successive Halving | 32768 | 247,808 | 247,808 | 1.3410 | 0.004 |
| Coordenadas | 32768 | 201 | — | 0.0007 | 0.380 |
| Reparto uniforme | 32768 | 327,680 | 327,680 | 0.9317 | 0.218 |
| Reparto adaptativo | 32768 | 247,808 | 247,808 | 1.3534 | 0.004 |
| UCB1 | 32768 | 327,680 | 327,680 | 200.5113 | 0.150 |
| Backtracking sin poda | 32768 | 3,276,800 | 3,276,800 | 10.4911 | 0.000 |
