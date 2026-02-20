# Backtest Comparativa: Fenix+Levy vs Fenix+CLBKA
## Melate Retro 7/39 | Concursos 800-1609

**Generado:** 2026-02-20 01:01  
**Tickets/sorteo:** 500 | **Filtro suma:** 70-210

---

## Parametros de cada algoritmo

| Parametro | Levy Flight | CLBKA |
|---|---|---|
| Tipo | Stochastic heavy-tail | Chaotic metaheuristic |
| Exploracion | Cauchy step (alpha=1.5, scale=3.0, p=0.35) | Logistic map (r=3.9, x0=0.4321) |
| Poblacion | Archive rolling (20 tickets) | 30 kites x 8 iters |
| Fase migration | Levy jump desde archive | pos + chaos*(best-pos) |
| Fase dive | - | hover en pico Fenix +/-3 |
| Tiempo total | 2.2 min | 8.2 min |

---

## Metricas Globales

| Metrica | Levy | CLBKA | Ganador |
|---|---|---|---|
| Sorteos evaluados | 582 | 582 | - |
| **Media best hits** | **4.2285** | **3.0773** | **Levy** |
| Max best hits | 6 | 6 | Tie |
| >= 3 hits | 100.0% | 75.3% | Levy |
| >= 4 hits | 97.9% | 30.8% | Levy |
| >= 5 hits | 24.2% | 4.6% | Levy |
| >= 6 hits | 0.7% | 0.2% | Levy |

---

## Distribucion de Best Hits por Sorteo

| Best Hits | Levy | CLBKA | Mejor |
|---|---|---|---|
| 0 |     0 (  0.0%) |     0 (  0.0%) |   Tie   |
| 1 |     0 (  0.0%) |    18 (  3.1%) |  CLBKA  |
| 2 |     0 (  0.0%) |   126 ( 21.6%) |  CLBKA  |
| 3 |    12 (  2.1%) |   259 ( 44.5%) |  CLBKA  |
| 4 |   429 ( 73.7%) |   152 ( 26.1%) |  Levy   |
| 5 |   137 ( 23.5%) |    26 (  4.5%) |  Levy   |
| 6 |     4 (  0.7%) |     1 (  0.2%) |  Levy   |
| 7 |     0 (  0.0%) |     0 (  0.0%) |   Tie   |

---

## Diferencia Media (CLBKA - Levy)
Delta media best hits: **-1.1512**  
Delta >=4 hits: **-67.18pp**  
Delta >=5 hits: **-19.59pp**

---

## Archivos generados
- `backtest_comparison_levy.csv`
- `backtest_comparison_clbka.csv`
