#!/usr/bin/env python3
"""
backtest_comparison.py
=======================================================================
  COMPARATIVA DE BACKTEST: FENIX + LEVY FLIGHT  vs  FENIX + CLBKA
  Chaotic Logistic Black-winged Kite Algorithm
  Melate Retro 7/39 — concursos 800→1609
=======================================================================
Salidas:
  backtest_comparison_levy.csv
  backtest_comparison_clbka.csv
  backtest_comparison_report.md
=======================================================================
"""
import pathlib, warnings, time
import pandas as pd
import numpy as np
from collections import Counter

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────
BASE         = pathlib.Path(__file__).resolve().parent.parent
PESOS_PATH   = BASE / "PESOS_RETRO.csv"
RESULTS_PATH = BASE / "Melate-Retronatural_con_similitud.csv"

# ── Game parameters ───────────────────────────────────────────────────
N_BALLS          = 39
BALLS_PER_TICKET = 7

# ── Fenix hyper-parameters ────────────────────────────────────────────
WINDOW_WAVE  = 12
SIGMA_GAUSS  = 1.5
DECAY_RATE   = 0.15
LAG_MIN      = 3
LAG_MAX      = 8
BOOST_TURBO  = 1.35
N_LIGERAS    = 15

# ── Sum filter ────────────────────────────────────────────────────────
SUMA_MIN = 70
SUMA_MAX = 210

# ── Shared generation params ──────────────────────────────────────────
N_TICKETS    = 500     # tickets per draw for each algorithm
BACKTEST_START = 800
BACKTEST_END   = 1609
SEED           = 42

# ══ LEVY FLIGHT PARAMETERS ════════════════════════════════════════════
ARCHIVE_SIZE = 20
LEVY_ALPHA   = 1.5
LEVY_SCALE   = 3.0
P_LEVY       = 0.35

# ══ CLBKA PARAMETERS ══════════════════════════════════════════════════
# Chaotic Logistic Map: x_{n+1} = r*x*(1-x), r=3.9 (chaos regime)
CHAOS_R        = 3.9
CLBKA_POP_SIZE = 30      # kite population (candidate tickets)
CLBKA_ITERS    = 8       # iterations of BKA update per pool generation
P_MIGRATE      = 0.5     # probability of migration vs hover-dive phase

# ═════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ═════════════════════════════════════════════════════════════════════
print("Loading data...")
df_pesos = pd.read_csv(PESOS_PATH)
peso_cols = [f"BOLA{i}" for i in range(1, N_BALLS + 1)]
df_pesos = df_pesos[["CONCURSO"] + peso_cols].copy()
df_pesos.sort_values("CONCURSO", inplace=True)
df_pesos.reset_index(drop=True, inplace=True)

df_results = pd.read_csv(RESULTS_PATH)
result_cols = [f"WN{i}" for i in range(1, BALLS_PER_TICKET + 1)]
df_results = df_results[["CONCURSO"] + result_cols].copy()
df_results.sort_values("CONCURSO", inplace=True)
df_results.reset_index(drop=True, inplace=True)
rcols = [f"R{i}" for i in range(1, BALLS_PER_TICKET + 1)]
df_results.columns = ["CONCURSO"] + rcols

print(f"  Results: {len(df_results)} rows  ({df_results.CONCURSO.min()}-{df_results.CONCURSO.max()})")
print(f"  Pesos  : {len(df_pesos)} rows  ({df_pesos.CONCURSO.min()}-{df_pesos.CONCURSO.max()})")

# ═════════════════════════════════════════════════════════════════════
#  FENIX SCORING FUNCTIONS  (shared by both algorithms)
# ═════════════════════════════════════════════════════════════════════

def gauss_kernel(size, sigma):
    x = np.arange(size) - (size - 1) / 2.0
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()

def wave_interference_score(hist, window, sigma):
    if len(hist) < window:
        return np.ones(N_BALLS) / N_BALLS
    recent = hist[-window:]
    kernel = gauss_kernel(window, sigma)
    scores = np.zeros(N_BALLS)
    for b in range(N_BALLS):
        scores[b] = np.dot(recent[:, b].astype(float), kernel)
    return scores / (scores.sum() + 1e-12)

def decay_score(hist, decay_rate):
    n = len(hist)
    if n == 0:
        return np.ones(N_BALLS) / N_BALLS
    weights = np.exp(-decay_rate * np.arange(n)[::-1])
    scores = np.zeros(N_BALLS)
    for b in range(N_BALLS):
        scores[b] = np.dot(hist[:, b].astype(float), weights)
    return scores / (scores.sum() + 1e-12)

def lag_resonance(hist, lag_min, lag_max):
    n = len(hist)
    scores = np.zeros(N_BALLS)
    if n < lag_max + 1:
        return np.ones(N_BALLS) / N_BALLS
    for lag in range(lag_min, lag_max + 1):
        scores += hist[n - lag]
    return scores / (scores.sum() + 1e-12)

def turbo_boost(freq_counter, n_ligeras, boost):
    freq_arr = np.array([freq_counter.get(b + 1, 0) for b in range(N_BALLS)], dtype=float)
    idx_top = np.argsort(freq_arr)[-n_ligeras:]
    boosted = np.ones(N_BALLS)
    boosted[idx_top] = boost
    return boosted / boosted.sum()

def apply_weight_layer(base_scores, peso_row):
    pesos = peso_row[peso_cols].values.astype(float)
    combined = base_scores * pesos
    return combined / (combined.sum() + 1e-12)

def fenix_scores(hist, freq_counter, peso_row=None):
    s_wave  = wave_interference_score(hist, WINDOW_WAVE, SIGMA_GAUSS)
    s_decay = decay_score(hist, DECAY_RATE)
    s_lag   = lag_resonance(hist, LAG_MIN, LAG_MAX)
    s_turbo = turbo_boost(freq_counter, N_LIGERAS, BOOST_TURBO)
    combined = (s_wave + s_decay + s_lag + s_turbo) / 4.0
    combined /= (combined.sum() + 1e-12)
    if peso_row is not None and len(peso_row) > 0:
        combined = apply_weight_layer(combined, peso_row.iloc[0])
    return combined

def count_hits(ticket, real_set):
    return len(set(ticket) & real_set)

# ═════════════════════════════════════════════════════════════════════
#  GENERATOR A: LEVY FLIGHT
# ═════════════════════════════════════════════════════════════════════

def levy_step(alpha, scale):
    u = np.random.standard_cauchy()
    return int(np.clip(scale * np.sign(u) * abs(u) ** (1.0 / alpha),
                       -N_BALLS // 2, N_BALLS // 2))

def ticket_levy(probs, archive, p_levy, alpha, scale):
    ticket = set()
    for _ in range(300):
        if len(ticket) == BALLS_PER_TICKET:
            break
        if archive and np.random.random() < p_levy:
            base = np.random.choice(list(archive[np.random.randint(len(archive))]))
            b = int(np.clip(base + levy_step(alpha, scale), 1, N_BALLS))
        else:
            b = np.random.choice(np.arange(1, N_BALLS + 1), p=probs)
        ticket.add(b)
    while len(ticket) < BALLS_PER_TICKET:
        ticket.add(np.random.choice(list(set(range(1, N_BALLS + 1)) - ticket)))
    return frozenset(sorted(ticket))

def pool_levy(probs, n_tickets, archive):
    pool = set()
    new_arch = list(archive)
    for _ in range(n_tickets * 12):
        if len(pool) >= n_tickets:
            break
        t = ticket_levy(probs, new_arch, P_LEVY, LEVY_ALPHA, LEVY_SCALE)
        s = sum(t)
        if SUMA_MIN <= s <= SUMA_MAX:
            pool.add(t)
            new_arch.append(t)
            if len(new_arch) > ARCHIVE_SIZE:
                new_arch.pop(0)
    return pool, new_arch[:ARCHIVE_SIZE]

# ═════════════════════════════════════════════════════════════════════
#  GENERATOR B: CLBKA
#  Chaotic Logistic Black-winged Kite Algorithm
# ═════════════════════════════════════════════════════════════════════

class ChaoticState:
    """Manages a running chaotic logistic sequence."""
    def __init__(self, x0=0.4321, r=CHAOS_R):
        self.x = x0
        self.r = r

    def next(self):
        self.x = self.r * self.x * (1.0 - self.x)
        return self.x

    def next_n(self, n):
        return np.array([self.next() for _ in range(n)])


def chaos_cdf_sample(probs, chaos_val):
    """
    Inverse CDF sampling using a chaotic value in [0,1].
    Like np.random.choice with p=probs but uses chaos_val instead of RNG.
    Returns a ball number in 1..N_BALLS.
    """
    cdf = np.cumsum(probs)
    idx = np.searchsorted(cdf, chaos_val)
    return int(np.clip(idx, 0, N_BALLS - 1)) + 1  # 1-indexed ball


def ticket_clbka_from_position(pos_vector):
    """
    Decode a continuous position vector [0,1]^N_BALLS into a ticket.
    Select top-BALLS_PER_TICKET indices by value.
    """
    top_idx = np.argsort(-pos_vector)[:BALLS_PER_TICKET]
    return frozenset(sorted(int(i) + 1 for i in top_idx))


def clbka_init_population(probs, pop_size, chaos):
    """
    Initialize kite population using chaotic inverse CDF sampling.
    Each kite is a continuous position vector of shape (N_BALLS,),
    where the value at index i represents "attraction" to ball i+1.
    Initialize from probs plus chaotic perturbation.
    """
    pop = []
    for _ in range(pop_size):
        # Chaotic perturbation of the probability vector
        noise = chaos.next_n(N_BALLS) * 0.3  # scale perturbation
        pos = probs + noise
        pos = np.abs(pos)
        pos /= pos.sum()
        pop.append(pos.copy())
    return pop


def clbka_fitness(pos_vector, probs):
    """
    Fitness = alignment with Fenix probs + sum constraint penalization.
    Higher = better.
    """
    ticket = ticket_clbka_from_position(pos_vector)
    s = sum(ticket)
    sum_penalty = 0.0 if SUMA_MIN <= s <= SUMA_MAX else -1e6
    alignment = sum(probs[b - 1] for b in ticket)
    return alignment + sum_penalty


def clbka_migrate(pos, best_pos, chaos_val, probs):
    """
    Migration phase: kite moves toward the global best position.
    Inspired by BKA migration: X_new = X + chaos * (X_best - X)
    """
    step = chaos_val * (best_pos - pos)
    new_pos = pos + step
    new_pos = np.clip(new_pos, 0, None)
    total = new_pos.sum()
    if total < 1e-12:
        new_pos = probs.copy()
    else:
        new_pos /= total
    return new_pos


def clbka_hover_dive(pos, probs, chaos, peak_ball):
    """
    Hover-dive phase: kite hovers near peak score ball and dives.
    Perturbs positions of neighboring balls (within radius 3) chaotically.
    Mimics the kite's predatory dive toward observed prey.
    """
    new_pos = pos.copy()
    peak_idx = peak_ball - 1  # 0-indexed
    # Dive radius: affect balls within +-3 of the peak
    for offset in range(-3, 4):
        idx = peak_idx + offset
        if 0 <= idx < N_BALLS:
            c = chaos.next()
            # Weighted boost toward peak, damped by distance
            dist_factor = 1.0 / (1.0 + abs(offset))
            new_pos[idx] += c * probs[peak_idx] * dist_factor
    new_pos = np.clip(new_pos, 0, None)
    total = new_pos.sum()
    if total < 1e-12:
        return probs.copy()
    return new_pos / total


def pool_clbka(probs, n_tickets, chaos):
    """
    Generate a pool of n_tickets using the CLBKA.

    Algorithm:
    1. Initialize kite population with chaotic perturbation of probs
    2. Iterate BKA update phases (migration + hover-dive)
    3. Each iteration: decode all kite positions → tickets
    4. Add valid tickets (sum filter) to pool
    5. Repeat until pool is full
    """
    pool = set()
    peak_ball = int(np.argmax(probs)) + 1  # global attractor (prey)

    max_rounds = (n_tickets // CLBKA_POP_SIZE + 2) * 4

    for rd in range(max_rounds):
        if len(pool) >= n_tickets:
            break

        # Re-initialize population each round with fresh chaotic state
        pop = clbka_init_population(probs, CLBKA_POP_SIZE, chaos)

        # Track best kite
        fitnesses = [clbka_fitness(p, probs) for p in pop]
        best_idx = int(np.argmax(fitnesses))
        best_pos = pop[best_idx].copy()

        # BKA update iterations
        for it in range(CLBKA_ITERS):
            for ki in range(len(pop)):
                c_val = chaos.next()
                if c_val < P_MIGRATE:
                    # Migration phase
                    pop[ki] = clbka_migrate(pop[ki], best_pos, chaos.next(), probs)
                else:
                    # Hover-dive phase (kite attacks prey)
                    pop[ki] = clbka_hover_dive(pop[ki], probs, chaos, peak_ball)

                # Evaluate and update best
                f = clbka_fitness(pop[ki], probs)
                if f > fitnesses[ki]:
                    fitnesses[ki] = f
                    if f > fitnesses[best_idx]:
                        best_idx = ki
                        best_pos = pop[ki].copy()

        # Decode all kites in current population → tickets
        for kite_pos in pop:
            if len(pool) >= n_tickets:
                break
            ticket = ticket_clbka_from_position(kite_pos)
            s = sum(ticket)
            if SUMA_MIN <= s <= SUMA_MAX:
                pool.add(ticket)

    return pool


# ═════════════════════════════════════════════════════════════════════
#  BUILD HISTORY & GLOBAL STRUCTURES
# ═════════════════════════════════════════════════════════════════════
all_concursos = df_results["CONCURSO"].values
all_results   = df_results[rcols].values

history_matrix = np.zeros((len(all_concursos), N_BALLS), dtype=int)
for i, row in enumerate(all_results):
    for b in row:
        if 1 <= b <= N_BALLS:
            history_matrix[i, int(b) - 1] = 1

mask       = (all_concursos >= BACKTEST_START) & (all_concursos <= BACKTEST_END)
bt_indices = np.where(mask)[0]
total_bt   = len(bt_indices)

print(f"\nBacktest range: {BACKTEST_START}-{BACKTEST_END} ({total_bt} draws)")
print(f"Tickets/draw:   {N_TICKETS}  |  Sum filter: {SUMA_MIN}-{SUMA_MAX}")
print("="*65)

# ═════════════════════════════════════════════════════════════════════
#  BACKTEST LOOP — LEVY
# ═════════════════════════════════════════════════════════════════════
print(f"\n[1/2] LEVY FLIGHT backtest...")
np.random.seed(SEED)
records_levy = []
archive_levy = []
t0 = time.time()

for idx in bt_indices:
    concurso = all_concursos[idx]
    real      = all_results[idx]
    hist      = history_matrix[:idx]
    if len(hist) < WINDOW_WAVE:
        continue

    freq_counter = Counter()
    for prev in all_results[:idx]:
        for b in prev:
            freq_counter[int(b)] += 1

    peso_row = df_pesos[df_pesos["CONCURSO"] == concurso]
    probs = fenix_scores(hist, freq_counter, peso_row if len(peso_row) > 0 else None)

    pool, archive_levy = pool_levy(probs, N_TICKETS, archive_levy)

    real_set = set(int(x) for x in real)
    best_hits = 0
    hit_dist  = {k: 0 for k in range(BALLS_PER_TICKET + 1)}
    for ticket in pool:
        h = count_hits(ticket, real_set)
        hit_dist[h] += 1
        if h > best_hits:
            best_hits = h

    records_levy.append({
        "CONCURSO": concurso,
        "BEST_HITS": best_hits,
        "TICKETS_GEN": len(pool),
        **{f"HIT_{k}": hit_dist[k] for k in range(BALLS_PER_TICKET + 1)}
    })

    if len(records_levy) % 100 == 0:
        avg = np.mean([r["BEST_HITS"] for r in records_levy])
        elapsed = time.time() - t0
        remaining = elapsed / len(records_levy) * (total_bt - len(records_levy))
        print(f"  [{len(records_levy):>4}/{total_bt}] conc={concurso}  best={best_hits}  avg={avg:.3f}  ETA:{remaining/60:.1f}min")

levy_time = time.time() - t0
df_levy = pd.DataFrame(records_levy)
df_levy.to_csv(BASE / "backtest_comparison_levy.csv", index=False)
bh_levy = df_levy["BEST_HITS"].values
print(f"  Done in {levy_time/60:.1f} min  |  avg={bh_levy.mean():.3f}  max={bh_levy.max()}")


# ═════════════════════════════════════════════════════════════════════
#  BACKTEST LOOP — CLBKA
# ═════════════════════════════════════════════════════════════════════
print(f"\n[2/2] CLBKA backtest  (pop={CLBKA_POP_SIZE}, iters={CLBKA_ITERS}, r={CHAOS_R})...")
np.random.seed(SEED)
chaos_state = ChaoticState(x0=0.4321, r=CHAOS_R)
records_clbka = []
t0 = time.time()

for idx in bt_indices:
    concurso = all_concursos[idx]
    real      = all_results[idx]
    hist      = history_matrix[:idx]
    if len(hist) < WINDOW_WAVE:
        continue

    freq_counter = Counter()
    for prev in all_results[:idx]:
        for b in prev:
            freq_counter[int(b)] += 1

    peso_row = df_pesos[df_pesos["CONCURSO"] == concurso]
    probs = fenix_scores(hist, freq_counter, peso_row if len(peso_row) > 0 else None)

    pool = pool_clbka(probs, N_TICKETS, chaos_state)

    real_set = set(int(x) for x in real)
    best_hits = 0
    hit_dist  = {k: 0 for k in range(BALLS_PER_TICKET + 1)}
    for ticket in pool:
        h = count_hits(ticket, real_set)
        hit_dist[h] += 1
        if h > best_hits:
            best_hits = h

    records_clbka.append({
        "CONCURSO": concurso,
        "BEST_HITS": best_hits,
        "TICKETS_GEN": len(pool),
        **{f"HIT_{k}": hit_dist[k] for k in range(BALLS_PER_TICKET + 1)}
    })

    if len(records_clbka) % 100 == 0:
        avg = np.mean([r["BEST_HITS"] for r in records_clbka])
        elapsed = time.time() - t0
        remaining = elapsed / len(records_clbka) * (total_bt - len(records_clbka))
        print(f"  [{len(records_clbka):>4}/{total_bt}] conc={concurso}  best={best_hits}  avg={avg:.3f}  ETA:{remaining/60:.1f}min")

clbka_time = time.time() - t0
df_clbka = pd.DataFrame(records_clbka)
df_clbka.to_csv(BASE / "backtest_comparison_clbka.csv", index=False)
bh_clbka = df_clbka["BEST_HITS"].values
print(f"  Done in {clbka_time/60:.1f} min  |  avg={bh_clbka.mean():.3f}  max={bh_clbka.max()}")


# ═════════════════════════════════════════════════════════════════════
#  COMPARISON REPORT
# ═════════════════════════════════════════════════════════════════════
n = min(len(bh_levy), len(bh_clbka))

def pct(arr, k):
    return f"{(arr >= k).mean() * 100:.1f}%"

def dist_row(k, arr_l, arr_c):
    cl = (arr_l == k).sum()
    cc = (arr_c == k).sum()
    pl = cl / len(arr_l) * 100
    pc = cc / len(arr_c) * 100
    return f"| {k} | {cl:>5} ({pl:5.1f}%) | {cc:>5} ({pc:5.1f}%) | {'CLBKA' if pc > pl else 'Levy' if pl > pc else 'Tie':^7} |"

sep = "|---|---|---|---|"
winner_avg = "CLBKA" if bh_clbka.mean() > bh_levy.mean() else "Levy"

report = f"""# Backtest Comparativa: Fenix+Levy vs Fenix+CLBKA
## Melate Retro 7/39 | Concursos {BACKTEST_START}-{BACKTEST_END}

**Generado:** {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}  
**Tickets/sorteo:** {N_TICKETS} | **Filtro suma:** {SUMA_MIN}-{SUMA_MAX}

---

## Parametros de cada algoritmo

| Parametro | Levy Flight | CLBKA |
|---|---|---|
| Tipo | Stochastic heavy-tail | Chaotic metaheuristic |
| Exploracion | Cauchy step (alpha=1.5, scale=3.0, p=0.35) | Logistic map (r={CHAOS_R}, x0=0.4321) |
| Poblacion | Archive rolling ({ARCHIVE_SIZE} tickets) | {CLBKA_POP_SIZE} kites x {CLBKA_ITERS} iters |
| Fase migration | Levy jump desde archive | pos + chaos*(best-pos) |
| Fase dive | - | hover en pico Fenix +/-3 |
| Tiempo total | {levy_time/60:.1f} min | {clbka_time/60:.1f} min |

---

## Metricas Globales

| Metrica | Levy | CLBKA | Ganador |
|---|---|---|---|
| Sorteos evaluados | {len(bh_levy)} | {len(bh_clbka)} | - |
| **Media best hits** | **{bh_levy.mean():.4f}** | **{bh_clbka.mean():.4f}** | **{winner_avg}** |
| Max best hits | {bh_levy.max()} | {bh_clbka.max()} | {'CLBKA' if bh_clbka.max() > bh_levy.max() else 'Levy' if bh_levy.max() > bh_clbka.max() else 'Tie'} |
| >= 3 hits | {pct(bh_levy,3)} | {pct(bh_clbka,3)} | {'CLBKA' if (bh_clbka>=3).mean()>(bh_levy>=3).mean() else 'Levy'} |
| >= 4 hits | {pct(bh_levy,4)} | {pct(bh_clbka,4)} | {'CLBKA' if (bh_clbka>=4).mean()>(bh_levy>=4).mean() else 'Levy'} |
| >= 5 hits | {pct(bh_levy,5)} | {pct(bh_clbka,5)} | {'CLBKA' if (bh_clbka>=5).mean()>(bh_levy>=5).mean() else 'Levy'} |
| >= 6 hits | {pct(bh_levy,6)} | {pct(bh_clbka,6)} | {'CLBKA' if (bh_clbka>=6).mean()>(bh_levy>=6).mean() else 'Levy'} |

---

## Distribucion de Best Hits por Sorteo

| Best Hits | Levy | CLBKA | Mejor |
{sep}
""" + "\n".join(dist_row(k, bh_levy, bh_clbka) for k in range(BALLS_PER_TICKET + 1)) + f"""

---

## Diferencia Media (CLBKA - Levy)
Delta media best hits: **{bh_clbka.mean() - bh_levy.mean():+.4f}**  
Delta >=4 hits: **{(bh_clbka>=4).mean()*100 - (bh_levy>=4).mean()*100:+.2f}pp**  
Delta >=5 hits: **{(bh_clbka>=5).mean()*100 - (bh_levy>=5).mean()*100:+.2f}pp**

---

## Archivos generados
- `backtest_comparison_levy.csv`
- `backtest_comparison_clbka.csv`
"""

report_path = BASE / "backtest_comparison_report.md"
report_path.write_text(report, encoding="utf-8")

print("\n" + "="*65)
print("BACKTEST COMPARISON RESULTS")
print("="*65)
print(f"{'Metrica':<25} {'Levy':>12} {'CLBKA':>12} {'Ganador':>10}")
print("-"*65)
print(f"{'Sorteos evaluados':<25} {len(bh_levy):>12} {len(bh_clbka):>12}")
print(f"{'Media best hits':<25} {bh_levy.mean():>12.4f} {bh_clbka.mean():>12.4f} {('CLBKA' if bh_clbka.mean()>bh_levy.mean() else 'Levy'):>10}")
print(f"{'Max best hits':<25} {bh_levy.max():>12} {bh_clbka.max():>12}")
print(f"{'>=3 hits (%)':<25} {(bh_levy>=3).mean()*100:>11.1f}% {(bh_clbka>=3).mean()*100:>11.1f}%")
print(f"{'>=4 hits (%)':<25} {(bh_levy>=4).mean()*100:>11.1f}% {(bh_clbka>=4).mean()*100:>11.1f}%")
print(f"{'>=5 hits (%)':<25} {(bh_levy>=5).mean()*100:>11.1f}% {(bh_clbka>=5).mean()*100:>11.1f}%")
print(f"{'>=6 hits (%)':<25} {(bh_levy>=6).mean()*100:>11.1f}% {(bh_clbka>=6).mean()*100:>11.1f}%")
print("-"*65)
print(f"\nDelta media: {bh_clbka.mean()-bh_levy.mean():+.4f}  |  Delta >=4: {(bh_clbka>=4).mean()*100-(bh_levy>=4).mean()*100:+.2f}pp")
print(f"\nReporte guardado: {report_path}")
print(f"CSV Levy  : {BASE / 'backtest_comparison_levy.csv'}")
print(f"CSV CLBKA : {BASE / 'backtest_comparison_clbka.csv'}")
print("\nFin del backtest.")
