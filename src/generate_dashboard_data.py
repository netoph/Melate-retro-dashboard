#!/usr/bin/env python3
"""
generate_dashboard_data.py — Genera datos para el dashboard predicción Concurso 1610
Implementa scoring Fénix (wave + decay + lag + turbo + pesos) y análisis de frecuencia/recencia.
Salida: inyecta JSON en dashboard_prediccion.html
"""
import os, json, pathlib
import pandas as pd
import numpy as np
from scipy.signal import find_peaks
from collections import Counter
import warnings

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────
BASE = pathlib.Path(__file__).resolve().parent.parent   # Melate2/
PESOS_PATH   = BASE / "PESOS_RETRO.csv"
RESULTS_PATH = BASE / "Melate-Retronatural_con_similitud.csv"
BACKTEST_PATH = BASE / "backtest_fenix_levy_retro_detalle.csv"
TEMPLATE_PATH = BASE / "dashboard_prediccion.html"
OUT_PATH      = BASE / "dashboard_prediccion.html"

# ── Fénix hyper-parameters ───────────────────────────────────────────
N_BALLS          = 39
BALLS_PER_TICKET = 7
WINDOW_WAVE   = 12
SIGMA_GAUSS   = 1.5
DECAY_RATE    = 0.15
LAG_MIN       = 3
LAG_MAX       = 8
BOOST_TURBO   = 1.35
N_LIGERAS     = 15

# ── Helpers ──────────────────────────────────────────────────────────
def gauss_kernel(size, sigma):
    x = np.arange(size) - (size - 1) / 2.0
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()

def wave_interference_score(history_matrix, window, sigma):
    if len(history_matrix) < window:
        return np.ones(N_BALLS) / N_BALLS
    recent = history_matrix[-window:]
    kernel = gauss_kernel(window, sigma)
    scores = np.zeros(N_BALLS)
    for b in range(N_BALLS):
        scores[b] = np.dot(recent[:, b].astype(float), kernel)
    return scores / (scores.sum() + 1e-12)

def decay_score(history_matrix, decay_rate):
    n = len(history_matrix)
    if n == 0:
        return np.ones(N_BALLS) / N_BALLS
    weights = np.exp(-decay_rate * np.arange(n)[::-1])
    scores = np.zeros(N_BALLS)
    for b in range(N_BALLS):
        scores[b] = np.dot(history_matrix[:, b].astype(float), weights)
    return scores / (scores.sum() + 1e-12)

def lag_resonance(history_matrix, lag_min, lag_max):
    n = len(history_matrix)
    scores = np.zeros(N_BALLS)
    if n < lag_max + 1:
        return np.ones(N_BALLS) / N_BALLS
    for lag in range(lag_min, lag_max + 1):
        if n - lag >= 0:
            scores += history_matrix[n - lag]
    return scores / (scores.sum() + 1e-12)

def turbo_boost(freq_counter, n_ligeras, boost):
    freq_arr = np.array([freq_counter.get(b+1, 0) for b in range(N_BALLS)], dtype=float)
    idx_top = np.argsort(freq_arr)[-n_ligeras:]
    boosted = np.ones(N_BALLS)
    boosted[idx_top] = boost
    return boosted / boosted.sum()

# ── Load data ────────────────────────────────────────────────────────
print("📂  Cargando datos...")
df_results = pd.read_csv(RESULTS_PATH)
result_cols = [f"WN{i}" for i in range(1, BALLS_PER_TICKET + 1)]
df_results = df_results[["CONCURSO"] + result_cols + ["FECHAPARSED"]].copy()
df_results.sort_values("CONCURSO", inplace=True)
df_results.reset_index(drop=True, inplace=True)
rcols = [f"R{i}" for i in range(1, BALLS_PER_TICKET + 1)]
df_results.rename(columns={f"WN{i}": f"R{i}" for i in range(1, BALLS_PER_TICKET + 1)}, inplace=True)
last_concurso = int(df_results["CONCURSO"].iloc[-1])
next_concurso = last_concurso + 1
print(f"   Último concurso: {last_concurso}  →  Predicción para: {next_concurso}")

df_pesos = pd.read_csv(PESOS_PATH)
peso_cols = [f"BOLA{i}" for i in range(1, N_BALLS + 1)]
df_pesos = df_pesos[["CONCURSO"] + peso_cols].copy()
df_pesos.sort_values("CONCURSO", inplace=True)

# ── Build history matrix ─────────────────────────────────────────────
all_results = df_results[rcols].values
history_matrix = np.zeros((len(all_results), N_BALLS), dtype=int)
for i, row in enumerate(all_results):
    for b in row:
        if 1 <= b <= N_BALLS:
            history_matrix[i, int(b) - 1] = 1

freq_counter = Counter()
for row in all_results:
    for b in row:
        freq_counter[int(b)] += 1

# ── Fénix scoring for NEXT draw prediction ───────────────────────────
print("🔮  Calculando scores Fénix...")
s_wave  = wave_interference_score(history_matrix, WINDOW_WAVE, SIGMA_GAUSS)
s_decay = decay_score(history_matrix, DECAY_RATE)
s_lag   = lag_resonance(history_matrix, LAG_MIN, LAG_MAX)
s_turbo = turbo_boost(freq_counter, N_LIGERAS, BOOST_TURBO)
combined = (s_wave + s_decay + s_lag + s_turbo) / 4.0
combined = combined / (combined.sum() + 1e-12)

# Apply pesos from last known concurso
peso_row = df_pesos[df_pesos["CONCURSO"] == last_concurso]
if len(peso_row) == 0:
    # try nearest
    peso_row = df_pesos[df_pesos["CONCURSO"] <= last_concurso]
if len(peso_row) > 0:
    pr = peso_row.iloc[-1]
    pesos = pr[peso_cols].values.astype(float)
    combined = combined * pesos
    combined = combined / (combined.sum() + 1e-12)

# Top 15 hot numbers
top15_idx = np.argsort(-combined)[:15]
top15_balls = [int(i+1) for i in top15_idx]
top15_scores = [float(combined[i]) for i in top15_idx]
# Normalize for display
max_score = max(top15_scores)
top15_pct = [round(s/max_score*100, 1) for s in top15_scores]

# All balls scores (balls 1..39)
all_ball_scores = [float(combined[i]) for i in range(N_BALLS)]
all_ball_scores_pct = [round(s/max_score*100, 1) for s in all_ball_scores]

# ── Frequency & Recency per ball ─────────────────────────────────────
print("📊  Calculando frecuencia y recencia...")
n_total = len(all_results)
ball_freq = [freq_counter.get(b, 0) for b in range(1, N_BALLS + 1)]
ball_freq_pct = [round(f / n_total * 100, 2) for f in ball_freq]

# Recency = draws since last appearance (0 means appeared in last draw)
ball_recency = []
for b in range(1, N_BALLS + 1):
    last_seen = -1
    for i in range(n_total - 1, -1, -1):
        if b in [int(x) for x in all_results[i]]:
            last_seen = i
            break
    recency = n_total - 1 - last_seen if last_seen >= 0 else n_total
    ball_recency.append(int(recency))

# ── Last 10 draws ─────────────────────────────────────────────────────
print("📋  Preparando últimos 10 sorteos...")
last10 = df_results.tail(10).copy()
last10_data = []
for _, row in last10.iterrows():
    balls = [int(row[c]) for c in rcols if row[c] == row[c]]
    last10_data.append({
        "concurso": int(row["CONCURSO"]),
        "fecha": str(row["FECHAPARSED"]) if pd.notna(row["FECHAPARSED"]) else "—",
        "balls": sorted(balls),
        "suma": sum(balls)
    })

# ── Backtest metrics ─────────────────────────────────────────────────
print("📈  Cargando métricas backtest...")
bt_metrics = {
    "draws_evaluated": 581,
    "avg_best_hits": 4.207,
    "max_best_hits": 6,
    "ge3_pct": 99.5,
    "ge4_pct": 97.4,
    "ge5_pct": 24.1,
    "dist": {"0": 3, "3": 12, "4": 426, "5": 136, "6": 4}
}
if BACKTEST_PATH.exists():
    df_bt = pd.read_csv(BACKTEST_PATH)
    bh = df_bt["BEST_HITS"].values
    bt_metrics = {
        "draws_evaluated": int(len(bh)),
        "avg_best_hits": round(float(bh.mean()), 3),
        "max_best_hits": int(bh.max()),
        "ge3_pct": round(float((bh >= 3).mean() * 100), 1),
        "ge4_pct": round(float((bh >= 4).mean() * 100), 1),
        "ge5_pct": round(float((bh >= 5).mean() * 100), 1),
        "dist": {str(k): int((bh == k).sum()) for k in range(BALLS_PER_TICKET + 1)}
    }

# ── Bundle JSON ───────────────────────────────────────────────────────
dashboard_data = {
    "concurso_prediccion": next_concurso,
    "ultimo_concurso": last_concurso,
    "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
    "fenix": {
        "top15_balls": top15_balls,
        "top15_pct": top15_pct,
        "all_scores_pct": all_ball_scores_pct,
    },
    "frequency": ball_freq,
    "frequency_pct": ball_freq_pct,
    "recency": ball_recency,
    "last10": list(reversed(last10_data)),
    "backtest": bt_metrics,
    "wave_scores": [round(float(s) * 1000, 4) for s in s_wave],
    "decay_scores": [round(float(s) * 1000, 4) for s in s_decay],
    "lag_scores": [round(float(s) * 1000, 4) for s in s_lag],
}

print("\n📊  Resumen de predicción Fénix:")
print(f"   Top 15 números: {top15_balls}")
print(f"   Scores relativos: {top15_pct[:5]}...")
print(f"   Datos generados correctamente ✓")

# Write data to a JSON file
json_out = BASE / "dashboard_data.json"
with open(json_out, "w", encoding="utf-8") as f:
    json.dump(dashboard_data, f, ensure_ascii=False, indent=2)
print(f"\n✅  dashboard_data.json guardado en: {json_out}")

# ── Inject data into HTML (avoids CORS for file:// protocol) ─────────
import re
html_path = BASE / "dashboard_prediccion.html"
if html_path.exists():
    with open(html_path, "r", encoding="utf-8") as f:
        html = f.read()

    json_str = json.dumps(dashboard_data, ensure_ascii=False)

    # Remove any previously injected dedicated data block
    html = re.sub(r'<script id="__data__">.*?</script>\s*', '', html, flags=re.DOTALL)

    # Clean up any stale inline injection from main script (old approach)
    html = re.sub(
        r'//[^\n]*DATA[^\n]*\n(// [^\n]*EMBEDDED[^\n]*\n)?window\.__DASHBOARD_DATA__\s*=\s*\{.*?\};\n?',
        '', html, flags=re.DOTALL
    )

    # Inject a clean, dedicated <script> block before </body>
    data_block = f'\n<script id="__data__">\nwindow.__DASHBOARD_DATA__ = {json_str};\n</script>\n'
    if '</body>' in html:
        html = html.replace('</body>', data_block + '</body>')
    else:
        html = html + data_block

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"✅  Datos integrados en: {html_path.name}")
else:
    print("⚠️  dashboard_prediccion.html no encontrado, solo se guardó el JSON.")

print("\n🏁  Dashboard listo. Abre dashboard_prediccion.html en el navegador.")
