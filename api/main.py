#!/usr/bin/env python3
"""
api/main.py — FastAPI backend for Melate Retro Dashboard
=========================================================
Endpoints:
  GET /          → dashboard_prediccion.html
  GET /api/data  → JSON con scoring Fenix para el siguiente concurso
  GET /api/health → status check

Deploy: render.yaml configura uvicorn en el puerto correcto.
"""
import os, json, pathlib, warnings
from functools import lru_cache
from contextlib import asynccontextmanager
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from collections import Counter

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────
BASE         = pathlib.Path(__file__).resolve().parent.parent
PESOS_PATH   = BASE / "PESOS_RETRO.csv"
RESULTS_PATH = BASE / "Melate-Retronatural_con_similitud.csv"
HTML_PATH    = BASE / "dashboard_prediccion.html"

# ── Fenix hyper-parameters ────────────────────────────────────────────
N_BALLS          = 39
BALLS_PER_TICKET = 7
WINDOW_WAVE      = 12
SIGMA_GAUSS      = 1.5
DECAY_RATE       = 0.15
LAG_MIN          = 3
LAG_MAX          = 8
BOOST_TURBO      = 1.35
N_LIGERAS        = 15

# ─────────────────────────────────────────────────────────────────────
# Fenix Scoring Engine
# ─────────────────────────────────────────────────────────────────────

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
        scores += history_matrix[n - lag]
    return scores / (scores.sum() + 1e-12)

def turbo_boost(freq_counter, n_ligeras, boost):
    freq_arr = np.array([freq_counter.get(b + 1, 0) for b in range(N_BALLS)], dtype=float)
    idx_top = np.argsort(freq_arr)[-n_ligeras:]
    boosted = np.ones(N_BALLS)
    boosted[idx_top] = boost
    return boosted / boosted.sum()

# ─────────────────────────────────────────────────────────────────────
# Data computation (cached in memory)
# ─────────────────────────────────────────────────────────────────────

_cached_data: dict = {}

def compute_dashboard_data() -> dict:
    """Run Fenix scoring and build the full dashboard data dict."""
    print("Computing dashboard data...")

    # Load results
    df_results = pd.read_csv(RESULTS_PATH)
    result_cols = [f"WN{i}" for i in range(1, BALLS_PER_TICKET + 1)]
    df_results = df_results[["CONCURSO"] + result_cols + ["FECHAPARSED"]].copy()
    df_results.sort_values("CONCURSO", inplace=True)
    df_results.reset_index(drop=True, inplace=True)
    rcols = [f"R{i}" for i in range(1, BALLS_PER_TICKET + 1)]
    df_results.rename(columns={f"WN{i}": f"R{i}" for i in range(1, BALLS_PER_TICKET + 1)}, inplace=True)

    # Load pesos
    df_pesos = pd.read_csv(PESOS_PATH)
    peso_cols = [f"BOLA{i}" for i in range(1, N_BALLS + 1)]
    df_pesos = df_pesos[["CONCURSO"] + peso_cols].copy()
    df_pesos.sort_values("CONCURSO", inplace=True)

    last_concurso = int(df_results["CONCURSO"].iloc[-1])
    next_concurso = last_concurso + 1

    # Build history matrix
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

    # Fenix scoring
    s_wave  = wave_interference_score(history_matrix, WINDOW_WAVE, SIGMA_GAUSS)
    s_decay = decay_score(history_matrix, DECAY_RATE)
    s_lag   = lag_resonance(history_matrix, LAG_MIN, LAG_MAX)
    s_turbo = turbo_boost(freq_counter, N_LIGERAS, BOOST_TURBO)
    combined = (s_wave + s_decay + s_lag + s_turbo) / 4.0
    combined /= combined.sum() + 1e-12

    # Apply pesos
    peso_row = df_pesos[df_pesos["CONCURSO"] == last_concurso]
    if len(peso_row) == 0:
        peso_row = df_pesos[df_pesos["CONCURSO"] <= last_concurso]
    if len(peso_row) > 0:
        pesos = peso_row.iloc[-1][peso_cols].values.astype(float)
        combined = combined * pesos
        combined /= combined.sum() + 1e-12

    top15_idx    = np.argsort(-combined)[:15]
    top15_balls  = [int(i + 1) for i in top15_idx]
    top15_scores = [float(combined[i]) for i in top15_idx]
    max_score    = max(top15_scores)
    top15_pct    = [round(s / max_score * 100, 1) for s in top15_scores]
    all_ball_scores_pct = [round(float(combined[i]) / max_score * 100, 1) for i in range(N_BALLS)]

    # Frequency & recency
    n_total    = len(all_results)
    ball_freq  = [freq_counter.get(b, 0) for b in range(1, N_BALLS + 1)]
    ball_freq_pct = [round(f / n_total * 100, 2) for f in ball_freq]
    ball_recency = []
    for b in range(1, N_BALLS + 1):
        last_seen = -1
        for i in range(n_total - 1, -1, -1):
            if b in [int(x) for x in all_results[i]]:
                last_seen = i
                break
        ball_recency.append(int(n_total - 1 - last_seen if last_seen >= 0 else n_total))

    # Last 10 draws
    last10 = df_results.tail(10).copy()
    last10_data = []
    for _, row in last10.iterrows():
        balls = [int(row[c]) for c in rcols if row[c] == row[c]]
        last10_data.append({
            "concurso": int(row["CONCURSO"]),
            "fecha": str(row["FECHAPARSED"]) if pd.notna(row.get("FECHAPARSED")) else "—",
            "balls": sorted(balls),
            "suma": sum(balls)
        })

    # Backtest metrics
    bt_path = BASE / "backtest_fenix_levy_retro_detalle.csv"
    bt_metrics = {"draws_evaluated": 581, "avg_best_hits": 4.207, "max_best_hits": 6,
                  "ge3_pct": 99.5, "ge4_pct": 97.4, "ge5_pct": 24.1,
                  "dist": {"0": 3, "3": 12, "4": 426, "5": 136, "6": 4}}
    if bt_path.exists():
        df_bt = pd.read_csv(bt_path)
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

    data = {
        "concurso_prediccion": next_concurso,
        "ultimo_concurso": last_concurso,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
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
    print(f"  Done. Next concurso: {next_concurso}  Top5: {top15_balls[:5]}")
    return data

# ─────────────────────────────────────────────────────────────────────
# FastAPI App
# ─────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Compute data on startup and cache it."""
    global _cached_data
    _cached_data = compute_dashboard_data()
    yield

app = FastAPI(
    title="Melate Retro Dashboard API",
    description="Fenix scoring engine for Melate Retro 7/39",
    version="2.0.0",
    lifespan=lifespan,
)

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_dashboard():
    """Serve the dashboard HTML."""
    if not HTML_PATH.exists():
        raise HTTPException(status_code=404, detail="dashboard_prediccion.html not found")
    return HTMLResponse(content=HTML_PATH.read_text(encoding="utf-8"))

@app.get("/api/data")
async def get_data():
    """Return the current Fenix dashboard data as JSON."""
    if not _cached_data:
        raise HTTPException(status_code=503, detail="Data not yet computed")
    return JSONResponse(content=_cached_data)

@app.post("/api/refresh")
async def refresh_data():
    """Recompute Fenix data from latest CSV (call after updating data)."""
    global _cached_data
    _cached_data = compute_dashboard_data()
    return {"status": "ok", "concurso_prediccion": _cached_data["concurso_prediccion"]}

@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "concurso_prediccion": _cached_data.get("concurso_prediccion"),
        "generated_at": _cached_data.get("generated_at"),
    }

# ─────────────────────────────────────────────────────────────────────
# Dev entrypoint
# ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("api.main:app", host="0.0.0.0", port=port, reload=True)
