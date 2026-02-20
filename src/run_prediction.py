import os
import re
import pandas as pd
import numpy as np
from collections import Counter
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK

# ============================================
# CONFIGURATION
# ============================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.dirname(BASE_DIR)
DATA_FILE = os.path.join(DATA_DIR, "Melate-Retronatural_con_similitud.csv")

import re

# ... (imports remain)

# ... (configuration remains)

# Global Constants
RETRO_MAX_NUM = 39
N_WF_TEST = 10
N_VAL = 30
MIN_HISTORY = 100
POOL_MIN = 1
POOL_MAX = 5
MAX_EVALS = 200 
SEED = 42
FIXED_NUMS = []
VERBOSE = False

TARGET_COLS = [f"R{i}" for i in range(1, 8)] # Predict R1 to R7

# ... (adapter logic)

def load_data(file_path):
    print(f"Loading data from: {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    df = pd.read_csv(file_path)
    # Clean columns using regex
    df.columns = [re.sub(r'[^a-zA-Z0-9]', '', c).upper() for c in df.columns]
    
    # Check for N1..N7 and rename to R1..R7 if R-cols are missing
    rename_map = {}
    for i in range(1, 8):
        if f"N{i}" in df.columns and f"R{i}" not in df.columns:
            rename_map[f"N{i}"] = f"R{i}"
            
    if rename_map:
        print(f"Renaming columns: {rename_map}")
        df.rename(columns=rename_map, inplace=True)
    
    # Filter for relevant columns
    cols = ["CONCURSO"] + [f"R{i}" for i in range(1, 8)]
    existing_cols = [c for c in cols if c in df.columns]
    
    if len(existing_cols) < 2:
        # Debugging: show what was found
        print(f"Available columns: {df.columns.tolist()}")
        raise ValueError(f"Could not find required columns (CONCURSO, R1..R7). Found: {df.columns.tolist()}")
        
    return df[existing_cols]

# ============================================
# CORE MODEL LOGIC
# ============================================
def build_pool_from_history_r1(r1_hist, pool_size, w_freq, w_rec, freq_pow, half_life):
    """
    Score(num) = w_freq * (freq_norm ^ freq_pow) + w_rec * exp(-gap / half_life)
    """
    # Filter for valid range (1 to RETRO_MAX_NUM) to avoid IndexErrors
    valid_mask = (r1_hist >= 1) & (r1_hist <= RETRO_MAX_NUM)
    r1_hist = r1_hist[valid_mask]
    
    N_hist = len(r1_hist)
    if N_hist == 0:
        return []
        
    flat = (r1_hist - 1).astype(int)

    # Frequency
    counts = np.bincount(flat, minlength=RETRO_MAX_NUM).astype(np.float32)
    freq_norm = counts / counts.max() if counts.max() > 0 else counts

    # Recency (gap since last appearance)
    last = np.full(RETRO_MAX_NUM, -1, dtype=int)
    for t, idx in enumerate(flat):
        last[idx] = t
    gap = (N_hist - 1 - last).astype(np.float32)
    gap[last < 0] = 1e9 # Check effectively infinite if never seen
    rec = np.exp(-gap / max(1.0, half_life)).astype(np.float32)

    score = (w_freq * np.power(freq_norm, freq_pow)) + (w_rec * rec)

    # Convert fixed numbers to 0-indexed
    fixed = [n for n in FIXED_NUMS if 1 <= n <= RETRO_MAX_NUM]
    fixed = list(dict.fromkeys(fixed))

    order = np.argsort(-score) # Descending score
    pool = []
    pool.extend(fixed)

    for idx in order:
        n = idx + 1
        if n in pool:
            continue
        pool.append(n)
        if len(pool) >= pool_size:
            break

    return pool[:pool_size]

def evaluate_pool_r1(pool_numbers, r1_target_data):
    pool = set(int(x) for x in pool_numbers)
    hits = np.fromiter((1 if int(x) in pool else 0 for x in r1_target_data), dtype=np.int8)
    
    n_used = len(hits)
    ge1 = int(hits.sum())
    mean_hits = float(hits.mean()) if n_used > 0 else 0.0
    
    return ge1, mean_hits, n_used

def run_optimization(target_col_data, concursos_all, col_name):
    # Retrieve global config
    _N_WF_TEST = int(globals().get("N_WF_TEST", 10))
    _N_VAL = int(globals().get("N_VAL", 30))
    _POOL_MIN = int(globals().get("POOL_MIN", 1))
    _POOL_MAX = int(globals().get("POOL_MAX", 5))
    _MAX_EVALS = int(globals().get("MAX_EVALS", 200))
    _SEED = int(globals().get("SEED", 42))
    
    N_TOTAL = len(target_col_data)
    TRAIN_END_IDX = N_TOTAL - _N_WF_TEST
    VAL_START_IDX_FIXED = TRAIN_END_IDX - _N_VAL
    
    print(f" Optimization Range for {col_name}: {concursos_all[VAL_START_IDX_FIXED]} - {concursos_all[TRAIN_END_IDX-1]}")

    space = {
        "start_frac": hp.uniform("start_frac", 0.0, 1.0),
        "pool_size":  hp.quniform("pool_size", _POOL_MIN, _POOL_MAX, 1),
        "w_freq":     hp.uniform("w_freq", 0.0, 2.0),
        "w_rec":      hp.uniform("w_rec", 0.0, 2.0),
        "freq_pow":   hp.uniform("freq_pow", 0.25, 3.0),
        "half_life":  hp.uniform("half_life", 2.0, 250.0),
    }

    def objective(params):
        pool_size = int(params["pool_size"])
        w_freq = float(params["w_freq"])
        w_rec = float(params["w_rec"])
        freq_pow = float(params["freq_pow"])
        half_life = float(params["half_life"])

        _MIN_HISTORY = int(globals().get("MIN_HISTORY", 100))
        hist_end_idx = VAL_START_IDX_FIXED
        max_start_idx = hist_end_idx - _MIN_HISTORY
        
        if max_start_idx < 0:
            return {"loss": 1e12, "status": STATUS_OK}

        start_idx = int(params["start_frac"] * max_start_idx)
        r_hist = target_col_data[start_idx:hist_end_idx]
        
        if len(r_hist) < _MIN_HISTORY:
            return {"loss": 1e12, "status": STATUS_OK}

        pool_numbers = build_pool_from_history_r1(
            r1_hist=r_hist,
            pool_size=pool_size,
            w_freq=w_freq,
            w_rec=w_rec,
            freq_pow=freq_pow,
            half_life=half_life
        )

        r_val_target = target_col_data[VAL_START_IDX_FIXED:TRAIN_END_IDX]
        ge1, mean_hits, n_used = evaluate_pool_r1(pool_numbers, r_val_target)

        if n_used == 0:
            return {"loss": 1e12, "status": STATUS_OK}

        mean_scaled = int(round(mean_hits * 1_000_000))
        lex = (ge1 * 1_000_000_000) + (mean_scaled * 1_000) - pool_size
        loss = -float(lex)

        return {
            "loss": loss,
            "status": STATUS_OK,
            "ge1": ge1,
            "mean_hits": mean_hits,
            "pool_size": pool_size
        }

    trials = Trials()
    best = fmin(
        fn=objective,
        space=space,
        algo=tpe.suggest,
        max_evals=_MAX_EVALS,
        trials=trials,
        rstate=np.random.default_rng(_SEED),
        show_progressbar=False 
    )
    
    return best, TRAIN_END_IDX, VAL_START_IDX_FIXED


# ============================================
# MAIN
# ============================================
def main():
    try:
        with open("prediction_result.txt", "w", encoding="utf-8") as f:
            def print_to_file(*args, **kwargs):
                print(*args, **kwargs, file=f)
                print(*args, **kwargs)

            df = load_data(DATA_FILE)
            last_concurso = df['CONCURSO'].iloc[-1]
            print_to_file(f"Data Loaded: {len(df)} records. Last Concurso: {last_concurso}")
            print_to_file(f"Generating Prediction for Concurso: {last_concurso + 1}")
            
            concursos_all = df["CONCURSO"].values
            
            for col_name in TARGET_COLS:
                if col_name not in df.columns:
                    continue
                    
                print_to_file(f"\n=== Optimizing for {col_name} ===")
                target_data = df[col_name].values.astype(int)
                
                best, train_end_idx, val_start_idx = run_optimization(target_data, concursos_all, col_name)
                
                # Build Prediction
                best_pool_size = int(best["pool_size"])
                best_w_freq = float(best["w_freq"])
                best_w_rec = float(best["w_rec"])
                best_freq_pow = float(best["freq_pow"])
                best_half_life = float(best["half_life"])
                
                max_start_idx = val_start_idx - MIN_HISTORY
                start_idx = int(float(best["start_frac"]) * max_start_idx)
                
                r_hist_full = target_data[start_idx:] 
                
                prediction_pool = build_pool_from_history_r1(
                    r1_hist=r_hist_full,
                    pool_size=best_pool_size,
                    w_freq=best_w_freq,
                    w_rec=best_w_rec,
                    freq_pow=best_freq_pow,
                    half_life=best_half_life
                )
                
                print_to_file(f"🔮 PREDICTION {col_name}: {sorted(prediction_pool)}")
                print_to_file(f"   (Params: pool={best_pool_size}, w_freq={best_w_freq:.2f}, w_rec={best_w_rec:.2f}, history={concursos_all[start_idx]}..{last_concurso})")
            
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
