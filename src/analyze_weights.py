import pandas as pd
import numpy as np
import os

# File paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.dirname(BASE_DIR)
CATALOG_FILE = os.path.join(DATA_DIR, "Retro_catalogo_pesos_por_set.csv")
MAIN_FILE = os.path.join(DATA_DIR, "Melate-Retronatural_con_similitud.csv")

def analyze_weights():
    print("--- Loading Data ---")
    if not os.path.exists(CATALOG_FILE):
        print(f"Error: Catalog file not found at {CATALOG_FILE}")
        return
    if not os.path.exists(MAIN_FILE):
        print(f"Error: Main data file not found at {MAIN_FILE}")
        return

    df_catalog = pd.read_csv(CATALOG_FILE)
    df_main = pd.read_csv(MAIN_FILE)

    print(f"Catalog loaded: {df_catalog.shape} columns: {df_catalog.columns.tolist()}")
    print(f"Main loaded: {df_main.shape} columns: {df_main.columns.tolist()}")

    print("\n--- Catalog Analysis ---")
    print(df_catalog.describe())

    # Check for weight columns in main file
    w_cols = [c for c in df_main.columns if c.startswith('w_N')]
    print(f"\n--- Main File Weight Columns: {len(w_cols)} ---")
    print(w_cols)
    
    if w_cols:
        print(df_main[w_cols].describe())
        
        # Validation: Check if values in main file exist in catalog
        catalog_weights = set(df_catalog['w'].unique())
        print(f"\nUnique weights in catalog: {len(catalog_weights)}")
        
        main_weights = pd.unique(df_main[w_cols].values.ravel('K'))
        main_weights = main_weights[~np.isnan(main_weights)] # remove nan
        
        print(f"Unique weights in main file: {len(main_weights)}")
        
        missing = [w for w in main_weights if w not in catalog_weights]
        if missing:
             print(f"WARNING: {len(missing)} weight values in main file are NOT in the catalog.")
             print(f"Sample missing: {missing[:5]}")
        else:
            print("SUCCESS: All weight values in main file correspond to values in the catalog.")

    else:
        print("WARNING: No columns starting with 'w_N' found in main file.")

if __name__ == "__main__":
    analyze_weights()
