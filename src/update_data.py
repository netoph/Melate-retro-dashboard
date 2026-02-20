"""
update_data.py  — Corrige filas 1606-1608 y agrega 1609 en Melate-Retronatural_con_similitud.csv
Draws data (confirmed):
  1606 | 07/02/2026 | 5,7,15,25,29,32 | A=10 | WSUMA7=5+7+10+15+25+29+32=123
  1607 | 10/02/2026 | 6,10,11,12,24,26 | A=21 | WSUMA7=6+10+11+12+21+24+26=110
  1608 | 14/02/2026 | 4,7,23,30,38,39 | A=25 | WSUMA7=4+7+23+25+30+38+39=166
  1609 | 17/02/2026 | 4,9,15,20,24,34 | A=31 | WSUMA7=4+9+15+20+24+31+34=137
"""
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.dirname(BASE_DIR)
SIM_FILE = os.path.join(DATA_DIR, "Melate-Retronatural_con_similitud.csv")

# Definición de los sorteos correctos
DRAWS = [
    {
        "CONCURSO": 1606, "STATUS": "OK", "DUPKIND": "NO",
        "FECHAPARSED": "07/02/2026 00:00",
        "N1": 5, "N2": 7, "N3": 15, "N4": 25, "N5": 29, "N6": 32, "A": 10,
        "RESULTADONATURALDEMELATERETRO": "5, 7, 15, 25, 29, 32",
        "BOLSAGARANTIZADA": "5 million pesos", "SOURCE": "MANUAL_ADD",
        "ROWIDX": 0, "SCORE": 0,
        "WN1": 5, "WN2": 7, "WN3": 10, "WN4": 15, "WN5": 25, "WN6": 29, "WN7": 32,
        "WSUMA7": 123
    },
    {
        "CONCURSO": 1607, "STATUS": "OK", "DUPKIND": "NO",
        "FECHAPARSED": "10/02/2026 00:00",
        "N1": 6, "N2": 10, "N3": 11, "N4": 12, "N5": 24, "N6": 26, "A": 21,
        "RESULTADONATURALDEMELATERETRO": "6, 10, 11, 12, 24, 26",
        "BOLSAGARANTIZADA": "5 million pesos", "SOURCE": "MANUAL_ADD",
        "ROWIDX": 0, "SCORE": 0,
        "WN1": 6, "WN2": 10, "WN3": 11, "WN4": 12, "WN5": 21, "WN6": 24, "WN7": 26,
        "WSUMA7": 110
    },
    {
        "CONCURSO": 1608, "STATUS": "OK", "DUPKIND": "NO",
        "FECHAPARSED": "14/02/2026 00:00",
        "N1": 4, "N2": 7, "N3": 23, "N4": 30, "N5": 38, "N6": 39, "A": 25,
        "RESULTADONATURALDEMELATERETRO": "4, 7, 23, 30, 38, 39",
        "BOLSAGARANTIZADA": "5 million pesos", "SOURCE": "MANUAL_ADD",
        "ROWIDX": 0, "SCORE": 0,
        "WN1": 4, "WN2": 7, "WN3": 23, "WN4": 25, "WN5": 30, "WN6": 38, "WN7": 39,
        "WSUMA7": 166
    },
    {
        "CONCURSO": 1609, "STATUS": "OK", "DUPKIND": "NO",
        "FECHAPARSED": "17/02/2026 00:00",
        "N1": 4, "N2": 9, "N3": 15, "N4": 20, "N5": 24, "N6": 34, "A": 31,
        "RESULTADONATURALDEMELATERETRO": "4, 9, 15, 20, 24, 34",
        "BOLSAGARANTIZADA": "5 million pesos", "SOURCE": "MANUAL_ADD",
        "ROWIDX": 0, "SCORE": 0,
        "WN1": 4, "WN2": 9, "WN3": 15, "WN4": 20, "WN5": 24, "WN6": 31, "WN7": 34,
        "WSUMA7": 137
    },
]

def update_similitud():
    df = pd.read_csv(SIM_FILE)
    print(f"Loaded: {len(df)} rows. Columns: {df.columns.tolist()}")
    
    for draw in DRAWS:
        c = draw["CONCURSO"]
        mask = df["CONCURSO"] == c
        if mask.any():
            print(f"  Fixing concurso {c} (row exists, updating)...")
            for col, val in draw.items():
                if col in df.columns:
                    df.loc[mask, col] = val
        else:
            print(f"  Appending concurso {c} (new row)...")
            new_row = {col: draw.get(col, 0) for col in df.columns}
            new_df = pd.DataFrame([new_row])
            df = pd.concat([df, new_df], ignore_index=True)
    
    df.to_csv(SIM_FILE, index=False)
    print(f"\nDone! Last concurso: {df['CONCURSO'].iloc[-1]}")
    print(df[df['CONCURSO'] >= 1606].to_string())

if __name__ == "__main__":
    update_similitud()
