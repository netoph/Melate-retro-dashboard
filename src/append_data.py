import pandas as pd
import os

# Define file path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.dirname(BASE_DIR)
DATA_FILE = os.path.join(DATA_DIR, "Melate-Retronatural_con_similitud.csv")

# New data provided by user
# 1606	07/02/2026	05 07 15 25 29 32-10
# 1607	10/02/2026	06 10 11 12 24 26-21
# Note: The CSV format seems to be:
# CONCURSO,OK,NO,FECHA,R1,R2,R3,R4,R5,R6,R7,BOLSA,millones,?,total_sum,r1,r2,r3,r4,r5,r6,r7,sum_r

new_rows = [
    {
        "CONCURSO": 1606,
        "R1": 5, "R2": 7, "R3": 15, "R4": 25, "R5": 29, "R6": 32, "R7": 10,
        "FECHA": "07/02/2026",
        # Fill other columns with placeholders/calculations to match schema roughly
        "OK": "OK", "NO": "NO", 
        "BOLSA": "0", "millones": "0", "?": "0", "total_sum": 0, # Placeholders
        # The file has duplicate columns r1..r7 at the end usually sorted, but let's just stick to the main ones if possible or duplicate
    },
    {
        "CONCURSO": 1607,
        "R1": 6, "R2": 10, "R3": 11, "R4": 12, "R5": 24, "R6": 26, "R7": 21,
        "FECHA": "10/02/2026",
        "OK": "OK", "NO": "NO", 
        "BOLSA": "0", "millones": "0", "?": "0", "total_sum": 0
    },
    {
        "CONCURSO": 1608,
        "R1": 4, "R2": 7, "R3": 23, "R4": 30, "R5": 38, "R6": 39, "R7": 25,
        "FECHA": "14/02/2026", # Approx date based on user report time
        "OK": "OK", "NO": "NO", 
        "BOLSA": "0", "millones": "0", "?": "0", "total_sum": 0
    }
]

def append_data():
    if not os.path.exists(DATA_FILE):
        print(f"Error: File not found at {DATA_FILE}")
        return

    import re
    df = pd.read_csv(DATA_FILE)
    # Normalize column names: remove BOM, non-alphanumeric, etc.
    df.columns = [re.sub(r'[^a-zA-Z0-9]', '', c).upper() for c in df.columns]
    print(f"Original Row Count: {len(df)}")
    print(f"Columns: {df.columns.tolist()}")
    
    # We expect 'CONCURSO' now
    if 'CONCURSO' not in df.columns:
        print("Error: Could not find CONCURSO column even after cleaning.")
        return

    print(f"Last Concurso: {df.iloc[-1]['CONCURSO']}")

    # Check if 1606/1607 already exist to avoid duplicates
    existing_concursos = df['CONCURSO'].astype(int).tolist()
    
    rows_to_add = []
    for row in new_rows:
        if row['CONCURSO'] not in existing_concursos:
            # Create a Series with matching index to df
            # We need to map our simple dict to the actual columns of the CSV
            # valid columns in CSV: CONCURSO,OK,NO,FECHA,R1,R2,R3,R4,R5,R6,R7,...
            
            # Construct a row dictionary that matches the target DataFrame columns
            new_row = {}
            for col in df.columns:
                col_clean = col.strip()
                if col_clean in row:
                    new_row[col] = row[col_clean]
                elif col_clean in ["N1", "N2", "N3", "N4", "N5", "N6", "N7"]: # Some CSVs use N instead of R
                     ridx = col_clean.replace("N", "R")
                     if ridx in row:
                         new_row[col] = row[ridx]
                else:
                    new_row[col] = 0 # Default for unknown numeric/text cols
                    
            rows_to_add.append(new_row)
    
    if rows_to_add:
        df_new = pd.DataFrame(rows_to_add)
        # align columns
        df_new = df_new[df.columns]
        
        # Append
        df = pd.concat([df, df_new], ignore_index=True)
        
        # Save
        df.to_csv(DATA_FILE, index=False)
        print(f"Added {len(df_new)} new rows.")
        print(f"New Last Concurso: {df.iloc[-1]['CONCURSO']}")
    else:
        print("No new rows to add (already exist).")

if __name__ == "__main__":
    append_data()
