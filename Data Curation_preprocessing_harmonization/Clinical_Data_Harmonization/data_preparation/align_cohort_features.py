from __future__ import print_function
from pathlib import Path
import pandas as pd

import argparse
from utils.data_io_utils import load_table, workbook_output

def main():
    p = argparse.ArgumentParser(description="Align and stack Main and Pilot cohorts, retaining era-specific fields.")
    p.add_argument('--main', type=Path, required=True)
    p.add_argument('--pilot', type=Path, required=True)
    p.add_argument('--main-id', default='StudyID')
    p.add_argument('--pilot-id', default='VONDA_SASSIGNEDDEIDENTIFIEDNUMBER')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    FILE_PATH1, FILE_PATH2 = args.main, args.pilot
    if FILE_PATH1.resolve() == FILE_PATH2.resolve():
        p.error('Main and Pilot inputs must differ.')
    ID_A, ID_B = args.main_id, args.pilot_id
    COMMON_ID_NAME = 'StudyID'
    OUT = workbook_output(args.output, FILE_PATH1, FILE_PATH2)
    load_any = load_table

    print("="*60); print("LOADING"); print("="*60)
    a = load_any(FILE_PATH1)
    b = load_any(FILE_PATH2)
    LABEL_A = "main"              # tag for rows from File A
    LABEL_B = "pilot"  
    print("File A: shape {}".format(a.shape))
    print("File B: shape {}".format(b.shape))
 
    if ID_A not in a.columns: raise ValueError("Missing Main ID column")
    if ID_B not in b.columns: raise ValueError("Missing Pilot ID column")
 
    # rename both ID columns to the common name so shared columns align
    a = a.rename(columns={ID_A: COMMON_ID_NAME})
    b = b.rename(columns={ID_B: COMMON_ID_NAME})
 
    # =============================================================================
    # COLUMN COMPARISON
    # =============================================================================
    print("\n" + "="*60); print("COLUMN COMPARISON"); print("="*60)
    cols_a, cols_b = set(a.columns), set(b.columns)
    shared = sorted(cols_a & cols_b)
    only_a = sorted(cols_a - cols_b)
    only_b = sorted(cols_b - cols_a)
 
    print("\nSHARED columns ({}) - these will MERGE into single columns:".format(len(shared)))
    for c in shared: print("   ", c)
    print("\nEXTRA in File A only ({}):".format(len(only_a)))
    for c in only_a: print("   ", c)
    print("\nEXTRA in File B only ({}):".format(len(only_b)))
    for c in only_b: print("   ", c)
 
    if only_a or only_b:
        print("\nNOTE: extra columns are KEPT. Rows from the file that lacks")
        print("      a column get NaN there (concat aligns by column name).")
 
    # =============================================================================
    # STACK (concatenate rows)
    # =============================================================================
    print("\n" + "="*60); print("STACKING ROWS"); print("="*60)
    a = a.copy(); b = b.copy()
    for frame, label in [(a, LABEL_A), (b, LABEL_B)]:
        if frame.empty:
            raise ValueError('Empty cohort: ' + label)
        for key in ('cohort', 'source_file'):
            if key in frame and not frame[key].astype(str).str.strip().str.lower().eq(label).all():
                raise ValueError('Existing cohort labels conflict with ' + label)
        frame['source_file'] = label
        frame['cohort'] = label
 
    # concat aligns by column name automatically; shared cols become one column
    combined = pd.concat([a, b], axis=0, ignore_index=True, sort=False)
 
    print("Rows A: {}  +  Rows B: {}  =  Combined: {}".format(len(a), len(b), len(combined)))
    print("Total columns in combined: {}".format(combined.shape[1]))
    print("\nRow count by source:")
    print(combined["source_file"].value_counts().to_string())
 
    # quick duplicate-ID check across files
    dup_ids = combined[COMMON_ID_NAME].astype(str).str.strip()
    n_dup = dup_ids.duplicated().sum()
    if n_dup:
        print("\nNOTE: {} duplicate IDs across the combined file.".format(n_dup))
        print("      (Expected 0 if the two files are different patients.)")
 
    # =============================================================================
    # SAVE
    # =============================================================================
    outp = Path(OUT); outp.parent.mkdir(parents=True, exist_ok=True)
    if outp.suffix.lower() in (".xlsx",".xls"):
        combined.to_excel(str(outp), index=False, engine="openpyxl")
    else:
        combined.to_csv(str(outp), index=False)
    print("\nSaved combined dataset to:", str(outp))
    print("DONE.")

if __name__ == "__main__":
    main()
