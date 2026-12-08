"""
Fix over-applied 'Unknown' labels in NUMERIC columns
=====================================================
Problem: some numeric columns (age, tumor size, doses, counts) had their
missing values labelled as the string 'Unknown'. That silently converts a
numeric feature into a categorical one, loses its numeric meaning, and
destabilises scale-sensitive models (e.g. Lasso).

Fix: for each column, look at the non-'Unknown' values.
  - If they are ALL numeric  -> the column is numeric that got contaminated:
        replace 'Unknown' with NaN and cast the column back to numeric.
        (Missing values are then handled by imputation at modelling time.)
  - Otherwise (genuine categorical) -> leave 'Unknown' as-is (correct).

Outcome/cohort/ID columns are never touched. Reports every column it fixes.
Writes a corrected copy (does NOT overwrite the input). Python 3.6+.
"""
from __future__ import print_function
from pathlib import Path
from datetime import datetime
import numpy as np, pandas as pd

# =============================================================================
from utils.data_io_utils import input_output_args, workbook_output, load_table, is_protected
def main():
    args = input_output_args(__doc__)
    IN_FILE = args.input
    OUT_FILE = workbook_output(args.output, IN_FILE)
    LOG_FILE = OUT_FILE.with_suffix('.log')
    if LOG_FILE.exists() or LOG_FILE.resolve() == IN_FILE.resolve():
        raise FileExistsError('Choose a different output to avoid overwriting a log or input.')
    UNKNOWN_TOKENS = {"Unknown", "unknown", "UNKNOWN"}
    # =============================================================================

    _log=[]
    def log(m=""):
        print(m); _log.append(str(m))

    def load_any(p):
        p=Path(p)
        if p.suffix.lower() in (".xlsx",".xls"): return pd.read_excel(str(p), engine="openpyxl")
        return pd.read_csv(str(p))

    def is_numeric_string(x):
        try:
            float(str(x)); return True
        except (ValueError, TypeError):
            return False

    log("="*64)
    log("FIX over-applied 'Unknown' in numeric columns")
    log("Run: {}".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    log("="*64)

    df = load_table(IN_FILE)
    log("Loaded: {}".format(df.shape))

    before_unknown = int(df.astype(str).isin(UNKNOWN_TOKENS).sum().sum())
    before_nan     = int(df.isna().sum().sum())
    log("Before: Unknown cells={}, NaN cells={}".format(before_unknown, before_nan))

    fixed_cols=[]; kept_cat=[]
    for c in df.columns:
        if is_protected(c):
            continue
        col = df[c]
        # mask of cells that are an 'Unknown' token
        unk_mask = col.astype(str).isin(UNKNOWN_TOKENS)
        n_unk = int(unk_mask.sum())
        if n_unk == 0:
            continue
        # look at the non-Unknown, non-null values
        rest = col[~unk_mask].dropna()
        if len(rest) == 0:
            continue
        all_numeric = all(is_numeric_string(v) for v in rest.unique())
        if all_numeric:
            # numeric column contaminated with 'Unknown' -> revert to NaN + numeric
            df[c] = pd.to_numeric(col.where(~unk_mask, np.nan), errors="coerce")
            fixed_cols.append((c, n_unk))
        else:
            kept_cat.append((c, n_unk))

    log("\nNUMERIC columns fixed ('Unknown' -> NaN, cast numeric):")
    if fixed_cols:
        for c,n in fixed_cols:
            log("   {:36s} {} cells reverted".format(c, n))
    else:
        log("   (none — no numeric column had 'Unknown' labels)")

    log("\nCATEGORICAL columns left unchanged ('Unknown' kept, correct):")
    for c,n in kept_cat[:40]:
        log("   {:36s} {} Unknown".format(c, n))
    if len(kept_cat) > 40:
        log("   ... (+{} more)".format(len(kept_cat)-40))

    after_unknown = int(df.astype(str).isin(UNKNOWN_TOKENS).sum().sum())
    after_nan     = int(df.isna().sum().sum())
    log("\nAfter:  Unknown cells={}, NaN cells={}".format(after_unknown, after_nan))
    log("Reverted {} 'Unknown' cells across {} numeric columns.".format(
        before_unknown-after_unknown, len(fixed_cols)))

    df.to_excel(str(OUT_FILE), index=False, engine="openpyxl")
    log("\nSaved corrected file -> {}".format(OUT_FILE))
    log("(original file untouched)")
    with open(str(LOG_FILE),"w") as f: f.write("\n".join(_log))
    print("\nDONE.")

if __name__ == "__main__":
    main()
