"""
UPMC harmonisation — final cleanup: label remaining categorical NaNs as 'Unknown'
==================================================================================
Applies the project's missingness principle consistently across all remaining
categorical columns: a missing categorical value becomes an explicit 'Unknown'
category (never merged into a known value).

- Categorical columns with NaN  -> 'Unknown'  (in place)
- Numeric columns with NaN       -> left as NaN (handled at the modelling stage
                                     via imputation; not fabricated here)
- Outcome (event, time_days) and cohort column are never touched.

Logs before/after 'Unknown' counts per column. Writes to a separate output file.
Compatible Python 3.6+.
"""
from __future__ import print_function
from pathlib import Path
from datetime import datetime
import pandas as pd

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

    log("="*64)
    log("FINALISE — label remaining categorical NaN as 'Unknown'")
    log("Run: {}".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    log("="*64)

    df = load_table(IN_FILE)
    log("Loaded shape: {}".format(df.shape))

    cat_done=[]; num_left=[]
    for c in df.columns:
        if is_protected(c): continue
        n_nan = df[c].isna().sum()
        if n_nan==0: continue
        if pd.api.types.is_numeric_dtype(df[c]):
            num_left.append((c, int(n_nan)))
        else:
            df[c] = df[c].astype(object).where(df[c].notna(), "Unknown")
            cat_done.append((c, int(n_nan)))

    log("\nCATEGORICAL columns set to 'Unknown' (count = rows relabelled):")
    for c,n in cat_done:
        log("   {:36s} {}".format(c, n))

    log("\nNUMERIC columns left as NaN (imputed at modelling stage, not fabricated):")
    for c,n in num_left:
        log("   {:36s} {} NaN".format(c, n))

    # sanity: confirm no categorical NaN remains
    remaining = [c for c in df.columns
                 if not is_protected(c) and not pd.api.types.is_numeric_dtype(df[c])
                 and df[c].isna().sum()>0]
    log("\nCategorical columns still containing NaN after cleanup: {}".format(len(remaining)))
    if remaining: log("   (unexpected) {}".format(remaining))

    df.to_excel(str(OUT_FILE), index=False, engine="openpyxl")
    log("\nSaved -> {}".format(OUT_FILE))
    with open(str(LOG_FILE),"w") as f: f.write("\n".join(_log))
    print("\nLog -> {}".format(LOG_FILE))
    print("DONE.")

if __name__ == "__main__":
    main()
