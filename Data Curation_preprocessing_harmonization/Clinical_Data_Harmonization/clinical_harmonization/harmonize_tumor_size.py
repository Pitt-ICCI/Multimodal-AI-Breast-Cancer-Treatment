"""
Fill SizeOfTumor in the harmonised file using 3 source columns, in priority:
   1. TumorSizeSummary   (highest priority)
   2. SizeOfTumor
   3. CSTumorSize
If none available (or all are sentinel/unknown codes), leave numeric missing.

Source and target files are provided by the caller.
Matched by patient ID.

Handles SEER sentinel codes (000/988/990/998/999 etc.) so placeholder
codes are treated as unknown, not as real sizes.

Logs every step + counts. Original file not overwritten (separate output).
Compatible Python 3.6+.
"""
from __future__ import print_function
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

# =============================================================================
# PATHS + SETTINGS  (edit these)
# =============================================================================
import argparse
from utils.data_io_utils import load_table, workbook_output
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--target', type=Path, required=True)
    p.add_argument('--source-id', default='StudyID')
    p.add_argument('--target-id', default='StudyID')
    p.add_argument('--target-cohort', required=True, choices=['main', 'pilot'])
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    SOURCE_FILE, TARGET_FILE = args.source, args.target
    ID_SOURCE, ID_TARGET = args.source_id, args.target_id

    # priority order of source columns (first = highest priority)
    PRIORITY = ["TumorSizeSummary", "SizeOfTumor", "CSTumorSize"]

    # SEER sentinel / non-size codes -> treat as unknown (NOT a real size)
    # Common SEER tumor-size codes: 000=no tumor, 988=N/A, 989-998=ranges/codes, 999=unknown
    SENTINELS = {0, 888, 988, 989, 990, 991, 992, 993, 994, 995, 996, 997, 998, 999}
    TREAT_GE = 990   # also treat any value >= this as a code, not a size

    OUT_FILE = workbook_output(args.output, SOURCE_FILE, TARGET_FILE)
    OUT_DIR = OUT_FILE.parent
    LOG_FILE = OUT_FILE.with_suffix('.log')
    if LOG_FILE.exists() or LOG_FILE.resolve() in (SOURCE_FILE.resolve(), TARGET_FILE.resolve()):
        raise FileExistsError('Choose another output to avoid overwriting a log or input.')
    # =============================================================================

    _log = []
    def log(m=""):
        print(m); _log.append(str(m))

    def load_any(p):
        p = Path(p)
        if p.suffix.lower() in (".xlsx",".xls"):
            return pd.read_excel(str(p), engine="openpyxl")
        return pd.read_csv(str(p))

    log("="*64)
    log("FILL SizeOfTumor — priority coalesce")
    log("Run: {}".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    log("="*64)

    # ---- load ----
    src = load_table(SOURCE_FILE)
    tgt = load_table(TARGET_FILE)
    cohort_col = "cohort" if "cohort" in tgt else "source_file" if "source_file" in tgt else None
    if cohort_col is None:
        raise ValueError("Target must contain cohort or source_file to restrict cross-file ID matching.")
    match_cohort = tgt[cohort_col].astype(str).str.strip().str.lower().eq(args.target_cohort)
    if not match_cohort.any(): raise ValueError("Requested target cohort is absent.")
    log("Source shape: {}".format(src.shape))
    log("Target shape: {}".format(tgt.shape))

    # ---- checks ----
    for col in PRIORITY:
        if col not in src.columns:
            log("  WARNING: source column '{}' not found - will be skipped".format(col))
    assert ID_SOURCE in src.columns, "ID '{}' not in source. Cols: {}".format(ID_SOURCE, list(src.columns)[:15])
    assert ID_TARGET in tgt.columns, "ID '{}' not in target. Cols: {}".format(ID_TARGET, list(tgt.columns)[:15])

    # --- diagnostic: do the IDs actually overlap? ---
    _src_ids = set(src[ID_SOURCE].astype(str).str.strip())
    _tgt_ids = set(tgt[ID_TARGET].astype(str).str.strip())
    _overlap = _src_ids & _tgt_ids
    log("\nID OVERLAP CHECK:")
    log("  unique source IDs: {}".format(len(_src_ids)))
    log("  unique target IDs: {}".format(len(_tgt_ids)))
    log("  overlapping IDs   : {}".format(len(_overlap)))
    if len(_overlap) == 0:
        log("  *** WARNING: NO IDs overlap - check ID formats!")
        log("      (target may mix Pilot+Main IDs in different formats.)")

    present_priority = [c for c in PRIORITY if c in src.columns]
    log("\nUsing source columns in priority order: {}".format(present_priority))

    # ---- clean a size value: return float mm, or NaN if sentinel/unknown ----
    def clean_size(v):
        try:
            x = float(str(v).strip())
        except (ValueError, TypeError):
            return np.nan
        if not np.isfinite(x): return np.nan
        if int(x) in SENTINELS: return np.nan
        if x >= TREAT_GE: return np.nan
        if x < 0: return np.nan
        return x

    # ---- build the coalesced size per source row ----
    log("\n" + "="*64)
    log("COALESCING source columns (priority order)")
    log("="*64)
    coalesced = pd.Series([np.nan]*len(src), index=src.index, dtype="float64")
    for col in present_priority:
        cleaned = src[col].apply(clean_size)
        filled_before = coalesced.notna().sum()
        coalesced = coalesced.where(coalesced.notna(), cleaned)  # keep existing, fill gaps
        gained = coalesced.notna().sum() - filled_before
        log("  after '{}': {} rows have a size (+{} from this column)".format(
            col, int(coalesced.notna().sum()), int(gained)))
        # report how many raw values were sentinels in this column
        raw_nonnull = src[col].notna().sum()
        kept = cleaned.notna().sum()
        log("     ('{}' had {} non-null raw values, {} valid sizes after removing codes)".format(
            col, int(raw_nonnull), int(kept)))

    src["_size_coalesced"] = coalesced
    log("\nTotal source rows with a valid size: {} / {}".format(
        int(coalesced.notna().sum()), len(src)))

    # ---- map source ID -> coalesced size ----
    src[ID_SOURCE] = src[ID_SOURCE].astype('string').str.strip().replace('', pd.NA)
    valid_src = src.dropna(subset=[ID_SOURCE, '_size_coalesced'])
    if valid_src.groupby(ID_SOURCE)['_size_coalesced'].nunique().gt(1).any():
        raise ValueError('Conflicting tumor sizes for duplicate source IDs; resolve before matching.')
    size_map = valid_src.set_index(ID_SOURCE)['_size_coalesced'].to_dict()

    # ---- apply to target ----
    log("\n" + "="*64)
    log("FILLING SizeOfTumor in target copy")
    log("="*64)
    target_ids = tgt[ID_TARGET].astype("string").str.strip()

    if "SizeOfTumor" not in tgt.columns:
        tgt["SizeOfTumor"] = np.nan

    # how many matched
    matched = (target_ids.isin(size_map) & match_cohort).sum()
    log("  Target rows matched to a source size: {} / {}".format(int(matched), len(tgt)))

    def fill_row(row):
        sid = target_ids.loc[row.name]
        if match_cohort.loc[row.name] and pd.notna(sid) and sid in size_map:
            return size_map[sid]              # priority source value
        # fall back to whatever SizeOfTumor already holds (cleaned)
        existing = clean_size(row["SizeOfTumor"])
        return existing                        # NaN if none

    tgt["SizeOfTumor"] = tgt.apply(fill_row, axis=1)

    # Keep tumor size numeric; unavailable values remain NaN.
    n_missing = int(tgt['SizeOfTumor'].isna().sum())
    log('Rows still without a size: {}'.format(n_missing))

    # ---- summary ----
    log("\n" + "="*64)
    log("RESULT SUMMARY")
    log("="*64)
    known = tgt["SizeOfTumor"].notna().sum()
    log("  SizeOfTumor known:   {}".format(int(known)))
    log("  SizeOfTumor Unknown: {}".format(int(tgt["SizeOfTumor"].isna().sum())))
    # quick describe on the numeric ones
    numeric_sizes = pd.to_numeric(tgt["SizeOfTumor"], errors="coerce").dropna()
    if len(numeric_sizes):
        log("  size (mm) median={:.0f}  mean={:.0f}  min={:.0f}  max={:.0f}".format(
            numeric_sizes.median(), numeric_sizes.mean(), numeric_sizes.min(), numeric_sizes.max()))

    # ---- save ----
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tgt.to_excel(str(OUT_FILE), index=False, engine="openpyxl")
    log("\nSaved -> {}".format(OUT_FILE))
    with open(str(LOG_FILE),"w") as f: f.write("\n".join(_log))
    print("\nLog -> {}".format(LOG_FILE))
    print("DONE.")

if __name__ == "__main__":
    main()
