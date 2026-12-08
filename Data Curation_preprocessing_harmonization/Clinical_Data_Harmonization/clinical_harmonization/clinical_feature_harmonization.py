"""
UPMC — Harmonisation Transforms (documented, logged)
======================================================
Applies clinical preprocessing/harmonisation steps to the harmonised data
file, logging EVERY change with before/after counts for reproducibility.

  1. Laterality_Desc     -> {Right, Left, Other} + counts
  2. MultiplicityCounter_Desc -> {One tumor, Multiple, Other, Unknown}
  3. received_RT == 0    -> RTVolumeGroup set to 'No RT'
  4. Treatment-summary fields are retained unchanged; no correction is implemented.
  5. Surgery_Broad       -> {BCS, Mastectomy, Re-excision, No Surgery, Unknown}

All changes -> a timestamped log file + a summary of counts.
Original file is NOT overwritten; output is a new file.
Compatible Python 3.6+.
"""
from __future__ import print_function
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

# =============================================================================
# PATHS  (edit if needed)
# =============================================================================
from utils.data_io_utils import input_output_args, workbook_output, load_table
def main():
    args = input_output_args(__doc__)
    IN_FILE = args.input
    OUT_FILE = workbook_output(args.output, IN_FILE)
    LOG_FILE = OUT_FILE.with_suffix('.log')
    if LOG_FILE.exists() or LOG_FILE.resolve() == IN_FILE.resolve():
        raise FileExistsError('Choose a different output to avoid overwriting a log or input.')

    # =============================================================================
    # LOGGING HELPER
    # =============================================================================
    _log_lines = []
    def log(msg=""):
        print(msg)
        _log_lines.append(str(msg))

    log("="*64)
    log("UPMC HARMONISATION TRANSFORM LOG")
    log("Run: {}".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    log("Input: {}".format(IN_FILE))
    log("="*64)

    def load_any(p):
        p = Path(p)
        if p.suffix.lower() in (".xlsx",".xls"):
            return pd.read_excel(str(p), engine="openpyxl")
        return pd.read_csv(str(p))

    df = load_table(IN_FILE)
    log("Loaded shape: {}".format(df.shape))

    def counts_block(series, title):
        log("\n  {}".format(title))
        vc = series.value_counts(dropna=False)
        for k,v in vc.items():
            log("    {!s:35s} {}".format(k, v))
        return vc


    # =============================================================================
    # 1. LATERALITY_DESC -> Right / Left / Other
    # =============================================================================
    log("\n" + "="*64)
    log("STEP 1 — Laterality_Desc -> {Right, Left, Other}")
    log("="*64)
    col = "Laterality_Desc"
    if col in df.columns:
        counts_block(df[col], "BEFORE:")
        def map_lat(v):
            s = str(v).strip().lower()
            if pd.isna(v) or s in ("", "unknown", "missing", "none"): return "Unknown"
            # Preserve unavailable values as Unknown.
            if s.startswith("right"): return "Right"
            if s.startswith("left"):  return "Left"
            return "Other"   # paired site, only one side, etc.
        df[col] = df[col].apply(map_lat)
        vc = counts_block(df[col], "AFTER (Laterality_Desc, updated in place):")
    else:
        log("  COLUMN NOT FOUND - skipped")


    # =============================================================================
    # 2. MultiplicityCounter_Desc -> One tumor / Multiple / Other / Unknown
    # =============================================================================
    log("\n" + "="*64)
    log("STEP 2 — MultiplicityCounter_Desc -> {One tumor, Multiple, Other, Unknown}")
    log("="*64)
    col = "MultiplicityCounter_Desc"
    if col in df.columns:
        counts_block(df[col], "BEFORE:")
        def map_mult(v):
            s = str(v).strip().lower()
            if s in ("nan","","none","missing"): return "Unknown"
            if "unknown" in s: return "Unknown"
            # Check multiple first (e.g., "more than one tumor").
            if any(k in s for k in ["multiple","more than one",">1","two or more","2 or more","multi"]):
                return "Multiple"
            if any(k in s for k in ["single","solitary","one ","1 tumor","one tumor","one focus"]):
                return "One tumor"
            return "Other"   # valid but not single/multiple
        df[col] = df[col].apply(map_mult)
        counts_block(df[col], "AFTER (MultiplicityCounter_Desc, updated in place):")
        log("\n  NOTE: verify the mapping matches your raw category text.")
        log("        If any real category fell into 'Other' wrongly, tell me the")
        log("        exact label and I will route it correctly.")
    else:
        log("  COLUMN NOT FOUND - skipped")


    # =============================================================================
    # 3. received_RT == 0  ->  RTVolumeGroup = 'No RT'
    # =============================================================================
    log("\n" + "="*64)
    log("STEP 3 — received_RT==0  ->  RTVolumeGroup = 'No RT'")
    log("="*64)
    if "received_RT" in df.columns and "RTVolumeGroup" in df.columns:
        rt = pd.to_numeric(df["received_RT"], errors="coerce")
        mask = (rt == 0)
        # what were those RTVolumeGroup values BEFORE?
        before_vals = df.loc[mask, "RTVolumeGroup"].value_counts(dropna=False)
        log("\n  received_RT==0 rows: {}".format(int(mask.sum())))
        log("  Their RTVolumeGroup BEFORE:")
        for k,v in before_vals.items():
            log("    {!s:35s} {}".format(k, v))
        # how many actually change (were not already 'No RT')?
        not_already = mask & (df["RTVolumeGroup"].astype(str).str.strip() != "No RT")
        df.loc[mask, "RTVolumeGroup"] = "No RT"
        log("\n  Rows changed to 'No RT': {}".format(int(not_already.sum())))
        counts_block(df["RTVolumeGroup"], "AFTER (RTVolumeGroup, updated in place):")
    else:
        log("  received_RT or RTVolumeGroup missing - skipped")


    # =============================================================================
    # 4. x1stCourseRxSummary — LEFT UNCHANGED
    #    Kept exactly as-is. Not dropped, not edited. (The derived
    #    received_* flags exist alongside it; no changes made to either.)
    # =============================================================================
    log("\n" + "="*64)
    log("STEP 4 — x1stCourseRxSummary LEFT UNCHANGED (no edit, no drop)")
    log("="*64)
    rx = "x1stCourseRxSummary"
    if rx in df.columns:
        log("  '{}' retained as-is. No modification.".format(rx))
    else:
        log("  '{}' not present in file.".format(rx))


    # =============================================================================
    # 5. Surgery_Broad -> BCS / Mastectomy / Re-excision / No Surgery / Unknown
    # =============================================================================
    log("\n" + "="*64)
    log("STEP 5 — Surgery_Broad -> {BCS, Mastectomy, Re-excision, No Surgery, Unknown}")
    log("="*64)
    col = "Surgery_Broad"
    if col in df.columns:
        counts_block(df[col], "BEFORE:")
        orig_surg = df[col].astype(str).str.strip().str.lower()  # snapshot BEFORE overwrite
        def map_surg(v):
            s = str(v).strip().lower()
            if s in ("nan","","none","missing"): return "Unknown"
            if "unknown" in s: return "Unknown"
            if s.startswith("bcs"): return "BCS"
            if s.startswith("mastectomy"): return "Mastectomy"
            if "re-excision" in s or "reexcision" in s: return "Re-excision"
            if "no surgery" in s: return "No Surgery"
            return "Unknown"   # anything unmapped -> Unknown (log below flags these)
        df[col] = df[col].apply(map_surg)
        counts_block(df[col], "AFTER (Surgery_Broad, updated in place):")
        # flag anything that landed in Unknown but was not originally blank/unknown
        unexpected = df[(df[col]=="Unknown") &
                        (~orig_surg.isin(["nan","","none","missing"])) &
                        (~orig_surg.str.contains("unknown"))]
        if len(unexpected):
            log("\n  WARNING: {} rows mapped to 'Unknown' but had a non-blank label:".format(len(unexpected)))
            # Count only; do not log raw unmapped values.
            log("  -> check these labels; they may need explicit routing.")
    else:
        log("  COLUMN NOT FOUND - skipped")


    # =============================================================================
    # SAVE
    # =============================================================================
    log("\n" + "="*64)
    log("SAVING")
    log("="*64)
    df.to_excel(str(OUT_FILE), index=False, engine="openpyxl")
    log("Transformed data -> {}".format(OUT_FILE))
    log("(Values updated IN PLACE in the original columns - no new columns")
    log(" added. A separate output file is written; your input file is not")
    log(" overwritten unless IN_FILE and OUT_FILE point to the same path.)")

    # write the log
    with open(str(LOG_FILE), "w") as f:
        f.write("\n".join(_log_lines))
    print("\nLog written ->", LOG_FILE)
    print("DONE.")

if __name__ == "__main__":
    main()
