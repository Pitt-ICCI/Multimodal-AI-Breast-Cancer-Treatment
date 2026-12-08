"""Default paths, cohort definition and clinical features."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = PROJECT_ROOT / "data" / "images"          # <group folder>/<Study ID>/<exam>/<view>_<side>.jpg
CLINICAL_XLSX = PROJECT_ROOT / "data" / "clinical.xlsx"  # one sheet per outcome group
RUNS_DIR = PROJECT_ROOT / "runs"

ID_COL = "Study ID"

# clinical spreadsheet: sheet name -> outcome group
SHEETS = {
    "No Recurrence noPHI": "no_recurrence",
    "No Recurrence Batch 2": "no_recurrence",
    "Multiple Primary": "new_primary",
    "Local Reg Rec noPHI": "local_recurrence",
    "Dist Rec noPHI": "distant_recurrence",
}
# image folders: outcome group -> folder name under IMAGE_DIR
IMAGE_FOLDERS = {
    "no_recurrence": "No_Recurrence",
    "new_primary": "Primary",
    "local_recurrence": "Local_Recurrence",
    "distant_recurrence": "Dist_Recurrence",
}
# Task 1: recurrence-free vs new primary cancer.
# Task 2: recurrence-free vs any recurrence (new primary, in-breast/local, distant).
TASKS = {
    1: {"no_recurrence": 0, "new_primary": 1},
    2: {"no_recurrence": 0, "new_primary": 1, "local_recurrence": 1, "distant_recurrence": 1},
}

# Model input order. Exam folders: baseline (pre-treatment) and follow_up_1 (post-treatment).
EXAMS = {"baseline": "baseline", "follow_up_1": "followup"}
VIEWS = ("CC", "MLO")
IMAGE_COLS = ["baseline_CC", "baseline_MLO", "followup_CC", "followup_MLO"]

# The 15 clinical variables. "continuous" -> median-imputed and z-scored; "categorical" -> one-hot over every
# level seen in training (registry codes such as 988/998 or grade 9 are categories, not numbers).
CLINICAL_FEATURES = {
    "Age at Diagnosis": "continuous",
    "Grade/Differentiation": "categorical",
    "Pathologic T": "categorical",
    "Pathologic N": "categorical",
    "Pathologic Stage Group": "categorical",
    "Race 1-Description": "categorical",
    "Postmenopausal-Description": "categorical",
    "Tumor Marker #1 ER-Description": "categorical",
    "Tumor Marker #2 PR-Description": "categorical",
    "CS Site-Specific Factor 9-HER2 interpretation": "categorical",
    "CS Site-Specific Factor 11 FISH interpretation": "categorical",
    "CS Site-Specific Factor 22-Multigene Signature Method": "categorical",
    "CS Site-Specific Factor 23-Multigene signature results": "categorical",
    "1st Course Chemotherapy Summ-Desc": "categorical",
    "Boost RT Modality-Desc": "categorical",
}
# TNM columns: some sheets write "pT1b" / "pN0" for the "p1B" / "p0" used elsewhere; harmonised on loading
TNM_FEATURES = ("Pathologic T", "Pathologic N")
