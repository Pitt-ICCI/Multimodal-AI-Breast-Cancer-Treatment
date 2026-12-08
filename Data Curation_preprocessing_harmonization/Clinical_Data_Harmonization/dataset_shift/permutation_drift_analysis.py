"""
UPMC MAIN vs PILOT DATASET SHIFT
================================

Tier 1: Feature-specific permutation null
-----------------------------------------
For each feature:
    1. Compute observed drift:
       - Numeric     -> KS statistic
       - Categorical -> maximum absolute category-proportion difference

    2. Shuffle MAIN/PILOT cohort labels N_PERM times.

    3. Recompute drift for every permutation.

    4. Feature-specific threshold:
           null_95th = 95th percentile of permutation null

       Drift flag:
           observed_drift > null_95th

    This ALREADY yields a per-feature p-value (perm_p_value) and, after
    Benjamini-Hochberg correction, an FDR q-value (perm_FDR_q). These answer
    "is this specific feature's shift statistically significant" and are
    saved per-feature in the Before/After sheets -- no change needed there.

Tier 2: Standardized Mean Difference (SMD)
------------------------------------------
Numeric:
    SMD = (mean_pilot - mean_main) / pooled_sd

Categorical:
    Compute SMD separately for every category level.
    Report maximum absolute SMD.

Flag:
    |SMD| > 0.10

Missingness
-----------
Missingness is analyzed SEPARATELY:

    missing_diff =
        |missing_fraction_pilot - missing_fraction_main|

A permutation null is also created for missingness (same per-feature
p-value / FDR-q logic as Tier 1).

NEW: Aggregate BEFORE-vs-AFTER significance tests
--------------------------------------------------
The per-feature permutation tests above test "does THIS feature show
cohort shift." They do NOT test the paper's headline aggregate claims:

    "mean |SMD| decreased from X to Y after harmonization"
    "mean missingness difference decreased after harmonization"

Those are paired comparisons across the same shared features (each
feature has one BEFORE value and one AFTER value), so the correct test is
a Wilcoxon signed-rank test on the paired differences. This is added below,
for both SMD and missingness, immediately after the BEFORE/AFTER comparison
table is built.

Outputs
-------
1. Per-feature BEFORE results (with per-feature p-values / FDR q-values)
2. Per-feature AFTER results (with per-feature p-values / FDR q-values)
3. BEFORE-vs-AFTER comparison (per feature)
4. Overall summary, now including paired Wilcoxon p-values for the
   aggregate SMD and missingness reductions
5. Excel workbook ready for plots / paper, including a new
   "Overall_Significance" sheet

Python 3.6+
"""

from __future__ import print_function

from pathlib import Path
import argparse
from utils.data_io_utils import load_table, workbook_output, is_protected

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wilcoxon


# =============================================================================
# SETTINGS
# =============================================================================

SEED = 42
N_PERM = 1000

# For final paper, if runtime permits:
# N_PERM = 5000

SMD_THRESHOLD = 0.10

# Paths and feature manifest are supplied at runtime.
FEATURES = None
MISSING_TOKENS = set()

# =============================================================================
# NON-PREDICTOR VARIABLES
# =============================================================================

NON_FEATURE = [
    "StudyID",
    "VONDA_SASSIGNEDDEIDENTIFIEDNUMBER",
    "SequenceNumber",
    "FacilityID",
    "cohort",
    "event",
    "time_days",
]


# =============================================================================
# OPTIONAL MANUAL TYPE OVERRIDES
#
# VERY IMPORTANT:
# Some categorical registry variables may be stored as numbers.
# Put those variables here so they are NOT mistakenly treated as continuous.
# =============================================================================

FORCE_CATEGORICAL = {
    "BI_RADSScore",
    "Stage_grp",
    "T_grp",
    "N_grp",
    "M_grp",
}

FORCE_NUMERIC = {
    "AgeAtDiagnosis",
    "AgeAtMenopause",
    "Height_inches_",
    "Weight_lbs_",
    "Gravida",
    "Abortion",
    "Para",
    "SizeOfTumor",
    "RegionalNodesPositive",
    "RT_duration_days",
    "x1stCoursePhaseITotalDose",
    "x1stCoursePhaseIITotalDose",
    "x1stCourseRTRegDoseSumm_pre_2018_",
    "ER_gt",
    "PR_gt",
    "Ki67_gt",
    "ODX_score_gt",
}


# =============================================================================
# FEATURE TYPE
# =============================================================================

def determine_type(series, feature_name):
    """
    Determine whether a feature should be treated as numeric
    or categorical.

    Manual overrides take priority.
    """

    if feature_name in FORCE_CATEGORICAL:
        return "categorical"

    if feature_name in FORCE_NUMERIC:
        return "numeric"

    nonmissing = series.dropna()

    if len(nonmissing) == 0:
        return "categorical"

    # Try numeric conversion
    numeric_version = pd.to_numeric(
        nonmissing,
        errors="coerce"
    )

    conversion_rate = numeric_version.notna().mean()

    unique_count = nonmissing.nunique()

    # Mostly numeric + sufficiently many distinct values
    if conversion_rate >= 0.95 and unique_count > 10:
        return "numeric"

    return "categorical"


# =============================================================================
# NUMERIC DRIFT
# =============================================================================

def numeric_drift(values, pilot_mask):
    """
    KS statistic between PILOT and MAIN.

    Missing values are excluded because missingness
    is analyzed separately.
    """

    s = pd.to_numeric(
        pd.Series(values),
        errors="coerce"
    )

    valid = s.notna().values

    s = s[valid].reset_index(drop=True)

    labels = pilot_mask[valid]

    pilot_values = s[labels]
    main_values = s[~labels]

    if len(pilot_values) < 5 or len(main_values) < 5:
        return np.nan

    return float(
        ks_2samp(
            pilot_values,
            main_values
        ).statistic
    )


# =============================================================================
# CATEGORICAL DRIFT
# =============================================================================

def categorical_drift(values, pilot_mask):
    """
    Maximum absolute category-proportion difference.

    Example:
        Surgery category:
            Lumpectomy: 0.20 difference
            Mastectomy: 0.08
            No surgery: 0.04

        observed drift = 0.20
    """

    s = pd.Series(values)

    valid = s.notna().values

    s = (
        s[valid]
        .astype(str)
        .str.strip()
        .reset_index(drop=True)
    )

    labels = pilot_mask[valid]

    pilot_values = s[labels]
    main_values = s[~labels]

    if len(pilot_values) < 5 or len(main_values) < 5:
        return np.nan

    pilot_prop = (
        pilot_values
        .value_counts(normalize=True)
    )

    main_prop = (
        main_values
        .value_counts(normalize=True)
    )

    categories = (
        set(pilot_prop.index)
        | set(main_prop.index)
    )

    if len(categories) == 0:
        return np.nan

    differences = []

    for category in categories:

        p = pilot_prop.get(
            category,
            0.0
        )

        m = main_prop.get(
            category,
            0.0
        )

        differences.append(
            abs(p - m)
        )

    return float(max(differences))


# =============================================================================
# GENERAL DRIFT FUNCTION
# =============================================================================

def drift_metric(
    values,
    pilot_mask,
    feature_type
):

    if feature_type == "numeric":

        return numeric_drift(
            values,
            pilot_mask
        )

    return categorical_drift(
        values,
        pilot_mask
    )


# =============================================================================
# NUMERIC SMD
# =============================================================================

def numeric_smd(
    values,
    pilot_mask
):

    s = pd.to_numeric(
        pd.Series(values),
        errors="coerce"
    )

    valid = s.notna().values

    s = s[valid].reset_index(drop=True)

    labels = pilot_mask[valid]

    pilot_values = s[labels]
    main_values = s[~labels]

    if len(pilot_values) < 5 or len(main_values) < 5:
        return np.nan

    var_pilot = pilot_values.var(
        ddof=1
    )

    var_main = main_values.var(
        ddof=1
    )

    pooled_sd = np.sqrt(
        (
            var_pilot
            + var_main
        )
        / 2.0
    )

    if pooled_sd == 0 or np.isnan(pooled_sd):
        return 0.0

    value = (
        pilot_values.mean()
        - main_values.mean()
    ) / pooled_sd

    return abs(float(value))


# =============================================================================
# CATEGORICAL SMD
# =============================================================================

def categorical_smd(
    values,
    pilot_mask
):
    """
    Calculate an SMD for every category level.

    Example:
        Race:
            White -> SMD 0.12
            Black -> SMD 0.08
            Asian -> SMD 0.04

        Return:
            max SMD = 0.12
            level   = White
    """

    s = pd.Series(values)

    valid = s.notna().values

    s = (
        s[valid]
        .astype(str)
        .str.strip()
        .reset_index(drop=True)
    )

    labels = pilot_mask[valid]

    pilot_values = s[labels]
    main_values = s[~labels]

    if len(pilot_values) < 5 or len(main_values) < 5:
        return np.nan, None

    pilot_prop = (
        pilot_values
        .value_counts(normalize=True)
    )

    main_prop = (
        main_values
        .value_counts(normalize=True)
    )

    categories = (
        set(pilot_prop.index)
        | set(main_prop.index)
    )

    max_smd = np.nan
    max_level = None

    for category in categories:

        p = float(
            pilot_prop.get(
                category,
                0.0
            )
        )

        m = float(
            main_prop.get(
                category,
                0.0
            )
        )

        pooled = np.sqrt(
            (
                p * (1.0 - p)
                +
                m * (1.0 - m)
            )
            / 2.0
        )

        if pooled == 0:
            category_smd = 0.0
        else:
            category_smd = abs(
                (p - m)
                / pooled
            )

        if (
            np.isnan(max_smd)
            or category_smd > max_smd
        ):

            max_smd = category_smd
            max_level = category

    return float(max_smd), max_level


# =============================================================================
# GENERAL SMD
# =============================================================================

def calculate_smd(
    values,
    pilot_mask,
    feature_type
):

    if feature_type == "numeric":

        value = numeric_smd(
            values,
            pilot_mask
        )

        return value, None

    return categorical_smd(
        values,
        pilot_mask
    )


# =============================================================================
# DISTRIBUTION PERMUTATION NULL
# =============================================================================

def permutation_null(
    values,
    pilot_mask,
    feature_type,
    rng
):

    observed = drift_metric(
        values,
        pilot_mask,
        feature_type
    )

    if np.isnan(observed):
        return (
            np.nan,
            np.nan,
            np.nan,
            np.nan
        )

    # -----------------------------------------------------------------
    # Remove missing values FIRST.
    #
    # This makes distributional drift independent from missingness drift.
    # -----------------------------------------------------------------

    s = pd.Series(values)

    if feature_type == "numeric":

        converted = pd.to_numeric(
            s,
            errors="coerce"
        )

        valid = converted.notna().values

    else:

        valid = s.notna().values

    valid_values = np.asarray(values)[valid]

    valid_labels = pilot_mask[valid]

    if (
        valid_labels.sum() < 5
        or (~valid_labels).sum() < 5
    ):
        return (
            observed,
            np.nan,
            np.nan,
            np.nan
        )

    null_values = []

    for _ in range(N_PERM):

        shuffled_labels = rng.permutation(
            valid_labels
        )

        statistic = drift_metric(
            valid_values,
            shuffled_labels,
            feature_type
        )

        if not np.isnan(statistic):
            null_values.append(
                statistic
            )

    null_values = np.asarray(
        null_values,
        dtype=float
    )

    if len(null_values) == 0:

        return (
            observed,
            np.nan,
            np.nan,
            np.nan
        )

    null_mean = float(
        np.mean(null_values)
    )

    null_95 = float(
        np.percentile(
            null_values,
            95
        )
    )

    p_perm = float(
        (
            np.sum(
                null_values >= observed
            )
            + 1
        )
        /
        (
            len(null_values)
            + 1
        )
    )

    return (
        observed,
        null_mean,
        null_95,
        p_perm
    )


# =============================================================================
# MISSINGNESS SHIFT
# =============================================================================

def missingness_shift(
    values,
    pilot_mask,
    rng
):
    """
    Absolute difference in missing fractions:

        |missing_PILOT - missing_MAIN|

    Plus its own permutation null.
    """

    missing = (
        pd.Series(values)
        .isna()
        .astype(float)
        .values
    )

    pilot_missing = float(
        missing[pilot_mask].mean()
    )

    main_missing = float(
        missing[~pilot_mask].mean()
    )

    observed = abs(
        pilot_missing
        - main_missing
    )

    null_values = []

    for _ in range(N_PERM):

        shuffled = rng.permutation(
            pilot_mask
        )

        p = missing[
            shuffled
        ].mean()

        m = missing[
            ~shuffled
        ].mean()

        null_values.append(
            abs(p - m)
        )

    null_values = np.asarray(
        null_values,
        dtype=float
    )

    null_95 = float(
        np.percentile(
            null_values,
            95
        )
    )

    p_perm = float(
        (
            np.sum(
                null_values >= observed
            )
            + 1
        )
        /
        (
            N_PERM + 1
        )
    )

    return (
        pilot_missing,
        main_missing,
        observed,
        null_95,
        p_perm
    )


# =============================================================================
# BENJAMINI-HOCHBERG FDR
# =============================================================================

def bh_fdr(p_values):
    """
    Benjamini-Hochberg correction.

    No statsmodels dependency required.
    """

    p = np.asarray(
        p_values,
        dtype=float
    )

    q = np.full(
        len(p),
        np.nan
    )

    valid = ~np.isnan(p)

    pv = p[valid]

    if len(pv) == 0:
        return q

    order = np.argsort(pv)

    ranked = pv[order]

    n = len(ranked)

    adjusted = np.empty(
        n,
        dtype=float
    )

    previous = 1.0

    for i in range(
        n - 1,
        -1,
        -1
    ):

        rank = i + 1

        value = (
            ranked[i]
            * n
            / rank
        )

        previous = min(
            previous,
            value
        )

        adjusted[i] = previous

    adjusted = np.minimum(
        adjusted,
        1.0
    )

    inverse = np.empty_like(
        order
    )

    inverse[order] = np.arange(n)

    q[valid] = adjusted[
        inverse
    ]

    return q


# =============================================================================
# NEW: AGGREGATE PAIRED SIGNIFICANCE TEST (Wilcoxon signed-rank)
# =============================================================================

def paired_wilcoxon_test(before_values, after_values, label):
    """
    Tests the paper's headline aggregate claim -- e.g. "mean |SMD| decreased
    from X to Y after harmonization" or "mean missingness difference
    decreased after harmonization" -- using a Wilcoxon signed-rank test on
    the paired per-feature before/after values.

    This is DIFFERENT from the per-feature permutation p-values already
    computed above: those test "did THIS feature shift between cohorts,"
    this tests "did harmonization systematically change this metric across
    the shared feature set."

    Pairs where before == after exactly are dropped by scipy's wilcoxon
    (zero_method="wilcox", the default) -- this is standard practice and is
    noted in the returned dict as n_used vs n_total.
    """

    before_values = np.asarray(before_values, dtype=float)
    after_values = np.asarray(after_values, dtype=float)

    valid = (
        ~np.isnan(before_values)
        & ~np.isnan(after_values)
    )

    before_valid = before_values[valid]
    after_valid = after_values[valid]

    n_total = int(valid.sum())

    # scipy raises if all differences are zero, or if too few non-zero
    # pairs remain -- guard against both rather than letting the script crash.
    differences = after_valid - before_valid

    n_nonzero = int(np.sum(differences != 0))

    if n_total < 2 or n_nonzero == 0:
        return {
            "comparison": label,
            "n_total_pairs": n_total,
            "n_nonzero_pairs": n_nonzero,
            "mean_before": float(np.mean(before_valid)) if n_total else np.nan,
            "mean_after": float(np.mean(after_valid)) if n_total else np.nan,
            "mean_reduction": (
                float(np.mean(before_valid) - np.mean(after_valid))
                if n_total else np.nan
            ),
            "wilcoxon_statistic": np.nan,
            "wilcoxon_p_value": np.nan,
            "note": "Insufficient non-zero paired differences for Wilcoxon test.",
        }

    statistic, p_value = wilcoxon(
        before_valid,
        after_valid
    )

    return {
        "comparison": label,
        "n_total_pairs": n_total,
        "n_nonzero_pairs": n_nonzero,
        "mean_before": float(np.mean(before_valid)),
        "mean_after": float(np.mean(after_valid)),
        "mean_reduction": float(np.mean(before_valid) - np.mean(after_valid)),
        "wilcoxon_statistic": float(statistic),
        "wilcoxon_p_value": float(p_value),
        "note": "",
    }


# =============================================================================
# ANALYZE ONE DATASET
# =============================================================================

def analyze_dataset(
    file_path,
    condition
):

    print("\n")
    print("=" * 80)
    print(condition.upper())
    print("=" * 80)

    print("Loading:")
    print(file_path)

    df = load_table(file_path)

    if "cohort" not in df.columns and "source_file" in df.columns:
        df["cohort"] = df["source_file"]
    if "cohort" not in df.columns:
        raise ValueError(
            "Dataset must contain a 'cohort' column."
        )

    df["cohort"] = (
        df["cohort"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if set(df['cohort']) != {'pilot', 'main'}:
        raise ValueError('Input must contain exactly the two valid cohorts: pilot and main.')
    if 'source_file' in df and not df['source_file'].astype(str).str.strip().str.lower().eq(df['cohort']).all():
        raise ValueError('cohort and source_file labels disagree.')

    df = df.reset_index(
        drop=True
    )

    pilot_mask = (
        df["cohort"] == "pilot"
    ).values

    print(
        "Pilot:",
        int(pilot_mask.sum())
    )

    print(
        "Main :",
        int((~pilot_mask).sum())
    )

    features = [c for c in df.columns if c in FEATURES]
    missing_columns = set(FEATURES) - set(df.columns)
    if missing_columns:
        raise ValueError('Predictor manifest columns absent: ' + ', '.join(sorted(missing_columns)))
    for c in features:
        mask = df[c].map(lambda v: isinstance(v, str) and v.strip().casefold() in MISSING_TOKENS)
        if mask.any():
            df.loc[mask, c] = np.nan

    print(
        "Features:",
        len(features)
    )

    rng = np.random.RandomState(
        SEED
    )

    rows = []

    for i, col in enumerate(features):

        print(
            "[{}/{}] {}".format(
                i + 1,
                len(features),
                col
            )
        )

        values = df[col].values

        feature_type = determine_type(
            df[col],
            col
        )

        # ------------------------------------------------------------
        # TIER 1: DISTRIBUTION DRIFT + PERMUTATION NULL
        # ------------------------------------------------------------

        (
            observed,
            null_mean,
            null_95,
            p_perm
        ) = permutation_null(
            values,
            pilot_mask,
            feature_type,
            rng
        )

        # ------------------------------------------------------------
        # TIER 2: SMD
        # ------------------------------------------------------------

        smd_value, smd_level = (
            calculate_smd(
                values,
                pilot_mask,
                feature_type
            )
        )

        # ------------------------------------------------------------
        # MISSINGNESS
        # ------------------------------------------------------------

        (
            pilot_missing,
            main_missing,
            missing_diff,
            missing_null_95,
            missing_perm_p
        ) = missingness_shift(
            values,
            pilot_mask,
            rng
        )

        rows.append(
            {
                "condition":
                    condition,

                "feature":
                    col,

                "type":
                    feature_type,

                # Tier 1
                "observed_drift":
                    observed,

                "null_mean":
                    null_mean,

                "null_95th":
                    null_95,

                "exceeds_null_95":
                    (
                        bool(observed > null_95)
                        if not np.isnan(null_95)
                        else None
                    ),

                "perm_p_value":
                    p_perm,

                # Tier 2
                "SMD":
                    smd_value,

                "SMD_gt_0.10":
                    (
                        bool(
                            smd_value
                            > SMD_THRESHOLD
                        )
                        if not np.isnan(
                            smd_value
                        )
                        else None
                    ),

                "max_SMD_category":
                    smd_level,

                # Missingness
                "pilot_missing_fraction":
                    pilot_missing,

                "main_missing_fraction":
                    main_missing,

                "missing_diff":
                    missing_diff,

                "missing_null_95th":
                    missing_null_95,

                "missing_exceeds_null_95":
                    bool(
                        missing_diff
                        > missing_null_95
                    ),

                "missing_perm_p_value":
                    missing_perm_p,
            }
        )

    result = pd.DataFrame(
        rows
    )

    # -----------------------------------------------------------------
    # Multiple testing correction
    # -----------------------------------------------------------------

    result["perm_FDR_q"] = bh_fdr(
        result[
            "perm_p_value"
        ].values
    )

    result[
        "missing_FDR_q"
    ] = bh_fdr(
        result[
            "missing_perm_p_value"
        ].values
    )

    # Round display columns
    numeric_columns = [
        "observed_drift",
        "null_mean",
        "null_95th",
        "perm_p_value",
        "perm_FDR_q",
        "SMD",
        "pilot_missing_fraction",
        "main_missing_fraction",
        "missing_diff",
        "missing_null_95th",
        "missing_perm_p_value",
        "missing_FDR_q",
    ]

    for c in numeric_columns:

        result[c] = (
            pd.to_numeric(
                result[c],
                errors="coerce"
            )
            .round(4)
        )

    result = result.sort_values(
        "SMD",
        ascending=False
    ).reset_index(
        drop=True
    )

    print("\n")
    print("-" * 80)
    print("SUMMARY:", condition)
    print("-" * 80)

    print(
        "Distribution drift > own null 95th:",
        int(
            result[
                "exceeds_null_95"
            ]
            .fillna(False)
            .sum()
        ),
        "/",
        len(result)
    )

    print(
        "|SMD| > 0.10:",
        int(
            result[
                "SMD_gt_0.10"
            ]
            .fillna(False)
            .sum()
        ),
        "/",
        len(result)
    )

    print(
        "Missingness drift > own null 95th:",
        int(
            result[
                "missing_exceeds_null_95"
            ]
            .fillna(False)
            .sum()
        ),
        "/",
        len(result)
    )

    print(
        "Mean |SMD|:",
        round(
            result[
                "SMD"
            ].mean(),
            4
        )
    )

    print(
        "Median |SMD|:",
        round(
            result[
                "SMD"
            ].median(),
            4
        )
    )

    print(
        "Mean missingness difference:",
        round(
            result[
                "missing_diff"
            ].mean(),
            4
        )
    )

    return result


# =============================================================================
# RUN BEFORE / AFTER
# =============================================================================

def main():
    global FEATURES, MISSING_TOKENS, N_PERM, SEED
    p = argparse.ArgumentParser(description="Compare feature-level temporal shift before and after harmonization.")
    p.add_argument('--before', type=Path, required=True)
    p.add_argument('--after', type=Path, required=True)
    p.add_argument('--features', type=Path, required=True, help='One approved predictor column name per line; same list for both datasets.')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--permutations', type=int, default=N_PERM)
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--missing-token', action='append', default=[], help='Additional clinically approved missing token (case insensitive).')
    missing_mode = p.add_mutually_exclusive_group()
    missing_mode.add_argument('--legacy-null-only', action='store_true', help='Original null-only missingness (default).')
    missing_mode.add_argument('--count-unknown-as-missing', action='store_true', help='Alternative definition; may change manuscript results.')
    args = p.parse_args()
    N_PERM, SEED = args.permutations, args.seed
    if N_PERM < 1: p.error('Permutations must be positive.')
    if args.before.resolve() == args.after.resolve(): p.error('Before and after files must differ.')
    for f in (args.before, args.after, args.features):
        if not f.is_file(): p.error('Missing input: ' + str(f))
    FEATURES = [x.strip() for x in args.features.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    if not FEATURES or len(set(FEATURES)) != len(FEATURES): p.error('Feature list must be nonempty and unique.')
    if any(is_protected(c) for c in FEATURES): p.error('Feature manifest includes known non-predictors.')
    MISSING_TOKENS = {"", "unknown", "missing"} if args.count_unknown_as_missing else set()
    MISSING_TOKENS.update(x.strip().casefold() for x in args.missing_token)
    BEFORE_FILE, AFTER_FILE = args.before, args.after
    output_file = workbook_output(args.output, BEFORE_FILE, AFTER_FILE, args.features)
    results = {}


    if BEFORE_FILE.exists():

        results["Before"] = (
            analyze_dataset(
                BEFORE_FILE,
                "Before"
            )
        )

    else:

        print(
            "\nBEFORE file not found:",
            BEFORE_FILE
        )


    if AFTER_FILE.exists():

        results["After"] = (
            analyze_dataset(
                AFTER_FILE,
                "After"
            )
        )

    else:

        print(
            "\nAFTER file not found:",
            AFTER_FILE
        )


    # =============================================================================
    # BEFORE vs AFTER COMPARISON
    # =============================================================================

    comparison = None
    overall_tests = None


    if (
        "Before" in results
        and
        "After" in results
    ):

        before = (
            results["Before"]
            .set_index("feature")
        )

        after = (
            results["After"]
            .set_index("feature")
        )

        common_features = (
            before.index
            .intersection(
                after.index
            )
        )

        comparison = pd.DataFrame(
            index=common_features
        )

        comparison[
            "type"
        ] = before.loc[
            common_features,
            "type"
        ]

        # -----------------------------------------------------------------
        # Distribution drift
        # -----------------------------------------------------------------

        comparison[
            "drift_before"
        ] = before.loc[
            common_features,
            "observed_drift"
        ]

        comparison[
            "drift_after"
        ] = after.loc[
            common_features,
            "observed_drift"
        ]

        comparison[
            "drift_change"
        ] = (
            comparison[
                "drift_after"
            ]
            -
            comparison[
                "drift_before"
            ]
        )

        # -----------------------------------------------------------------
        # SMD
        # -----------------------------------------------------------------

        comparison[
            "SMD_before"
        ] = before.loc[
            common_features,
            "SMD"
        ]

        comparison[
            "SMD_after"
        ] = after.loc[
            common_features,
            "SMD"
        ]

        comparison[
            "SMD_change"
        ] = (
            comparison[
                "SMD_after"
            ]
            -
            comparison[
                "SMD_before"
            ]
        )

        comparison[
            "SMD_reduction"
        ] = (
            comparison[
                "SMD_before"
            ]
            -
            comparison[
                "SMD_after"
            ]
        )

        comparison[
            "SMD_reduction_percent"
        ] = np.where(
            comparison[
                "SMD_before"
            ] > 0,

            (
                comparison[
                    "SMD_before"
                ]
                -
                comparison[
                    "SMD_after"
                ]
            )
            /
            comparison[
                "SMD_before"
            ]
            * 100.0,

            np.nan
        )

        # -----------------------------------------------------------------
        # Missingness
        # -----------------------------------------------------------------

        comparison[
            "missing_diff_before"
        ] = before.loc[
            common_features,
            "missing_diff"
        ]

        comparison[
            "missing_diff_after"
        ] = after.loc[
            common_features,
            "missing_diff"
        ]

        comparison[
            "missing_reduction"
        ] = (
            comparison[
                "missing_diff_before"
            ]
            -
            comparison[
                "missing_diff_after"
            ]
        )

        comparison[
            "missing_reduction_percent"
        ] = np.where(
            comparison[
                "missing_diff_before"
            ] > 0,

            (
                comparison[
                    "missing_diff_before"
                ]
                -
                comparison[
                    "missing_diff_after"
                ]
            )
            /
            comparison[
                "missing_diff_before"
            ]
            * 100.0,

            np.nan
        )

        comparison = (
            comparison
            .reset_index()
            .rename(
                columns={
                    "index":
                        "feature"
                }
            )
        )

        comparison = comparison.sort_values(
            "SMD_before",
            ascending=False
        ).reset_index(
            drop=True
        )


        # =============================================================================
        # OVERALL BEFORE vs AFTER SUMMARY
        # =============================================================================

        mean_smd_before = (
            comparison[
                "SMD_before"
            ].mean()
        )

        mean_smd_after = (
            comparison[
                "SMD_after"
            ].mean()
        )

        if mean_smd_before > 0:

            smd_reduction_pct = (
                (
                    mean_smd_before
                    -
                    mean_smd_after
                )
                /
                mean_smd_before
                * 100.0
            )

        else:

            smd_reduction_pct = np.nan


        mean_missing_before = (
            comparison[
                "missing_diff_before"
            ].mean()
        )

        mean_missing_after = (
            comparison[
                "missing_diff_after"
            ].mean()
        )

        if mean_missing_before > 0:

            missing_reduction_pct = (
                (
                    mean_missing_before
                    -
                    mean_missing_after
                )
                /
                mean_missing_before
                * 100.0
            )

        else:

            missing_reduction_pct = np.nan


        print("\n")
        print("=" * 80)
        print("BEFORE vs AFTER HARMONIZATION")
        print("=" * 80)

        print(
            "Common features:",
            len(comparison)
        )

        print("\nSMD")

        print(
            "Mean |SMD| before:",
            round(
                mean_smd_before,
                4
            )
        )

        print(
            "Mean |SMD| after :",
            round(
                mean_smd_after,
                4
            )
        )

        print(
            "Mean SMD reduction:",
            "{:.2f}%".format(
                smd_reduction_pct
            )
        )


        print("\nMISSINGNESS")

        print(
            "Mean missing difference before:",
            round(
                mean_missing_before,
                4
            )
        )

        print(
            "Mean missing difference after :",
            round(
                mean_missing_after,
                4
            )
        )

        print(
            "Mean missingness reduction:",
            "{:.2f}%".format(
                missing_reduction_pct
            )
        )

        # =========================================================================
        # NEW: AGGREGATE PAIRED SIGNIFICANCE TESTS (Wilcoxon signed-rank)
        #
        # These test the headline claims themselves:
        #   - "mean |SMD| decreased from X to Y after harmonization"
        #   - "mean missingness difference decreased after harmonization"
        # using the 56 (or however many) shared features as paired observations.
        # =========================================================================

        smd_test = paired_wilcoxon_test(
            comparison["SMD_before"].values,
            comparison["SMD_after"].values,
            label="Mean |SMD| (Before vs After)"
        )

        missing_test = paired_wilcoxon_test(
            comparison["missing_diff_before"].values,
            comparison["missing_diff_after"].values,
            label="Mean missingness difference (Before vs After)"
        )

        overall_tests = pd.DataFrame(
            [smd_test, missing_test]
        )

        print("\n")
        print("=" * 80)
        print("AGGREGATE PAIRED SIGNIFICANCE TESTS (Wilcoxon signed-rank)")
        print("=" * 80)

        for row in overall_tests.to_dict("records"):

            print(
                "\n{}: n={} pairs ({} non-zero), mean before={:.4f}, "
                "mean after={:.4f}, mean reduction={:.4f}, "
                "Wilcoxon W={}, p={}".format(
                    row["comparison"],
                    row["n_total_pairs"],
                    row["n_nonzero_pairs"],
                    row["mean_before"],
                    row["mean_after"],
                    row["mean_reduction"],
                    (
                        "{:.3f}".format(row["wilcoxon_statistic"])
                        if not np.isnan(row["wilcoxon_statistic"])
                        else "NA"
                    ),
                    (
                        "{:.4g}".format(row["wilcoxon_p_value"])
                        if not np.isnan(row["wilcoxon_p_value"])
                        else "NA"
                    ),
                )
            )

            if row["note"]:
                print("  NOTE:", row["note"])


    # =============================================================================
    # SAVE EXCEL
    # =============================================================================

    with pd.ExcelWriter(
        str(output_file),
        engine="openpyxl"
    ) as writer:

        if "Before" in results:

            results[
                "Before"
            ].to_excel(
                writer,
                sheet_name="Before",
                index=False
            )

        if "After" in results:

            results[
                "After"
            ].to_excel(
                writer,
                sheet_name="After",
                index=False
            )

        if comparison is not None:

            comparison.to_excel(
                writer,
                sheet_name="Before_After_Comparison",
                index=False
            )

        if overall_tests is not None:

            overall_tests.to_excel(
                writer,
                sheet_name="Overall_Significance",
                index=False
            )


    print("\n")
    print("=" * 80)
    print("DONE")
    print("=" * 80)

    print(
        "Saved:",
        str(output_file)
    )

if __name__ == "__main__":
    main()
