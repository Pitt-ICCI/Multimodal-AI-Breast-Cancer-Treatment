#!/usr/bin/env python3
"""Apply the final deterministic source-selection guardrails after the initial Qwen cohort run.

This stage does not call the LLM again. It regenerates candidates with the final deterministic filters, applies DIXON/PRE+DYNAMIC grouping, remaps the existing Qwen selection by SeriesInstanceUID, and re-applies the final safety review.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
from dce_curation.inventory.csv_utils import read_csv_preserve_ids

from dce_curation.stage1 import guardrails as sel


POSTPROCESS_VERSION = "deterministic_v42_dixon_vendor_guardrails"


def _exam_key(row: pd.Series) -> str:
    explicit = row.get("exam_key")
    if pd.notna(explicit) and str(explicit).strip():
        return str(explicit)
    study = row.get("study_instance_uid")
    if pd.notna(study) and str(study).strip():
        return "%s|%s" % (row.get("session", ""), study)
    return str(row.get("session", ""))


def _split_semicolon(value: Any) -> List[str]:
    if value is None:
        return []
    try:
        if pd.isna(value):
            return []
    except Exception:
        pass
    return [x for x in str(value).split(";") if x]


def _uid_to_candidate(lookup: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for cid, local in lookup.items():
        uid = str(local.get("series_instance_uid", "") or "")
        if uid and uid != "nan":
            out[uid] = cid
        for dup in local.get("duplicate_equivalents", []) or []:
            duid = str(dup.get("series_instance_uid", "") or "")
            if duid and duid != "nan":
                out[duid] = cid
    return out


def _default_heuristic() -> Dict[str, Any]:
    return {
        "primary_candidate_id": "NONE",
        "selected_candidate_ids": [],
        "target_type": "no_target_found",
        "confidence": "low",
        "manual_review": True,
        "alternative_candidate_ids": [],
        "rationale": "No eligible candidates after deterministic hard filters.",
        "heuristic_ranking": [],
    }


def _serialize_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["selected_candidate_ids", "alternative_candidate_ids", "review_reasons"]:
        if col in out.columns:
            out[col] = out[col].apply(
                lambda x: ";".join(str(v) for v in x) if isinstance(x, list) else ("" if x is None else x)
            )
    for col in [
        "alternative_series_local", "selected_duplicate_equivalents", "duplicate_collapses",
        "hard_excluded_candidates", "canonical_pre_dynamic_group", "canonical_dce_group",
        "llm_selected_before_group_rule",
    ]:
        if col in out.columns:
            out[col] = out[col].apply(
                lambda x: json.dumps(x, ensure_ascii=False) if isinstance(x, (list, dict)) else ("" if x is None else x)
            )
    return out


def postprocess(metadata_csv: Path, predictions_csv: Path, out_dir: Path) -> pd.DataFrame:
    meta = read_csv_preserve_ids(metadata_csv, low_memory=False)
    old = read_csv_preserve_ids(predictions_csv, low_memory=False)
    if "exam_key" not in old.columns:
        raise ValueError("Predictions CSV must contain exam_key")

    meta["_exam_key_v42"] = meta.apply(_exam_key, axis=1)
    old_by_key = {str(r["exam_key"]): r for _, r in old.iterrows()}

    rows: List[Dict[str, Any]] = []
    precheck_path = out_dir / "candidate_precheck_audit_v42.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    if precheck_path.exists():
        precheck_path.unlink()

    for key, group in meta.groupby("_exam_key_v42", sort=False):
        old_row = old_by_key.get(str(key))
        if old_row is None:
            raise ValueError(f"No v4.1 prediction found for exam {key}")

        candidates, lookup, precheck = sel.make_exam_candidates(group)
        heuristic = sel.heuristic_selection(candidates) if candidates else _default_heuristic()
        uid_map = _uid_to_candidate(lookup)
        deterministic = sel.find_deterministic_dce_group(candidates)
        # The generic local-DICOM adapters can expose a base + Ph1..PhN source layout
        # that was not part of the validated MDACC rule set. Enable this additional
        # conservative grouping rule only for those adapters, preserving MDACC behavior.
        source_layouts = set(group.get("source_layout", pd.Series(dtype="string")).dropna().astype(str))
        if deterministic is None and "duke" in source_layouts:
            deterministic = sel.find_duke_pre_ordinal_pass_group(candidates)
            if deterministic is not None:
                heuristic = dict(deterministic)
                heuristic["heuristic_ranking"] = []
        if deterministic is None and source_layouts.intersection({"duke", "upmc_recursive"}):
            deterministic = sel.find_canonical_phase_split_group(candidates)
            if deterministic is not None:
                heuristic = dict(deterministic)
                heuristic["heuristic_ranking"] = []

        prior_selected_uids = _split_semicolon(old_row.get("selected_series_instance_uids"))
        prior_primary_uid = str(old_row.get("primary_series_instance_uid", "") or "")
        if prior_primary_uid == "nan":
            prior_primary_uid = ""

        extra_review: List[str] = []
        if deterministic is not None:
            selection = dict(deterministic)
            selection["llm_selected_before_group_rule"] = _split_semicolon(old_row.get("selected_candidate_ids"))
            selection["llm_primary_before_group_rule"] = old_row.get("primary_candidate_id", "NONE")
            selection = sel.apply_safety_review(selection, candidates, heuristic)
        else:
            mapped: List[str] = []
            removed_uids: List[str] = []
            for uid in prior_selected_uids:
                cid = uid_map.get(uid)
                if cid is None:
                    removed_uids.append(uid)
                elif cid not in mapped:
                    mapped.append(cid)

            primary_cid = uid_map.get(prior_primary_uid, "NONE") if prior_primary_uid else "NONE"
            if primary_cid == "NONE" and mapped:
                primary_cid = mapped[0]

            # If v4.2 newly excludes subtraction/other invalid members from an old group,
            # preserve any surviving source candidates for human inspection rather than
            # pretending there is no information at all.
            if removed_uids:
                extra_review.append("PREVIOUS_SELECTION_CONTAINED_NEWLY_EXCLUDED_SERIES")

            if mapped:
                selection = {
                    "selected_candidate_ids": mapped,
                    "primary_candidate_id": primary_cid,
                    "target_type": "series_group" if len(mapped) > 1 else "single_series",
                    "confidence": str(old_row.get("confidence", "low")),
                    "manual_review": bool(old_row.get("manual_review", True)),
                    "alternative_candidate_ids": [],
                    "rationale": str(old_row.get("rationale", "")),
                    "deterministic_group_rule": "",
                    "group_override_applied": False,
                }
            else:
                selection = {
                    "selected_candidate_ids": [],
                    "primary_candidate_id": "NONE",
                    "target_type": "no_target_found",
                    "confidence": "low",
                    "manual_review": True,
                    "alternative_candidate_ids": [],
                    "rationale": (
                        "The prior v4.1 selection is not eligible after v4.2 hard filters; "
                        "manual review is required."
                    ),
                    "deterministic_group_rule": "",
                    "group_override_applied": False,
                }
            selection = sel.apply_safety_review(selection, candidates, heuristic)
            if extra_review:
                reasons = list(selection.get("review_reasons", [])) + extra_review
                selection["review_reasons"] = list(dict.fromkeys(reasons))
                selection["manual_review"] = True
                if selection.get("confidence") == "high":
                    selection["confidence"] = "medium"

        result: Dict[str, Any] = {
            "exam_key": str(key),
            "session": str(group.iloc[0].get("session", "")),
            "study_instance_uid_local": group.iloc[0].get("study_instance_uid"),
            "num_candidates": len(candidates),
            "num_available_mr_series": precheck.get("num_available_mr_series"),
            "num_hard_excluded": precheck.get("num_hard_excluded"),
            "provider": old_row.get("provider", "local"),
            "model_path": old_row.get("model_path"),
            # Preserve what the LLM actually saw. v4.2 below is deterministic post-processing.
            "prompt_version": old_row.get("prompt_version"),
            "postprocess_version": POSTPROCESS_VERSION,
        }
        result.update(selection)
        result.update(sel._map_selection(selection, lookup))

        # Generic-layout safety: an automatic *single-series* external-dataset
        # selection needs temporal support.  Qwen may correctly recognize a DCE-like
        # description such as "ax dynamic", but that text alone does not prove the
        # selected series contains the complete multiphase acquisition.  When the
        # representative metadata do not already prove multiple temporal positions,
        # send the case to the header-only temporal profiler (v4.3) instead of
        # auto-accepting it.  Deterministic multi-series groups are unaffected.
        if source_layouts.intersection({"duke", "upmc_recursive", "generic"}):
            desc = str(result.get("primary_series_description", "") or "")
            vendor_only = bool(__import__("re").search(r"(?i)\b(?:vibrant|vibe|thrive|twist)\b", desc))
            explicit_dynamic = bool(__import__("re").search(r"(?i)\b(?:dynamic|dyn|dce|mp|mph|multiphase)\b", desc))
            if (
                str(result.get("target_type", "")) == "single_series"
                and not bool(result.get("manual_review", True))
            ):
                puid = str(result.get("primary_series_instance_uid", "") or "")
                pm = group.loc[group["series_instance_uid"].astype("string").eq(puid)]
                metadata_multiphase = False
                if not pm.empty:
                    mr = pm.iloc[0]
                    ntp = pd.to_numeric(pd.Series([mr.get("number_of_temporal_positions")]), errors="coerce").iloc[0]
                    n = pd.to_numeric(pd.Series([mr.get("num_dicom_effective", mr.get("num_dicom_actual"))]), errors="coerce").iloc[0]
                    iia = pd.to_numeric(pd.Series([mr.get("images_in_acquisition")]), errors="coerce").iloc[0]
                    if pd.notna(ntp) and float(ntp) >= 2:
                        metadata_multiphase = True
                    elif pd.notna(n) and pd.notna(iia) and float(iia) >= 16 and float(n) / float(iia) >= 1.75:
                        metadata_multiphase = True

                needs_temporal_confirmation = (vendor_only and not explicit_dynamic) or (not metadata_multiphase)
                if needs_temporal_confirmation:
                    result["manual_review"] = True
                    if str(result.get("confidence", "")).lower() == "high":
                        result["confidence"] = "medium"
                    reasons = _split_semicolon(result.get("review_reasons"))
                    if vendor_only and not explicit_dynamic:
                        reasons.append("VENDOR_SEQUENCE_ONLY_REQUIRES_TEMPORAL_CONFIRMATION")
                    reasons.append("GENERIC_SINGLE_SERIES_REQUIRES_TEMPORAL_CONFIRMATION")
                    result["review_reasons"] = list(dict.fromkeys(reasons))
                    result["rationale"] = (
                        str(result.get("rationale", "") or "")
                        + " External-dataset single-series selection requires temporal-header confirmation of a complete multiphase acquisition."
                    ).strip()

        result["duplicate_collapses"] = precheck.get("duplicate_collapses", [])
        result["hard_excluded_candidates"] = precheck.get("excluded_candidates", [])
        result["canonical_pre_dynamic_group"] = precheck.get("canonical_pre_dynamic_group")
        result["canonical_dce_group"] = precheck.get("canonical_dce_group")
        result["raw_model_output"] = old_row.get("raw_model_output", "")
        result["v41_selected_series_instance_uids"] = old_row.get("selected_series_instance_uids")
        result["v41_selected_series_descriptions"] = old_row.get("selected_series_descriptions")
        result["v41_confidence"] = old_row.get("confidence")
        result["v41_manual_review"] = old_row.get("manual_review")
        rows.append(result)

        with precheck_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"exam_key": str(key), "session": result["session"], **precheck}, ensure_ascii=False) + "\n")

    final = pd.DataFrame(rows)
    if len(final) != len(old):
        raise RuntimeError(f"Row count changed: v4.1={len(old)}, v4.2={len(final)}")
    if final["exam_key"].nunique() != len(final):
        raise RuntimeError("v4.2 output has duplicate exam_key rows")

    # Build change table before CSV serialization.
    change_mask = (
        final["selected_series_instance_uids"].fillna("").astype(str)
        != final["v41_selected_series_instance_uids"].fillna("").astype(str)
    ) | (
        final["confidence"].fillna("").astype(str) != final["v41_confidence"].fillna("").astype(str)
    ) | (
        final["manual_review"].fillna(True).astype(bool) != final["v41_manual_review"].fillna(True).astype(bool)
    )
    changes = final.loc[change_mask].copy()

    final_csv = _serialize_for_csv(final)
    changes_csv = _serialize_for_csv(changes)
    final_csv.to_csv(out_dir / "dce_predictions_local_v42.csv", index=False)
    final_csv.loc[~final["manual_review"].fillna(True).to_numpy()].to_csv(
        out_dir / "automatic_selection_cases_v42.csv", index=False
    )
    final_csv.loc[final["manual_review"].fillna(True).to_numpy()].to_csv(
        out_dir / "manual_review_cases_v42.csv", index=False
    )
    changes_csv.to_csv(out_dir / "v42_changes_from_v41.csv", index=False)

    summary_lines = [
        "v4.2 deterministic post-processing summary",
        f"Exams: {len(final):,}",
        f"Automatic: {(~final['manual_review'].fillna(True)).sum():,}",
        f"Manual review: {final['manual_review'].fillna(True).sum():,}",
        f"Changed from v4.1: {len(changes):,}",
        "",
        "Confidence:",
        final["confidence"].value_counts(dropna=False).to_string(),
        "",
        "Target type:",
        final["target_type"].value_counts(dropna=False).to_string(),
        "",
        "Deterministic group rules:",
        final["deterministic_group_rule"].fillna("").replace("", "NONE").value_counts().to_string(),
    ]
    (out_dir / "v42_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("\n".join(summary_lines))
    print(f"\nMain: {out_dir / 'dce_predictions_local_v42.csv'}")
    print(f"Changes: {out_dir / 'v42_changes_from_v41.csv'}")
    return final


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata-csv", required=True)
    ap.add_argument("--predictions-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    postprocess(Path(args.metadata_csv), Path(args.predictions_csv), Path(args.out_dir))


if __name__ == "__main__":
    main()
