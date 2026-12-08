#!/usr/bin/env python3
"""Learn conservative protocol templates from v4.2 high-confidence automatic exams."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from dce_curation.inventory.csv_utils import read_csv_preserve_ids

from dce_curation.stage1.temporal_common import (
    canonical_description_family, exam_key_from_meta, norm_text, protocol_key_from_row,
    protocol_key_text, series_uid_index, selected_primary_metadata, to_float,
)


def _mode(values: pd.Series) -> Any:
    x = values.dropna()
    if x.empty:
        return None
    m = x.astype(str).mode()
    return m.iloc[0] if not m.empty else None


def build(meta: pd.DataFrame, auto: pd.DataFrame, min_n: int = 5) -> pd.DataFrame:
    uid_idx = series_uid_index(meta)
    records: List[Dict[str, Any]] = []
    for _, p in auto.iterrows():
        r = selected_primary_metadata(p, uid_idx)
        if r is None:
            continue
        records.append({
            "exam_key": p.get("exam_key"),
            "protocol_key": protocol_key_text(protocol_key_from_row(r)),
            "manufacturer": r.get("manufacturer"),
            "manufacturer_model_name": r.get("manufacturer_model_name"),
            "magnetic_field_strength": r.get("magnetic_field_strength"),
            "protocol_name": r.get("protocol_name"),
            "target_family": canonical_description_family(r.get("series_description")),
            "target_description": r.get("series_description"),
            "mr_acquisition_type": r.get("mr_acquisition_type"),
            "rows": r.get("rows"), "columns": r.get("columns"),
            "repetition_time": r.get("repetition_time"), "echo_time": r.get("echo_time"),
            "flip_angle": r.get("flip_angle"), "slice_thickness": r.get("slice_thickness"),
        })
    ref = pd.DataFrame(records)
    rows: List[Dict[str, Any]] = []
    if ref.empty:
        return pd.DataFrame(columns=["protocol_key", "strong_template", "very_strong_template"])
    for key, g in ref.groupby("protocol_key", dropna=False):
        n = len(g)
        fam = g["target_family"].fillna("").astype(str)
        counts = fam.value_counts()
        top_family = counts.index[0] if len(counts) else ""
        top_n = int(counts.iloc[0]) if len(counts) else 0
        purity = top_n / n if n else 0.0
        topg = g.loc[fam.eq(top_family)]
        row: Dict[str, Any] = {
            "protocol_key": key,
            "manufacturer": _mode(g["manufacturer"]),
            "manufacturer_model_name": _mode(g["manufacturer_model_name"]),
            "magnetic_field_strength": _mode(g["magnetic_field_strength"]),
            "protocol_name": _mode(g["protocol_name"]),
            "n_reference_exams": n,
            "top_target_family": top_family,
            "top_target_count": top_n,
            "target_family_purity": purity,
            "strong_template": bool(n >= max(min_n, 5) and purity >= 0.95),
            "very_strong_template": bool(n >= 10 and purity >= 0.99),
            "example_target_descriptions": " | ".join(topg["target_description"].dropna().astype(str).value_counts().head(5).index),
            "mr_acquisition_type_mode": _mode(topg["mr_acquisition_type"]),
        }
        for f in ["rows", "columns", "repetition_time", "echo_time", "flip_angle", "slice_thickness"]:
            vals = pd.to_numeric(topg[f], errors="coerce").dropna()
            row[f"{f}_median"] = float(vals.median()) if not vals.empty else None
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["very_strong_template", "n_reference_exams"], ascending=[False, False])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata-csv", required=True)
    ap.add_argument("--automatic-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-n", type=int, default=5)
    args = ap.parse_args(argv)
    meta = read_csv_preserve_ids(args.metadata_csv, low_memory=False)
    auto = read_csv_preserve_ids(args.automatic_csv, low_memory=False)
    templates = build(meta, auto, min_n=args.min_n)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    path = out / "protocol_templates_v43.csv"
    templates.to_csv(path, index=False)
    summary = [
        "v4.3 protocol-template summary",
        f"Templates: {len(templates):,}",
        f"Strong (n>=5, purity>=0.95): {int(templates['strong_template'].sum()) if not templates.empty else 0:,}",
        f"Very strong (n>=10, purity>=0.99): {int(templates['very_strong_template'].sum()) if not templates.empty else 0:,}",
    ]
    (out / "protocol_template_summary_v43.txt").write_text("\n".join(summary)+"\n")
    print("\n".join(summary)); print(f"Output: {path}")

if __name__ == "__main__":
    main()
