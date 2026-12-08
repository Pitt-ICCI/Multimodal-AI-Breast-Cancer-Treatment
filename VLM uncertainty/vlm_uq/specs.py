"""Per-dataset settings used throughout the pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import pandas as pd

from .prompts import cem_user_text, ddsm_user_text


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    neg_label: str                 # answer word for label 0
    pos_label: str                 # answer word for label 1
    user_text: Callable[[pd.Series], str]
    workflow: str                  # "radiologist_first" or "vlm_first"
    risk: str                      # risk used to build the calibration RCC: "error" or "fnr"
    square_resize: Optional[int]   # resize to NxN before the LLaVA image processor (None = no resize)
    batch_size: int                # default training batch size
    required_columns: tuple


DATASETS = {
    # High-prevalence diagnostic setting -> radiologist-first workflow, error-rate RCC.
    "cbis_ddsm": DatasetSpec(
        name="cbis_ddsm",
        neg_label="benign",
        pos_label="malignant",
        user_text=ddsm_user_text,
        workflow="radiologist_first",
        risk="error",
        square_resize=336,
        batch_size=1,
        required_columns=(
            "image_view", "left_or_right_breast", "breast_density",
            "num_masses", "lesion_text", "subtlety",
        ),
    ),
    # Low-prevalence screening-like setting -> VLM-first workflow, FNR-based RCC.
    "cem": DatasetSpec(
        name="cem",
        neg_label="normal",
        pos_label="cancer",
        user_text=cem_user_text,
        workflow="vlm_first",
        risk="fnr",
        square_resize=None,
        batch_size=4,
        required_columns=("image_view", "left_or_right_breast"),
    ),
}

# Columns every metadata / split CSV must contain.
COMMON_COLUMNS = ("sample_id", "patient_id", "image_path", "label", "rad_positive")


def get_spec(name: str) -> DatasetSpec:
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {sorted(DATASETS)}.")
    return DATASETS[name]


def check_columns(df: pd.DataFrame, spec: DatasetSpec) -> None:
    missing = [c for c in (*COMMON_COLUMNS, *spec.required_columns) if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for dataset '{spec.name}': {missing}")
