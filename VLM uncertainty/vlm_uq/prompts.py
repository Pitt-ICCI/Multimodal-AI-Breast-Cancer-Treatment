"""Prompt templates.

The wording below is the wording used for the experiments in the paper. It is kept
verbatim (including spacing) because the LoRA adapters are fine-tuned on these exact
prompts.
"""

from __future__ import annotations

import pandas as pd

# ---------------------------------------------------------------------------
# CBIS-DDSM: mammogram + radiologist descriptors (no BI-RADS category)
# ---------------------------------------------------------------------------
DDSM_TASK_RULES = (
    "You are a breast imaging assistant. "
    "You will receive a mammography image with corresponding radiology report. "
    "Use both the image and the report to assess the likelihood of malignancy. "
    "The textual descriptors follow the schema below: "
    "Breast density: [1, 2, 3, 4] (1 = almost entirely fatty, 4 = extremely dense). "
    "Left or right breast: 'left' or 'right'. "
    "Image view: 'CC' (craniocaudal) or 'MLO' (mediolateral oblique). "
    "Mass shape: descriptors such as 'irregular', 'oval', 'round', 'lobulated', "
    "'architectural_distortion', 'lymph_node', 'asymmetric_breast_tissue', or combinations "
    "like 'lobulated-irregular'. "
    "Mass margin: descriptors such as 'spiculated', 'ill_defined', 'circumscribed', 'obscured', "
    "'microlobulated', or combinations like 'obscured-spiculated'. "
    "Mass lesion subtlety: [1, 2, 3, 4, 5] (higher = more easily visible). "
    "BI-RADS assessment: [0, 1, 2, 3, 4, 5], where "
    "0 = incomplete, "
    "1 = negative, "
    "2 = benign, "
    "3 = probably benign, "
    "4 = suspicious of malignancy, "
    "5 = highly suggestive of malignancy. "
    "Answer with ONE WORD ONLY: benign or malignant. "
)


def ddsm_user_text(row: pd.Series) -> str:
    """Image + radiologist descriptors (lesion count, shape, margin, density, subtlety)."""
    n = int(row["num_masses"])
    return (
        f"{DDSM_TASK_RULES}\n\n"
        f"The following report describes a {row['image_view']}-view mammography of "
        f"{str(row['left_or_right_breast']).lower()} breast with:\n"
        f"breast density = {row['breast_density']}. "
        f"This mammography contains {n} mass lesion{'s' if n > 1 else ''}, "
        f"{row['lesion_text']}.\n"
        f"Mass subtlety = {row['subtlety']}. "
        f"No BI-RADS assessment.\n\n"
        f"Based on both the mammography image and the report, "
        f"is the mammography benign or malignant?\n"
        f"Answer with ONE WORD ONLY: benign or malignant."
    )


# ---------------------------------------------------------------------------
# CEM: image only
# ---------------------------------------------------------------------------
CEM_TASK_RULES = (
    "You are a breast imaging assistant."
    "Answer with ONE WORD ONLY: normal or cancer."
)


def cem_user_text(row: pd.Series) -> str:
    """Image only (view and laterality are given so the model knows what it is looking at)."""
    return (
        f"{CEM_TASK_RULES}\n\n"
        f"Based on the {row['image_view']}-view mammogram of "
        f"{str(row['left_or_right_breast']).lower()} breast, is it normal or cancer?\n"
        f"Answer with ONE WORD ONLY: normal or cancer."
    )


# ---------------------------------------------------------------------------
# Conversation wrapper
# ---------------------------------------------------------------------------
def build_llava_prompt(user_text: str, conv_mode: str, mm_use_im_start_end: bool) -> str:
    """Insert the image token and wrap the text in the LLaVA conversation template."""
    from llava.constants import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN
    from llava.conversation import conv_templates

    if mm_use_im_start_end:
        image_tokens = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
    else:
        image_tokens = DEFAULT_IMAGE_TOKEN
    qs = "Mammography:\n" + image_tokens + "\n" + user_text
    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()
