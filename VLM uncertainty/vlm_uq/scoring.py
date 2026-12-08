"""Closed-set label scoring and entropy-based uncertainty (paper Sec. 2.1)."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import torch

from .data import IGNORE_INDEX


@torch.inference_mode()
def label_scores(model, prompt_ids: torch.Tensor, image: torch.Tensor,
                 label_ids: Sequence[torch.Tensor]) -> list:
    """Score of each candidate answer given the image and prompt: the mean
    log-probability of its tokens (= minus the cross-entropy loss on the answer)."""
    device = next(model.parameters()).device
    dtype = model.get_model().get_vision_tower().dtype
    images = image.unsqueeze(0).to(device=device, dtype=dtype)
    scores = []
    for lab in label_ids:
        ids = torch.cat([prompt_ids, lab]).unsqueeze(0).to(device)
        labels = torch.full_like(ids, IGNORE_INDEX)
        labels[0, -lab.numel():] = lab.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            out = model(input_ids=ids, images=images, labels=labels)
        scores.append(-out.loss.item())
    return scores


def softmax_entropy(score_neg: float, score_pos: float) -> Tuple[float, float]:
    """Softmax over the two label scores -> (P(positive), binary entropy in nats)."""
    s = np.array([score_neg, score_pos], dtype=np.float64)
    p = np.exp(s - s.max())
    p /= p.sum()
    entropy = float(-(p * np.log(p + 1e-8)).sum())
    return float(p[1]), entropy
