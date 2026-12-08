"""Release-ready package for the proposed LTSA risk model."""

from .config import parse_args, resolve_master_port, resolve_world_size, set_seed
from .data import CancerDataset, build_default_transform, build_full_dataset
from .losses import (
    discrete_time_survival_loss,
    months_to_interval,
    side_asymmetric_loss,
)
from .metrics import compute_time_based_auc, compute_time_based_auprc
from .model import AdditiveHazardLayer, LTSA_Model, MultiViewEncoder
from .training import main

__all__ = [
    "AdditiveHazardLayer",
    "CancerDataset",
    "LTSA_Model",
    "MultiViewEncoder",
    "build_default_transform",
    "build_full_dataset",
    "compute_time_based_auc",
    "compute_time_based_auprc",
    "discrete_time_survival_loss",
    "main",
    "months_to_interval",
    "parse_args",
    "resolve_master_port",
    "resolve_world_size",
    "set_seed",
    "side_asymmetric_loss",
]
