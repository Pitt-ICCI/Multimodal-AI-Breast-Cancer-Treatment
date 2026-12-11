"""Strict checkpoint I/O. Never drop or fabricate a conditioning channel."""
from dataclasses import asdict
from pathlib import Path
from collections.abc import Mapping
import torch
from .config import ModelConfig
from .networks import Generator

def save_generator(model: Generator, path: Path, epoch: int) -> None:
    payload = {
        "format_version": 1,
        "model_config": asdict(model.opt),
        "generator": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "epoch": epoch,
        "preprocessing": "grayscale_png_uint8_div255",
    }
    with Path(path).open("xb") as stream:
        torch.save(payload, stream)

def load_generator(path: Path, device: torch.device) -> Generator:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Expected a generator checkpoint dictionary")
    weights = checkpoint.get("generator", checkpoint.get("G_state_dict", checkpoint))
    if isinstance(weights, Mapping):
        first = weights.get("model.1.weight", weights.get("module.model.1.weight"))
        if isinstance(first, torch.Tensor) and first.ndim == 4 and first.shape[1] != 1:
            raise ValueError("This checkpoint requires a mask/extra input channel. Train a one-channel precontrast-only model; two-channel checkpoints cannot be loaded unchanged.")
    if checkpoint.get("format_version") != 1 or "model_config" not in checkpoint:
        raise ValueError("Expected this release's version-1 checkpoint with model_config and generator weights; bare legacy checkpoints are not silently reinterpreted.")
    if checkpoint.get("preprocessing") != "grayscale_png_uint8_div255":
        raise ValueError("Unsupported checkpoint preprocessing")
    config = ModelConfig(**checkpoint["model_config"])
    model = Generator(config)
    model.load_state_dict(checkpoint["generator"], strict=True)
    return model.to(device).eval()
