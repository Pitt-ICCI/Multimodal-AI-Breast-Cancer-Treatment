"""Image I/O shared by training and inference; no dataset or annotation lookups."""
from pathlib import Path
import numpy as np
import torch
from PIL import Image

def load_image(path: str | Path, size: int) -> torch.Tensor:
    path = Path(path)
    if path.suffix.lower() != ".png":
        raise ValueError("Input must be a standalone 8-bit grayscale PNG")
    with Image.open(path) as image:
        if image.mode != "L":
            raise ValueError(f"Expected 8-bit grayscale mode L; got {image.mode}. Convert images using a documented preprocessing pipeline.")
        if image.size != (size, size):
            raise ValueError(f"Expected {size} x {size} pixels; got {image.size}. Paired side-by-side images are not accepted.")
        array = np.array(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)

def save_prediction(prediction: torch.Tensor, path: str | Path) -> None:
    if prediction.ndim != 4 or prediction.shape[:2] != (1, 1):
        raise ValueError("Expected one grayscale prediction")
    if not torch.isfinite(prediction).all():
        raise ValueError("Prediction contains nonfinite values")
    # Fixed display mapping: never use ground truth or per-image histogram matching.
    pixels = prediction[0, 0].detach().cpu().clamp(0, 1).mul(255).round().to(torch.uint8).numpy()
    with Path(path).open("xb") as stream:
        Image.fromarray(pixels).save(stream, format="PNG")

def resolve_device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; use --device cpu")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS requested but unavailable; use --device cpu")
    return device
