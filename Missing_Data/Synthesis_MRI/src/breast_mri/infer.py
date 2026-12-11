"""Inference accepts precontrast PNGs only, independent of training data loaders."""
import argparse
from pathlib import Path
import torch
from .checkpoints import load_generator
from .images import load_image, save_prediction, resolve_device

def run(checkpoint: Path, input_path: Path, output_dir: Path, device: str = "auto") -> int:
    input_path, output_dir = Path(input_path).resolve(), Path(output_dir).resolve()
    if not input_path.exists():
        raise ValueError("Input does not exist")
    if input_path.is_dir():
        if output_dir == input_path or input_path in output_dir.parents:
            raise ValueError("Output directory must be outside the input directory")
        paths = sorted(p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    else:
        paths = [input_path]
    if not paths:
        raise ValueError("No PNG inputs found")
    outputs = [output_dir / (p.stem + "_synthetic.png") for p in paths]
    if len({str(p).casefold() for p in outputs}) != len(outputs):
        raise ValueError("Input names would create duplicate output names")
    if any(p.exists() or p in paths for p in outputs):
        raise ValueError("Output already exists or would overwrite input; choose a new output directory")
    model = load_generator(Path(checkpoint), resolve_device(device))
    device_obj = next(model.parameters()).device
    output_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for source, destination in zip(paths, outputs):
            precontrast = load_image(source, model.opt.image_size).unsqueeze(0).to(device_obj)
            prediction = model(precontrast)
            save_prediction(prediction, destination)
    return len(paths)

def main(argv=None):
    parser = argparse.ArgumentParser(description="Synthesize postcontrast PNGs from precontrast-only PNGs; no masks or targets.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path, help="One standalone precontrast PNG or a directory of precontrast PNGs")
    parser.add_argument("--output", required=True, type=Path, help="Separate directory for predictions")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, or mps")
    args = parser.parse_args(argv)
    try:
        count = run(args.checkpoint, args.input, args.output, args.device)
    except (ValueError, RuntimeError, OSError, TypeError, KeyError) as exc:
        parser.exit(2, f"Inference failed: {exc}\n")
    print(f"Wrote {count} prediction(s).")

if __name__ == "__main__":
    main()
