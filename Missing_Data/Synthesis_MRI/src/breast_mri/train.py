"""Train a one-channel generator; masks can weight losses but never enter it."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from .config import ModelConfig, TrainConfig
from .networks import Generator, Discriminator
from .images import resolve_device
from .training_data import TrainingDataset, check_disjoint
from .losses import discriminator_loss, generator_loss
from .checkpoints import save_generator

def initialize(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0.0, 0.02)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)

def train_step(generator, discriminator, sample, g_optimizer, d_optimizer, config):
    precontrast, target = sample["precontrast"], sample["postcontrast"]
    fake = generator(precontrast)  # Exactly one channel; no mask concatenation.
    d_optimizer.zero_grad(set_to_none=True)
    real = discriminator(torch.cat([precontrast, target], dim=1))
    generated = discriminator(torch.cat([precontrast, fake.detach()], dim=1))
    d_loss = discriminator_loss(real, generated)
    d_loss.backward()
    d_optimizer.step()
    d_optimizer.zero_grad(set_to_none=True)
    for parameter in discriminator.parameters():
        parameter.requires_grad_(False)
    try:
        g_optimizer.zero_grad(set_to_none=True)
        # Recompute after D's update; never backpropagate through a stale graph.
        generated = discriminator(torch.cat([precontrast, fake], dim=1))
        with torch.no_grad():
            real = discriminator(torch.cat([precontrast, target], dim=1))
        g_loss = generator_loss(generated, real, fake, target, sample, config)
        g_loss.backward()
        g_optimizer.step()
    finally:
        for parameter in discriminator.parameters():
            parameter.requires_grad_(True)
    return {"generator_loss": float(g_loss.detach()), "discriminator_loss": float(d_loss.detach())}

def run(config_path: Path, manifest: Path, output_dir: Path, device="auto", validation_manifest=None):
    raw = json.loads(Path(config_path).read_text())
    if set(raw) != {"model", "training"}:
        raise ValueError("Configuration must contain only model and training sections")
    model_config, config = ModelConfig(**raw["model"]), TrainConfig(**raw["training"])
    masks = [key for key, weight in (("tumor_mask", config.lambda_tumor),
             ("bpe_mask", config.lambda_bpe), ("breast_mask", config.lambda_breast)) if weight > 0]
    dataset = TrainingDataset(manifest, model_config.image_size, masks)
    validation = None
    if validation_manifest is not None:
        validation = TrainingDataset(validation_manifest, model_config.image_size)
        check_disjoint(dataset, validation)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ValueError("Training output directory already exists; choose a new run directory")
    random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
    device_obj = resolve_device(device)
    generator = Generator(model_config).apply(initialize).to(device_obj)
    discriminator = Discriminator(model_config).apply(initialize).to(device_obj)
    optim_args = dict(lr=config.learning_rate, betas=(config.beta1, config.beta2))
    g_optimizer = torch.optim.Adam(generator.parameters(), **optim_args)
    d_optimizer = torch.optim.Adam(discriminator.parameters(), **optim_args)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=config.workers,
                        generator=torch.Generator().manual_seed(config.seed))
    validation_loader = DataLoader(validation, batch_size=1, shuffle=False) if validation else None
    output_dir.mkdir(parents=True)
    # Save settings only; no patient IDs, filenames, manifests or images in checkpoints.
    (output_dir / "config.json").write_text(json.dumps({"model": asdict(model_config), "training": asdict(config)}, indent=2))
    with (output_dir / "metrics.jsonl").open("x") as log:
        for epoch in range(1, config.epochs + 1):
            generator.train(); discriminator.train()
            totals = {"generator_loss": 0.0, "discriminator_loss": 0.0}
            for sample in loader:
                sample = {k: v.to(device_obj) for k, v in sample.items()}
                metrics = train_step(generator, discriminator, sample, g_optimizer, d_optimizer, config)
                for key, value in metrics.items():
                    if not np.isfinite(value):
                        raise ValueError("Nonfinite training loss")
                    totals[key] += value
            metrics = {"epoch": epoch, **{k: v / len(loader) for k, v in totals.items()}}
            if validation_loader is not None:
                generator.eval()
                absolute_error = 0.0
                with torch.inference_mode():
                    for sample in validation_loader:
                        fake = generator(sample["precontrast"].to(device_obj))
                        absolute_error += float((fake - sample["postcontrast"].to(device_obj)).abs().mean())
                metrics["validation_l1"] = absolute_error / len(validation_loader)
            log.write(json.dumps(metrics) + "\n"); log.flush()
            print(json.dumps(metrics))
            save_generator(generator, output_dir / f"generator_epoch_{epoch:03d}.pt", epoch)
            if config.decay_start < config.epochs:
                factor = min(1.0, max(0.0, (config.epochs - epoch) / (config.epochs - config.decay_start)))
                for optimizer in (g_optimizer, d_optimizer):
                    for group in optimizer.param_groups:
                        group["lr"] = config.learning_rate * factor
    return output_dir / f"generator_epoch_{config.epochs:03d}.pt"

def main(argv=None):
    parser = argparse.ArgumentParser(description="Train with precontrast inputs, paired targets and optional training-only masks")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    try:
        run(args.config, args.manifest, args.output, args.device, args.validation_manifest)
    except (ValueError, RuntimeError, OSError, TypeError, KeyError) as exc:
        parser.exit(2, f"Training failed: {exc}\n")

if __name__ == "__main__":
    main()
