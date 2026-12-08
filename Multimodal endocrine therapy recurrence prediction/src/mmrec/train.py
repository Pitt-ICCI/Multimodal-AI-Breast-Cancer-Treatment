"""Training of one cross-validation fold, prediction and fold summaries."""
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader

from .data import QuadViewDataset, make_transforms
from .losses import focal_loss
from .model import QuadView

# which inputs the model sees; the others are replaced by zeros
INPUTS = ("multimodal", "image", "clinical")


@dataclass
class TrainConfig:
    inputs: str = "multimodal"
    epochs: int = 10
    lr: float = 1e-5
    weight_decay: float = 1e-4
    batch_size: int = 2
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    backbone: str = "swin_large_patch4_window12_384"
    img_size: int = 384
    pretrained: bool = True
    num_workers: int = 4
    seed: int = 0

    def to_dict(self):
        return asdict(self)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _worker_init(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def mask_inputs(images, clinical, inputs):
    if inputs == "image":
        clinical = torch.zeros_like(clinical)
    elif inputs == "clinical":
        images = torch.zeros_like(images)
    elif inputs != "multimodal":
        raise ValueError(f"inputs must be one of {INPUTS}")
    return images, clinical


def make_loader(image_paths, clinical, labels, cfg, train):
    ds = QuadViewDataset(image_paths, clinical, labels, make_transforms(cfg.img_size, train=train))
    g = torch.Generator().manual_seed(cfg.seed)
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=train, num_workers=cfg.num_workers,
                      pin_memory=torch.cuda.is_available(), worker_init_fn=_worker_init, generator=g)


@torch.no_grad()
def predict(model, loader, inputs, device):
    """Positive-class probability for every patient of the loader, in order."""
    model.eval()
    probs = []
    for images, clinical, _ in loader:
        images, clinical = mask_inputs(images.to(device), clinical.to(device), inputs)
        probs.append(torch.softmax(model(images, clinical), dim=1)[:, 1].cpu())
    return torch.cat(probs).numpy()


def fit_fold(image_paths, clinical, labels, cfg, device, log=print):
    """Train on the given patients for cfg.epochs epochs; returns the final model and per-epoch history."""
    seed_everything(cfg.seed)
    model = QuadView(clinical.shape[1], backbone=cfg.backbone, img_size=cfg.img_size,
                     pretrained=cfg.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)   # stepped once per epoch
    loader = make_loader(image_paths, clinical, labels, cfg, train=True)
    history = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total, y_true, y_prob = 0.0, [], []
        for images, clin, y in loader:
            images, clin = mask_inputs(images.to(device, non_blocking=True), clin.to(device), cfg.inputs)
            y = y.to(device)
            logits = model(images, clin)
            loss = focal_loss(logits, y, alpha=cfg.focal_alpha, gamma=cfg.focal_gamma)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
            y_true.append(y.cpu())
            y_prob.append(torch.softmax(logits.detach(), dim=1)[:, 1].cpu())
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        y_true, y_prob = torch.cat(y_true).numpy(), torch.cat(y_prob).numpy()
        row = {"epoch": epoch, "lr": lr, "train_loss": total / len(y_true), "train_auc": _auc(y_true, y_prob)}
        history.append(row)
        log(f"  epoch {epoch}/{cfg.epochs}  loss {row['train_loss']:.5f}  train AUC {row['train_auc']:.4f}")
    return model, pd.DataFrame(history)


def _auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def summarize(run_dir):
    """Per-fold test AUC from fold*/predictions.csv -> results.csv; returns (table, mean, SD)."""
    run_dir = Path(run_dir)
    rows = []
    for f in sorted(run_dir.glob("fold*/predictions.csv")):
        p = pd.read_csv(f)
        rows.append({"fold": int(f.parent.name[4:]), "n": len(p), "n_pos": int(p.label.sum()),
                     "auc": _auc(p.label.to_numpy(), p.prob.to_numpy())})
    if not rows:
        return None, float("nan"), float("nan")
    t = pd.DataFrame(rows).sort_values("fold")
    mean, sd = float(t.auc.mean()), float(t.auc.std(ddof=1)) if len(t) > 1 else float("nan")
    t.to_csv(run_dir / "results.csv", index=False)
    return t, mean, sd
