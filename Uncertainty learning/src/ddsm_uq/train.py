"""Training one cross-validation fold.

`fit_fold` only ever receives training and validation indices, so the test fold cannot influence
training, threshold updates or checkpoint selection.
"""
import copy
import random
import sys
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .data import make_loader
from .losses import LOSSES
from .models import build_model, split_output

SELECT_CHOICES = ("val_nll", "val_loss", "val_auc", "last")


@dataclass
class TrainConfig:
    loss: str = "sigmoid"         # bce | hetero | sigmoid | ratio
    sigmoid_k: float = 0.5        # sharpness of the sigmoid weight (sigmoid loss only)
    t_percentile: float = 25.0    # threshold = this percentile of last epoch's training variances
    epochs: int = 100
    lr: float = 1e-4
    weight_decay: float = 1e-5
    batch_size: int = 8
    dropout: float = 0.5
    pretrained: bool = True
    select: str = "val_nll"       # checkpoint selection on the VALIDATION set (or "last" epoch)
    min_epochs: int = 5           # never select a checkpoint from the first `min_epochs` epochs
    num_workers: int = 2
    seed: int = 0

    def to_dict(self):
        return asdict(self)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device):
    """Eval-mode forward pass -> dict of numpy arrays: mu (logit), log_var (or NaN), prob, label."""
    model.eval()
    mus, lvs, ys = [], [], []
    for x, y in loader:
        mu, lv = split_output(model(x.to(device)))
        mus.append(mu.float().cpu())
        lvs.append(lv.float().cpu() if lv is not None else torch.full_like(mu.cpu(), float("nan")))
        ys.append(y)
    mu = torch.cat(mus).numpy()
    return {"mu": mu, "log_var": torch.cat(lvs).numpy(), "prob": 1 / (1 + np.exp(-mu)),
            "label": torch.cat(ys).numpy().astype(int)}


def _criterion_on(pred, loss_fn, cfg, threshold):
    mu = torch.from_numpy(pred["mu"])
    lv = torch.from_numpy(pred["log_var"]) if not np.isnan(pred["log_var"]).all() else None
    y = torch.from_numpy(pred["label"]).float()
    return float(loss_fn(mu, lv, y, k=cfg.sigmoid_k, threshold=threshold))


def fit_fold(X, y, train_idx, val_idx, cfg: TrainConfig, device, log=print):
    """Train on train_idx, select the checkpoint on val_idx. Returns (best_model, history_df, info)."""
    if cfg.select not in SELECT_CHOICES:
        raise ValueError(f"select must be one of {SELECT_CHOICES}")
    set_seed(cfg.seed)
    train_loader = make_loader(X, y, train_idx, train=True, batch_size=cfg.batch_size,
                               num_workers=cfg.num_workers, seed=cfg.seed)
    val_loader = make_loader(X, y, val_idx, train=False, batch_size=64, num_workers=cfg.num_workers)

    model = build_model(cfg.loss, pretrained=cfg.pretrained, dropout_p=cfg.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = LOSSES[cfg.loss]

    threshold = 0.0
    best_score, best_state, best_epoch = None, None, None
    history = []
    for epoch in range(cfg.epochs):
        model.train()
        total, variances = 0.0, []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            mu, lv = split_output(model(xb))
            loss = loss_fn(mu, lv, yb, k=cfg.sigmoid_k, threshold=threshold)
            loss.backward()
            opt.step()
            total += loss.item()
            if lv is not None:
                variances.append(torch.exp(lv).detach().cpu())
        train_loss = total / len(train_loader)

        pv = predict(model, val_loader, device)
        val_nll = float(F.binary_cross_entropy_with_logits(torch.from_numpy(pv["mu"]),
                                                           torch.from_numpy(pv["label"]).float()))
        val_loss = _criterion_on(pv, loss_fn, cfg, threshold)
        val_auc = float(roc_auc_score(pv["label"], pv["prob"])) if len(set(pv["label"])) > 1 else float("nan")
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss,
                        "val_nll": val_nll, "val_auc": val_auc, "threshold": threshold})

        if cfg.select == "last":
            improved = epoch == cfg.epochs - 1
        else:
            score = -val_auc if cfg.select == "val_auc" else {"val_nll": val_nll, "val_loss": val_loss}.get(cfg.select)
            improved = epoch >= cfg.min_epochs and (best_score is None or score < best_score)
            if improved:
                best_score = score
        if improved:
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            best_epoch = epoch + 1

        # update the sigmoid-weight threshold from this epoch's training-set variances (as in the original)
        if variances:
            threshold = float(np.percentile(torch.cat(variances).numpy(), cfg.t_percentile))

        log(f"epoch {epoch + 1:3d}/{cfg.epochs}  train {train_loss:.4f}  val_loss {val_loss:.4f}  "
            f"val_nll {val_nll:.4f}  val_auc {val_auc:.4f}" + ("  *" if improved else ""))
        sys.stdout.flush()

    if best_state is None:  # min_epochs >= epochs: fall back to the last epoch
        best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        best_epoch = cfg.epochs
    model.load_state_dict(best_state)
    info = {"best_epoch": best_epoch, "final_threshold": threshold}
    return model, pd.DataFrame(history), info
