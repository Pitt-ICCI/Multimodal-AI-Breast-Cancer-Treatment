"""Five-fold stratified cross-validation of a fusion model; prints the validation AUC per fold.

Usage:
  python train.py --model concat --mri mri.npy --mammo mammo.npy --labels labels.npy

Models: concat, scalar, mlb, se, film, cross_attention, pid

Inputs are NumPy arrays with one row per patient, in the same patient order:
  --mri     (N, 8, 4096)  DCE-MRI embeddings: pre, post1, post2, post3, PE, TTP, WIS, WOS
  --mammo   (N, 4096)     mammography embedding (mean over views)
  --labels  (N,)          binary outcome (0/1)
"""
import argparse
import random

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from losses import FocalLoss, InfoNCE, disentanglement_loss
from models import FUSIONS, FusionModel, PIDFusionModel

# PID-inspired model: focal loss only for the first 30 epochs, then the contrastive and
# disentanglement weights increase linearly over 40 epochs to their final values.
PHASE1_EPOCHS, RAMP_EPOCHS = 30, 40
CONTRASTIVE_WEIGHT, DISENTANGLE_WEIGHT = 0.01, 0.3


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loaders(mri, mammo, y, train_idx, val_idx, batch_size):
    """Training batches are drawn with class-balanced sampling."""
    def subset(idx):
        return TensorDataset(torch.tensor(mri[idx]), torch.tensor(mammo[idx]), torch.tensor(y[idx]))

    y_train = y[train_idx]
    weights = np.where(y_train == 1, 1 / y_train.sum(), 1 / (len(y_train) - y_train.sum()))
    sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.float32), len(y_train))
    train = DataLoader(subset(train_idx), batch_size, sampler=sampler, num_workers=2, drop_last=True)
    val = DataLoader(subset(val_idx), batch_size, shuffle=False, num_workers=2)
    return train, val


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    probs, labels = [], []
    for mri, mammo, y in loader:
        out = model(mri.to(device), mammo.to(device))
        logits = out[0] if isinstance(out, tuple) else out
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.numpy())
    return roc_auc_score(np.concatenate(labels), np.concatenate(probs))


def train_fold(args, mri, mammo, y, train_idx, val_idx, seed, device):
    set_seed(seed)
    train_loader, val_loader = make_loaders(mri, mammo, y, train_idx, val_idx, args.batch_size)
    pid = args.model == "pid"
    model = (PIDFusionModel() if pid else FusionModel(args.model)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    focal = FocalLoss(alpha=0.75, gamma=2.0)
    contrastive = InfoNCE(bank_size=256, temperature=0.07)

    # Early stopping on validation AUC: patience 20 for the fusion baselines, and 30 for the
    # PID-inspired model, counted only after its first training phase.
    patience, patience_start = (30, PHASE1_EPOCHS) if pid else (20, 0)
    best_auc, wait = 0.0, 0

    for epoch in range(1, args.epochs + 1):
        ramp = min(1.0, max(0.0, (epoch - PHASE1_EPOCHS) / RAMP_EPOCHS))
        model.train()
        for xm, xg, yb in train_loader:
            xm, xg, yb = xm.to(device), xg.to(device), yb.to(device)
            optimizer.zero_grad()
            if pid:
                logits, parts = model(xm, xg)
                loss = (focal(logits, yb)
                        + ramp * CONTRASTIVE_WEIGHT * contrastive(parts[0], parts[1])
                        + ramp * DISENTANGLE_WEIGHT * disentanglement_loss(*parts))
            else:
                loss = focal(model(xm, xg), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        val_auc = evaluate(model, val_loader, device)
        scheduler.step()
        if val_auc > best_auc:
            best_auc, wait = val_auc, 0
        elif epoch > patience_start:
            wait += 1
        if wait >= patience:
            break
    return best_auc


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=list(FUSIONS) + ["pid"])
    parser.add_argument("--mri", required=True)
    parser.add_argument("--mammo", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    mri = np.load(args.mri).astype(np.float32)
    mammo = np.load(args.mammo).astype(np.float32)
    y = np.load(args.labels).astype(np.float32).ravel()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    folds = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed).split(mri, y)
    aucs = []
    for fold, (train_idx, val_idx) in enumerate(folds):
        aucs.append(train_fold(args, mri, mammo, y, train_idx, val_idx, args.seed + fold, device))
        print(f"Fold {fold + 1}: AUC = {aucs[-1]:.4f}")
    print(f"{args.model}: AUC = {np.mean(aucs):.3f} ± {np.std(aucs):.3f} (mean ± SD over folds)")


if __name__ == "__main__":
    main()
