"""Train one (or every) cross-validation fold and save val/test predictions.

    PYTHONPATH=src python scripts/train_cv.py --name UWL_sigmoid_k0.5_t25 --loss sigmoid --k 0.5 --t 25 --fold 0

Writes experiments/runs/{name}/fold{k}/{model.pt, history.csv, predictions_val.csv, predictions_test.csv, info.json}.
The test fold is predicted exactly once, after checkpoint selection on the validation set.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from ddsm_uq import config
from ddsm_uq.data import load_dataframe, make_loader, to_tensors
from ddsm_uq.splits import fold_indices, load_splits, n_folds_of
from ddsm_uq.train import SELECT_CHOICES, TrainConfig, fit_fold, predict

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--fold", type=int, nargs="*", help="fold(s) to run; default all")
ap.add_argument("--data", nargs="+", default=[str(p) for p in config.DEFAULT_DATA])
ap.add_argument("--splits", default=str(config.DEFAULT_SPLITS))
ap.add_argument("--loss", choices=["bce", "hetero", "sigmoid", "ratio"], default="sigmoid")
ap.add_argument("--k", type=float, default=0.5, help="sigmoid sharpness")
ap.add_argument("--t", type=float, default=25.0, help="threshold percentile of training variances")
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--batch-size", type=int, default=8)
ap.add_argument("--select", choices=SELECT_CHOICES, default="val_nll")
ap.add_argument("--min-epochs", type=int, default=5)
ap.add_argument("--no-pretrained", action="store_true")
ap.add_argument("--num-workers", type=int, default=2)
ap.add_argument("--seed", type=int, default=2026, help="model seed; fold k uses seed + k")
ap.add_argument("--limit", type=int, help="debug: keep only the first N train/val/test images per fold")
ap.add_argument("--out-root", default=str(config.RUNS_DIR))
args = ap.parse_args()

df = load_dataframe(args.data)
splits = load_splits(args.splits, df)          # verifies row alignment with the data
X, y = to_tensors(df)
del df["processed_images"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
run_dir = Path(args.out_root) / args.name
run_dir.mkdir(parents=True, exist_ok=True)
print(f"device {device}; run dir {run_dir}")

for k in (args.fold if args.fold else range(n_folds_of(splits))):
    tr, va, te = fold_indices(splits, k)
    if args.limit:
        tr, va, te = tr[:args.limit], va[:args.limit], te[:args.limit]
    print(f"\n=== fold {k}: train {len(tr)}  val {len(va)}  test {len(te)} images")
    cfg = TrainConfig(loss=args.loss, sigmoid_k=args.k, t_percentile=args.t, epochs=args.epochs, lr=args.lr,
                      batch_size=args.batch_size, pretrained=not args.no_pretrained, select=args.select,
                      min_epochs=args.min_epochs, num_workers=args.num_workers, seed=args.seed + k)
    model, history, info = fit_fold(X, y, tr, va, cfg, device)

    fold_dir = run_dir / f"fold{k}"
    fold_dir.mkdir(exist_ok=True)
    torch.save(model.state_dict(), fold_dir / "model.pt")
    history.to_csv(fold_dir / "history.csv", index=False)
    for part, idx in (("val", va), ("test", te)):
        p = predict(model, make_loader(X, y, idx, train=False, batch_size=64), device)
        pd.DataFrame({"row": idx, "patient_id": splits["patient_id"].to_numpy()[idx], **p}).to_csv(
            fold_dir / f"predictions_{part}.csv", index=False)
    info.update(fold=k, n_train=len(tr), n_val=len(va), n_test=len(te), config=cfg.to_dict(),
                data=args.data, splits=args.splits)
    (fold_dir / "info.json").write_text(json.dumps(info, indent=2))
    print(f"fold {k}: best epoch {info['best_epoch']} ({cfg.select}) -> {fold_dir}")
