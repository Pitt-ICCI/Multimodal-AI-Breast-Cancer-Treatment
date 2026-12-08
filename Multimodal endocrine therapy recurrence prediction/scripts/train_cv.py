"""5-fold patient-level cross-validation of the cross-attention model.

    PYTHONPATH=src python scripts/train_cv.py --name task1_multimodal --task 1 --inputs multimodal

Each fold trains on 4/5 of the patients for --epochs epochs and predicts the held-out 1/5 once, with the
final model. The clinical encoder is fit on each fold's training patients. Writes runs/<name>/:
config.json, cohort.csv (patients, labels, folds), fold<k>/{history.csv, predictions.csv, info.json[, model.pt]},
results.csv (test AUC per fold).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from mmrec import config as C
from mmrec.clinical import ClinicalEncoder, load_clinical
from mmrec.data import build_cohort
from mmrec.train import INPUTS, TrainConfig, fit_fold, make_loader, predict, summarize

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--name", required=True, help="run name (output folder under --out-root)")
ap.add_argument("--task", type=int, choices=sorted(C.TASKS), default=1,
                help="1: no recurrence vs new primary; 2: no recurrence vs any recurrence")
ap.add_argument("--inputs", choices=INPUTS, default="multimodal", help="inputs not used are set to zero")
ap.add_argument("--image-dir", default=str(C.IMAGE_DIR))
ap.add_argument("--clinical-xlsx", default=str(C.CLINICAL_XLSX))
ap.add_argument("--fold", type=int, nargs="*", help="fold(s) to run (0-4); default all")
ap.add_argument("--n-folds", type=int, default=5)
ap.add_argument("--split-seed", type=int, default=42)
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--weight-decay", type=float, default=1e-4)
ap.add_argument("--batch-size", type=int, default=2)
ap.add_argument("--focal-alpha", type=float, default=0.25)
ap.add_argument("--focal-gamma", type=float, default=2.0)
ap.add_argument("--backbone", default="swin_large_patch4_window12_384", help="timm model name")
ap.add_argument("--img-size", type=int, default=384)
ap.add_argument("--no-pretrained", action="store_true")
ap.add_argument("--num-workers", type=int, default=4)
ap.add_argument("--seed", type=int, default=0, help="model seed; fold k uses seed + k")
ap.add_argument("--save-model", action="store_true", help="save each fold's final weights (~0.8 GB each)")
ap.add_argument("--limit", type=int, help="debug: keep about N training and N test patients per fold")
ap.add_argument("--out-root", default=str(C.RUNS_DIR))
args = ap.parse_args()

run_dir = Path(args.out_root) / args.name
run_dir.mkdir(parents=True, exist_ok=True)
run_cfg = {k: v for k, v in vars(args).items() if k not in ("fold", "num_workers", "out_root")}
cfg_file = run_dir / "config.json"
if cfg_file.exists() and json.loads(cfg_file.read_text()) != run_cfg:
    raise SystemExit(f"{cfg_file} holds a different configuration; use another --name")
cfg_file.write_text(json.dumps(run_cfg, indent=2))

clinical = load_clinical(args.clinical_xlsx)
cohort = build_cohort(args.image_dir, clinical, args.task)
labels = cohort["label"].to_numpy()
skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.split_seed)
folds = list(skf.split(np.zeros(len(labels)), labels))
cohort["fold"] = -1
for k, (_, te) in enumerate(folds):
    cohort.iloc[te, cohort.columns.get_loc("fold")] = k
cohort[["group", "label", "fold"]].to_csv(run_dir / "cohort.csv")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device {device}; run dir {run_dir}")


def subsample(idx, n, seed):
    """debug only: about n patients, both classes kept"""
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.permutation(idx[labels[idx] == c])[:max(1, n // 2)] for c in (0, 1)]))


for k in (args.fold if args.fold else range(args.n_folds)):
    tr, te = folds[k]
    if args.limit:
        tr, te = subsample(tr, args.limit, k), subsample(te, args.limit, k + 100)
    cfg = TrainConfig(inputs=args.inputs, epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
                      batch_size=args.batch_size, focal_alpha=args.focal_alpha, focal_gamma=args.focal_gamma,
                      backbone=args.backbone, img_size=args.img_size, pretrained=not args.no_pretrained,
                      num_workers=args.num_workers, seed=args.seed + k)
    enc = ClinicalEncoder().fit(clinical.loc[cohort.index[tr]])
    x_clin = enc.transform(clinical.loc[cohort.index])
    paths = cohort[C.IMAGE_COLS].to_numpy()
    print(f"\n=== fold {k}: train {len(tr)} ({int(labels[tr].sum())} pos), test {len(te)} "
          f"({int(labels[te].sum())} pos); {enc.dim} clinical columns")

    model, history = fit_fold(paths[tr], x_clin[tr], labels[tr], cfg, device)
    prob = predict(model, make_loader(paths[te], x_clin[te], labels[te], cfg, train=False), cfg.inputs, device)

    fold_dir = run_dir / f"fold{k}"
    fold_dir.mkdir(exist_ok=True)
    history.to_csv(fold_dir / "history.csv", index=False)
    pred = cohort.iloc[te][["group", "label"]].assign(prob=prob)
    pred.to_csv(fold_dir / "predictions.csv")
    if args.save_model:
        torch.save(model.state_dict(), fold_dir / "model.pt")
    (fold_dir / "info.json").write_text(json.dumps(
        {"fold": k, "n_train": len(tr), "n_test": len(te), "config": cfg.to_dict(),
         "clinical_columns": enc.feature_names}, indent=2))
    del model
    torch.cuda.empty_cache()

table, mean, sd = summarize(run_dir)
if table is not None:
    print("\n" + table.to_string(index=False))
    print(f"test AUC over {len(table)} fold(s): {mean:.4f} (SD {sd:.4f})")
