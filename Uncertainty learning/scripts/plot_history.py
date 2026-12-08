"""Overfitting check from training curves (validation patients only, no test data).

    PYTHONPATH=src python scripts/plot_history.py experiments/runs/NAME [experiments/runs/NAME2 ...]

Per run and fold: epoch with the lowest val NLL / highest val AUC, and how much worse the last epoch is.
Writes history.png (train loss, val NLL, val AUC per fold, mean over folds in black) into each run dir.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--smooth", type=int, default=5, help="rolling window for the 'last' value (last N epochs mean)")
args = ap.parse_args()

for run in map(Path, args.runs):
    hists = {int(p.parent.name[4:]): pd.read_csv(p) for p in sorted(run.glob("fold*/history.csv"))}
    if not hists:
        print(f"{run.name}: no history yet")
        continue
    rows = []
    for k, h in sorted(hists.items()):
        tail = h.tail(args.smooth)
        i_nll, i_auc = h["val_nll"].idxmin(), h["val_auc"].idxmax()
        rows.append({"fold": k, "epochs": len(h),
                     "best_nll_ep": int(h.loc[i_nll, "epoch"]), "best_nll": h.loc[i_nll, "val_nll"],
                     "last_nll": h["val_nll"].iloc[-1], f"last{args.smooth}_nll": tail["val_nll"].mean(),
                     "best_auc_ep": int(h.loc[i_auc, "epoch"]), "best_auc": h.loc[i_auc, "val_auc"],
                     "last_auc": h["val_auc"].iloc[-1], f"last{args.smooth}_auc": tail["val_auc"].mean(),
                     "last_train_loss": h["train_loss"].iloc[-1]})
    t = pd.DataFrame(rows)
    print(f"\n{run.name}")
    print(t.round(4).to_string(index=False))
    print("mean:", t.drop(columns="fold").mean().round(4).to_dict())

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
    for col, ax in zip(("train_loss", "val_nll", "val_auc"), axs):
        for k, h in sorted(hists.items()):
            ax.plot(h["epoch"], h[col], alpha=0.45, label=f"fold {k}")
        mean = pd.concat([h.set_index("epoch")[col] for h in hists.values()], axis=1).mean(axis=1)
        ax.plot(mean.index, mean.values, color="black", lw=2, label="mean")
        ax.set(xlabel="epoch", title=col)
        ax.grid(True)
    axs[0].legend(fontsize=8)
    fig.suptitle(run.name)
    fig.tight_layout()
    fig.savefig(run / "history.png", dpi=120)
    plt.close(fig)
    print(f"-> {run / 'history.png'}")
