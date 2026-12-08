import argparse
import hashlib
import json
from importlib.resources import files
from pathlib import Path
from statistics import mean, pstdev

import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from .data import FOLDS, PairedImages, read_manifest
from .model import DualViewDeiT


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def training_settings(config, args):
    arm = config["experiments"][args.experiment]
    settings = {**config["training"], **config["profiles"][arm["profile"]]}
    for field in ("batch_size", "epochs", "pretrained"):
        override = getattr(args, field)
        if override is not None:
            settings[field] = override
    if min(settings["batch_size"], settings["epochs"]) < 1 or args.workers < 0:
        raise ValueError("Epochs and batch size must be positive, and workers must be nonnegative.")
    return settings, arm["columns"]


def train_fold(cases, columns, settings, args, fold_dir):
    torch.manual_seed(settings["model_seed"])
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    dataset = PairedImages(cases, columns, settings, training=True)
    sampler = None
    class_weights = None
    if settings["balanced"]:
        counts = [sum(case.label == label for case in cases) for label in (0, 1)]
        sampler = WeightedRandomSampler([1 / counts[case.label] for case in cases], len(cases))
        class_weights = torch.tensor([len(cases) / count for count in counts], device=device)
    loader = DataLoader(
        dataset, batch_size=settings["batch_size"], shuffle=sampler is None, sampler=sampler,
        num_workers=args.workers, pin_memory=device.type == "cuda",
    )
    model = DualViewDeiT(settings["backbone"], pretrained=settings["pretrained"]).to(device)
    optimizer_class = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[settings["optimizer"]]
    optimizer = optimizer_class(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"],
    )
    if settings["schedule"] == "step":
        schedule = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.2)
    else:
        schedule = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=settings["epochs"], eta_min=1e-6,
        )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    for epoch in range(settings["epochs"]):
        model.train()
        loss_sum = 0.0
        for cc, mlo, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(cc.to(device), mlo.to(device))
            loss = criterion(logits, labels.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        schedule.step()
        print(f"Epoch {epoch + 1}/{settings['epochs']}  train_loss={loss_sum / len(loader):.6f}", flush=True)
    with (fold_dir / "model.pt").open("xb") as stream:
        torch.save(model.state_dict(), stream)


@torch.inference_mode()
def evaluate_fold(cases, columns, settings, args, checkpoint):
    device = torch.device(args.device)
    model = DualViewDeiT(settings["backbone"], pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device).eval()
    loader = DataLoader(
        PairedImages(cases, columns, settings), batch_size=settings["batch_size"], num_workers=args.workers,
    )
    truth, scores = [], []
    for cc, mlo, labels in loader:
        truth.extend(labels.tolist())
        scores.extend(model(cc.to(device), mlo.to(device)).softmax(dim=1)[:, 1].cpu().tolist())
    return float(roc_auc_score(truth, scores))


def summarize(run_dir):
    records = [json.loads((run_dir / f"fold_{fold}" / "metrics.json").read_text()) for fold in FOLDS]
    for field in ("experiment", "manifest_sha256", "settings", "checkpoint_rule"):
        if any(record[field] != records[0][field] for record in records[1:]):
            raise ValueError(f"Fold results disagree on {field}.")
    if any(record["fold"] != fold for fold, record in zip(FOLDS, records)):
        raise ValueError("Fold result numbers do not match their directories.")
    aucs = [record["auroc"] for record in records]
    if any(not 0.0 <= auc <= 1.0 for auc in aucs):
        raise ValueError("Every fold must contain a finite AUROC in [0, 1].")
    summary = {
        "experiment": records[0]["experiment"],
        "manifest_sha256": records[0]["manifest_sha256"],
        "fold_aurocs": aucs,
        "mean_auroc": mean(aucs),
        "population_sd": pstdev(aucs),
    }
    print(json.dumps(summary, indent=2))


def cross_validate(args, config, cases):
    settings, columns = training_settings(config, args)
    fingerprint = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    run_dir = args.output_dir / args.experiment
    selected_folds = FOLDS if args.fold is None else (args.fold,)
    if any((run_dir / f"fold_{fold}").exists() for fold in selected_folds):
        raise FileExistsError("A requested fold directory already exists. Use a new output directory.")
    for fold in selected_folds:
        train = [case for case in cases if case.fold != fold]
        test = [case for case in cases if case.fold == fold]
        print(f"Fold {fold}  train={len(train)}  held_out={len(test)}", flush=True)
        fold_dir = run_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=False)
        train_fold(train, columns, settings, args, fold_dir)
        auc = evaluate_fold(test, columns, settings, args, fold_dir / "model.pt")
        write_json(fold_dir / "metrics.json", {
            "experiment": args.experiment,
            "fold": fold,
            "manifest_sha256": fingerprint,
            "settings": settings,
            "checkpoint_rule": "final_epoch",
            "train_count": len(train),
            "test_count": len(test),
            "auroc": auc,
        })
        print(f"Fold {fold}  AUROC={auc:.6f}", flush=True)
    if args.fold is None:
        summarize(run_dir)


def main():
    config = json.loads(files("spie_cem_roi").joinpath("paper_config.json").read_text("utf-8"))
    parser = argparse.ArgumentParser(description="Train and evaluate paired CC/MLO CEM models.")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Check the complete four-arm manifest and patient-wise folds.")
    validate.add_argument("--manifest", type=Path, required=True)
    summary = commands.add_parser("summarize", help="Summarize five completed fold evaluations.")
    summary.add_argument("--run-dir", type=Path, required=True)
    settings = argparse.ArgumentParser(add_help=False)
    settings.add_argument("--manifest", type=Path, required=True)
    settings.add_argument("--experiment", choices=config["experiments"], required=True)
    settings.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    settings.add_argument("--workers", type=int, default=0)
    settings.add_argument("--batch-size", type=int)
    training = commands.add_parser("cross-validate", parents=[settings], help="Train and evaluate one or all five folds.")
    training.add_argument("--fold", type=int, choices=FOLDS)
    training.add_argument("--output-dir", type=Path, required=True)
    training.add_argument("--epochs", type=int)
    training.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=None)
    evaluation = commands.add_parser("evaluate", parents=[settings], help="Score a saved model on a held-out fold.")
    evaluation.add_argument("--fold", type=int, choices=FOLDS, required=True)
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.set_defaults(epochs=None, pretrained=None)
    args = parser.parse_args()
    try:
        if args.command == "summarize":
            summarize(args.run_dir)
            return
        cases = read_manifest(args.manifest, config["experiments"])
        if args.command == "validate":
            print(json.dumps({"cases": len(cases), "patients": len({row.patient_id for row in cases}),
                              "malignant": sum(row.label for row in cases),
                              "fold_counts": {fold: sum(row.fold == fold for row in cases) for fold in FOLDS}}, indent=2))
        elif args.command == "cross-validate":
            cross_validate(args, config, cases)
        else:
            train_settings, columns = training_settings(config, args)
            test = [case for case in cases if case.fold == args.fold]
            auc = evaluate_fold(test, columns, train_settings, args, args.checkpoint)
            print(f"Fold {args.fold}  AUROC={auc:.6f}")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
