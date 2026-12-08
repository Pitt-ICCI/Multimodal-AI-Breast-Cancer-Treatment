import argparse
import csv
import json
import math
from importlib.resources import files
from pathlib import Path
from statistics import mean, pstdev

import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .data import FOLDS, PairedImages, read_pairs, read_rows
from .model import VICAdaptor, vicfal_components


def train(args):
    source = read_pairs(args.source, labeled=True)
    target = read_pairs(args.target)
    check_domain_paths(source, target)
    fit(source, target, args.checkpoint, args)


def image_paths(pairs):
    return {path for pair in pairs for path in (pair.cc, pair.mlo)}


def check_domain_paths(source, target):
    if image_paths(source) & image_paths(target):
        raise ValueError("Source and target manifests reference at least one common image file.")


def oversampled_indices(source):
    indices = [[index for index, pair in enumerate(source) if pair.label == label] for label in (0, 1)]
    minority, majority = sorted(indices, key=len)
    if not minority:
        raise ValueError("The source training set must contain both classes.")
    draws = torch.randint(len(minority), (len(majority) - len(minority),)).tolist()
    return majority + minority + [minority[index] for index in draws]


def fit(source, target, checkpoint, args):
    if args.epochs < 1 or not 0 <= args.freeze_epochs <= args.epochs or args.batch_size < 2:
        raise ValueError("Use at least one epoch, a freeze length within the schedule, and a batch size of at least two.")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("The learning rate must be positive and finite.")
    weights = (args.alpha, args.beta, args.gamma, args.alignment_weight, args.weight_decay)
    if any(not math.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("Loss weights and weight decay must be finite and nonnegative.")
    if checkpoint.exists():
        raise FileExistsError(f"Checkpoint already exists: {checkpoint}")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    indices = oversampled_indices(source)
    if min(len(indices), len(target)) < args.batch_size:
        raise ValueError("Each domain must contain at least one full batch after source upsampling.")
    source = Subset(PairedImages(source, training=True), indices)
    target = PairedImages(target, training=True)
    source_loader = DataLoader(source, batch_size=args.batch_size, shuffle=True, drop_last=True)
    target_loader = DataLoader(target, batch_size=args.batch_size, shuffle=True, drop_last=True)

    model = VICAdaptor(pretrained=args.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    for epoch in range(args.epochs):
        frozen = epoch < args.freeze_epochs
        model.train()
        model.encoder.requires_grad_(not frozen)
        model.encoder.train(not frozen)
        target_batches = iter(target_loader)
        total_loss = 0.0
        for source_cc, source_mlo, labels in source_loader:
            target_batch = next(target_batches, None)
            if target_batch is None:
                target_batches = iter(target_loader)
                target_batch = next(target_batches)
            logits, source_projection, target_projection = model.adaptation_outputs(
                (source_cc.to(device), source_mlo.to(device)),
                tuple(view.to(device) for view in target_batch),
            )
            invariance, variance, covariance = vicfal_components(source_projection, target_projection)
            alignment = args.alpha * invariance + args.beta * variance + args.gamma * covariance
            loss = F.cross_entropy(logits, labels.to(device)) + args.alignment_weight * alignment
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch + 1}.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}/{args.epochs}  train_loss={total_loss / len(source_loader):.6f}", flush=True)
        schedule.step()

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint.open("xb") as stream:
        torch.save(model.state_dict(), stream)


@torch.inference_mode()
def predict_scores(pairs, checkpoint, batch_size, device):
    if batch_size < 1:
        raise ValueError("Prediction batch size must be positive.")
    loader = DataLoader(PairedImages(pairs), batch_size=batch_size)
    model = VICAdaptor(pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device).eval()

    scores = []
    for cc, mlo in loader:
        scores.extend(model(cc.to(device), mlo.to(device)).softmax(dim=1)[:, 1].cpu().tolist())
    return scores


def predict(args):
    if args.output.exists():
        raise FileExistsError(f"Prediction output already exists: {args.output}")
    scores = predict_scores(read_pairs(args.images), args.checkpoint, args.batch_size, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["manifest_row", "false_recall_score"])
        writer.writerows(enumerate(scores, start=1))


def check_folds(source, target):
    check_domain_paths(source, target)
    patient_folds = {}
    for group in (source, target):
        if {pair.fold for pair in group} != set(FOLDS):
            raise ValueError("Both cohort manifests must contain all five folds.")
        if len({pair.case_id for pair in group}) != len(group):
            raise ValueError("Case IDs must be unique within each cohort.")
        if len(image_paths(group)) != 2 * len(group):
            raise ValueError("Each image file must appear only once within a cohort manifest.")
        for pair in group:
            if patient_folds.setdefault(pair.patient_id, pair.fold) != pair.fold:
                raise ValueError("Each patient must belong to one fold across the two cohorts.")


def read_case_labels(manifest, target):
    labels = {}
    for line, row in read_rows(manifest, {"case_id", "label"}):
        if row["label"] not in {"0", "1"} or row["case_id"] in labels:
            raise ValueError(f"Expected a unique case ID and a binary label in {manifest.name} at line {line}.")
        labels[row["case_id"]] = int(row["label"])
    if labels.keys() != {pair.case_id for pair in target}:
        raise ValueError("The evaluation labels must cover exactly the target case IDs.")
    return labels


def cross_validate(args):
    source = read_pairs(args.source, labeled=True, grouped=True)
    target = read_pairs(args.target, grouped=True)
    check_folds(source, target)
    if not args.target_labels.is_file():
        raise FileNotFoundError("The target evaluation label file is missing.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    predictions = []
    for fold in FOLDS:
        print(f"Fold {fold}/{len(FOLDS)}", flush=True)
        source_train = [pair for pair in source if pair.fold != fold]
        target_adapt = [pair for pair in target if pair.fold != fold]
        target_test = [pair for pair in target if pair.fold == fold]
        checkpoint = args.output_dir / f"fold_{fold}.pt"
        fit(source_train, target_adapt, checkpoint, args)
        scores = predict_scores(target_test, checkpoint, args.batch_size, args.device)
        predictions.append((target_test, scores))

    labels = read_case_labels(args.target_labels, target)
    aucs = []
    for fold, (pairs, scores) in zip(FOLDS, predictions):
        truth = [labels[pair.case_id] for pair in pairs]
        if len(set(truth)) != 2:
            raise ValueError(f"Both classes are required for AUROC in target fold {fold}.")
        aucs.append(float(roc_auc_score(truth, scores)))
    with (args.output_dir / "fold_aucs.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["fold", "target_auroc"])
        writer.writerows(zip(FOLDS, aucs))
    print(f"Target AUROC over five folds: mean={mean(aucs):.6f}  population_sd={pstdev(aucs):.6f}")


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate VIC-Adaptor for paired CEM views.")
    commands = parser.add_subparsers(dest="command", required=True)
    settings = argparse.ArgumentParser(add_help=False)
    settings.add_argument("--source", type=Path, required=True)
    settings.add_argument("--target", type=Path, required=True)
    settings.add_argument("--batch-size", type=int)
    settings.add_argument("--epochs", type=int)
    settings.add_argument("--freeze-epochs", type=int)
    settings.add_argument("--lr", type=float)
    settings.add_argument("--weight-decay", type=float)
    settings.add_argument("--alignment-weight", type=float, help="Lambda in the training objective.")
    settings.add_argument("--alpha", type=float, help="Invariance weight.")
    settings.add_argument("--beta", type=float, help="Variance weight.")
    settings.add_argument("--gamma", type=float, help="Covariance weight.")
    settings.add_argument("--seed", type=int)
    settings.add_argument("--pretrained", action=argparse.BooleanOptionalAction)
    settings.set_defaults(**json.loads(files("vic_adaptor").joinpath("paper_config.json").read_text("utf-8")))

    training = commands.add_parser("train", parents=[settings], help="Fit on labeled source and unlabeled target pairs.")
    training.add_argument("--checkpoint", type=Path, required=True)
    training.set_defaults(run=train)

    cv = commands.add_parser("cross-validate", parents=[settings], help="Train and evaluate five patient-wise folds.")
    cv.add_argument("--target-labels", type=Path, required=True)
    cv.add_argument("--output-dir", type=Path, required=True)
    cv.set_defaults(run=cross_validate)

    inference = commands.add_parser("predict", help="Write scores for paired images in manifest order.")
    inference.add_argument("--images", type=Path, required=True)
    inference.add_argument("--checkpoint", type=Path, required=True)
    inference.add_argument("--output", type=Path, required=True)
    inference.add_argument("--batch-size", type=int, default=64)
    inference.set_defaults(run=predict)

    for command in (training, cv, inference):
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
