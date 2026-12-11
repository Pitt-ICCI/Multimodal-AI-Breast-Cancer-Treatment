"""Paired targets and optional region masks are read ONLY by training."""
import csv
from pathlib import Path
import torch
from torch.utils.data import Dataset
from .images import load_image

class TrainingDataset(Dataset):
    def __init__(self, manifest: Path, image_size: int, required_masks=()):
        manifest = Path(manifest).resolve()
        with manifest.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            required = {"patient_id", "precontrast", "postcontrast", *required_masks}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"Manifest requires columns: {', '.join(sorted(required))}")
            records = list(reader)
        if not records:
            raise ValueError("Empty training manifest")
        self.records, self.patient_ids = [], set()
        self.image_size = image_size
        self.required_masks = tuple(required_masks)
        seen_precontrast = set()
        for row in records:
            if any(not row.get(k, "").strip() for k in required):
                raise ValueError("Manifest has a missing required value")
            self.patient_ids.add(row["patient_id"].strip())
            paths = {key: (manifest.parent / row[key].strip()).resolve()
                     for key in ("precontrast", "postcontrast", *self.required_masks)}
            if any(not p.is_file() for p in paths.values()):
                raise ValueError("Manifest references a missing image")
            if paths["precontrast"] == paths["postcontrast"]:
                raise ValueError("Precontrast and postcontrast paths must differ")
            if paths["precontrast"] in seen_precontrast:
                raise ValueError("Duplicate precontrast slice in manifest")
            seen_precontrast.add(paths["precontrast"])
            self.records.append(paths)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        paths = self.records[index]
        sample = {"precontrast": load_image(paths["precontrast"], self.image_size),
                  "postcontrast": load_image(paths["postcontrast"], self.image_size)}
        for key in self.required_masks:
            sample[key] = (load_image(paths[key], self.image_size) > 0.5).float()
        return sample

def check_disjoint(train: TrainingDataset, validation: TrainingDataset):
    if train.patient_ids & validation.patient_ids:
        raise ValueError("Patient overlap between training and validation manifests")
    train_files = {v for row in train.records for k, v in row.items() if k in {"precontrast", "postcontrast"}}
    val_files = {v for row in validation.records for k, v in row.items() if k in {"precontrast", "postcontrast"}}
    if train_files & val_files:
        raise ValueError("Image overlap between training and validation manifests")
