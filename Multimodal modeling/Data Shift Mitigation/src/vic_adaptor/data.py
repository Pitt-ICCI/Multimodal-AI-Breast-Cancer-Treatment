import csv
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


FOLDS = (1, 2, 3, 4, 5)


@dataclass(frozen=True)
class ImagePair:
    cc: Path
    mlo: Path
    label: int | None = None
    case_id: str | None = None
    patient_id: str | None = None
    fold: int | None = None


def read_rows(manifest, columns):
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(fields) != len(columns) or set(fields) != columns:
            raise ValueError(f"{manifest.name} must have columns {', '.join(sorted(columns))}.")
        for row in reader:
            line = reader.line_num
            if None in row or any(not value or not value.strip() for value in row.values()):
                raise ValueError(f"Incomplete or extra fields in {manifest.name} at line {line}.")
            yield line, {key: value.strip() for key, value in row.items()}


def read_pairs(manifest, *, labeled=False, grouped=False):
    columns = {"cc", "mlo"}
    if labeled:
        columns.add("label")
    if grouped:
        columns.update({"case_id", "patient_id", "fold"})
    pairs = []
    for line, row in read_rows(manifest, columns):
        cc, mlo = [
            (manifest.parent / Path(row[view]).expanduser()).resolve()
            for view in ("cc", "mlo")
        ]
        if cc == mlo or not (cc.is_file() and mlo.is_file()):
            raise ValueError(f"Expected two distinct image files in {manifest.name} at line {line}.")
        label = None
        if labeled:
            if row["label"] not in {"0", "1"}:
                raise ValueError(f"Expected a binary label in {manifest.name} at line {line}.")
            label = int(row["label"])
        fold = None
        if grouped:
            if row["fold"] not in {"1", "2", "3", "4", "5"}:
                raise ValueError(f"Expected a fold from 1 through 5 in {manifest.name} at line {line}.")
            fold = int(row["fold"])
        pairs.append(ImagePair(cc, mlo, label, row.get("case_id"), row.get("patient_id"), fold))
    if not pairs:
        raise ValueError(f"{manifest.name} has no examples.")
    return pairs


class PairedImages(Dataset):
    """Load paired views in manifest order."""

    def __init__(self, pairs, *, training=False):
        self.pairs = pairs
        operations = [transforms.Resize((224, 224))]
        if training:
            operations.extend([
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(30),
            ])
        operations.extend([
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.transform = transforms.Compose(operations)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        views = []
        pair = self.pairs[index]
        for path in (pair.cc, pair.mlo):
            with Image.open(path) as image:
                views.append(self.transform(image.convert("RGB")))
        if pair.label is None:
            return tuple(views)
        return *views, pair.label
