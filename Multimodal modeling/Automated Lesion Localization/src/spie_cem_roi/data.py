import csv
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


FOLDS = (1, 2, 3, 4, 5)


@dataclass(frozen=True)
class Case:
    case_id: str
    patient_id: str
    fold: int
    label: int
    images: dict[str, Path]


def read_manifest(path, experiments):
    image_columns = {name for arm in experiments.values() for name in arm["columns"]}
    required_columns = image_columns | {"case_id", "patient_id", "fold", "label"}
    cases = []
    case_ids = set()
    patient_folds = {}
    image_roles = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if len(reader.fieldnames or []) != len(required_columns) or set(reader.fieldnames) != required_columns:
            raise ValueError("Manifest columns must match the classification schema in docs/data.md.")
        for row in reader:
            line = reader.line_num
            if None in row or any(not value or not value.strip() for value in row.values()):
                raise ValueError(f"Incomplete or extra manifest fields on line {line}.")
            row = {key: value.strip() for key, value in row.items()}
            case_id, patient_id = row["case_id"], row["patient_id"]
            if case_id in case_ids:
                raise ValueError(f"Duplicate case ID on manifest line {line}.")
            case_ids.add(case_id)
            if row["fold"] not in {str(fold) for fold in FOLDS} or row["label"] not in {"0", "1"}:
                raise ValueError(f"Expected a fold from 1 through 5 and a binary label on line {line}.")
            fold = int(row["fold"])
            if patient_folds.setdefault(patient_id, fold) != fold:
                raise ValueError(f"A patient appears in different folds on manifest line {line}.")
            images = {}
            for column in sorted(image_columns):
                image = (path.parent / Path(row[column]).expanduser()).resolve()
                if not image.is_file():
                    raise ValueError(f"Missing {column} image on manifest line {line}.")
                if image_roles.setdefault(image, (patient_id, column)) != (patient_id, column):
                    raise ValueError(f"An image is reused across patients or input columns on line {line}.")
                images[column] = image
            cases.append(Case(case_id, patient_id, fold, int(row["label"]), images))
    for fold in FOLDS:
        if {case.label for case in cases if case.fold == fold} != {0, 1}:
            raise ValueError(f"Fold {fold} must contain both classes to calculate AUROC.")
    return cases


class PairedImages(Dataset):
    def __init__(self, cases, columns, settings, *, training=False):
        self.cases = cases
        self.columns = columns
        size = settings["image_size"]
        operations = [transforms.Resize((size, size))]
        if training:
            operations.extend([
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(settings["rotation_degrees"]),
            ])
        operations.extend([
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.transform = transforms.Compose(operations)

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        case = self.cases[index]
        views = []
        for column in self.columns:
            with Image.open(case.images[column]) as image:
                views.append(self.transform(image.convert("RGB")))
        return views[0], views[1], case.label
