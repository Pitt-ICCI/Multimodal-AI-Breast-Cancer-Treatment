"""Cohort assembly (image folders + clinical rows, matched by Study ID), dataset and transforms."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from . import config as C


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def find_exam_images(patient_dir):
    """{'baseline_CC': path, ...} for one patient folder, or None if any of the 4 images is missing/ambiguous."""
    out = {}
    for exam, slot in C.EXAMS.items():
        files = [p for p in (patient_dir / exam).glob("*") if p.is_file()] if (patient_dir / exam).is_dir() else []
        for view in C.VIEWS:
            hits = [p for p in files if p.name.split("_")[0].upper() == view]
            if len(hits) != 1:
                return None
            out[f"{slot}_{view}"] = str(hits[0])
    return out


def build_cohort(image_dir, clinical, task, image_folders=None, verbose=True):
    """One row per patient with all 4 images and a clinical row; columns group, label, IMAGE_COLS.

    Patients are ordered by outcome group (task order), then naturally by Study ID. Image folders without a
    clinical row, or without all 4 images, are left out and reported.
    """
    image_dir = Path(image_dir)
    image_folders = image_folders or C.IMAGE_FOLDERS
    rows, no_clinical, incomplete = [], [], []
    for group, label in C.TASKS[task].items():
        folder = image_dir / image_folders[group]
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for pdir in sorted((p for p in folder.iterdir() if p.is_dir()), key=lambda p: natural_key(p.name)):
            sid = pdir.name
            if sid not in clinical.index:
                no_clinical.append(sid)
                continue
            if clinical.at[sid, "group"] != group:
                raise ValueError(f"{sid}: image folder {folder.name} but clinical sheet {clinical.at[sid, 'sheet']!r}")
            imgs = find_exam_images(pdir)
            if imgs is None:
                incomplete.append(sid)
                continue
            rows.append({C.ID_COL: sid, "group": group, "label": label, **imgs})
    cohort = pd.DataFrame(rows).set_index(C.ID_COL)
    if verbose:
        n_rows = int(clinical["group"].isin(C.TASKS[task]).sum())
        print(f"task {task}: {len(cohort)} patients, {int(cohort.label.sum())} positive "
              f"({cohort.group.value_counts().to_dict()}); clinical rows for these groups: {n_rows}")
        if no_clinical:
            print(f"  left out {len(no_clinical)} image folders without a clinical row: {no_clinical}")
        if incomplete:
            print(f"  left out {len(incomplete)} patients without all 4 images: {incomplete}")
    return cohort


def make_transforms(img_size=384, train=True):
    """As in the paper: resize, random horizontal flip and rotation (training only)."""
    t = [transforms.Resize((img_size, img_size))]
    if train:
        t += [transforms.RandomHorizontalFlip(p=0.5), transforms.RandomRotation(degrees=10)]
    return transforms.Compose(t + [transforms.ToTensor()])


class QuadViewDataset(Dataset):
    """Returns (images [4, 3, H, W] in IMAGE_COLS order, clinical [F] float32, label)."""

    def __init__(self, image_paths, clinical, labels, transform):
        self.image_paths = np.asarray(image_paths)
        self.clinical = torch.as_tensor(clinical, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.transform = transform
        assert len(self.image_paths) == len(self.clinical) == len(self.labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        imgs = torch.stack([self.transform(Image.open(p).convert("RGB")) for p in self.image_paths[i]])
        return imgs, self.clinical[i], self.labels[i]
