"""Loading the preprocessed DDSM dataframe and turning it into tensors / loaders."""
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset

REQUIRED_COLUMNS = ("patient_id", "labels", "processed_images")


def load_dataframe(paths):
    """Load one or more preprocessed pickles (e.g. full_mass_train.pkl + full_mass_test.pkl,
    or full_mass_sample_cropradiomic.pkl) and concatenate them in the given order.

    The row order of the returned frame is the row order the split file refers to, so always
    pass the same paths in the same order.
    """
    if isinstance(paths, str):
        paths = [paths]
    df = pd.concat([pd.read_pickle(p) for p in paths], axis=0, ignore_index=True)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"columns {missing} missing from {paths}")
    df["labels"] = df["labels"].astype(int)
    return df


def to_tensors(df):
    """(N, H, W, 3) float images in [0, 1] -> (N, 3, H, W) float32 tensor, plus float labels."""
    X = torch.from_numpy(np.stack(df["processed_images"].to_numpy()).astype(np.float32)).permute(0, 3, 1, 2)
    y = torch.from_numpy(df["labels"].to_numpy().astype(np.float32))
    return X.contiguous(), y


# Same augmentation as the original notebooks, applied to tensors directly
# (the original went tensor -> PIL -> tensor, which only adds uint8 quantisation).
TRAIN_AUGMENT = T.Compose([
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomAffine(degrees=15, translate=(0.05, 0.05), shear=10),
])


class IndexedDataset(Dataset):
    def __init__(self, X, y, indices, transform=None):
        self.X, self.y = X, y
        self.indices = np.asarray(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        img = self.X[j]
        if self.transform is not None:
            img = self.transform(img)
        return img, self.y[j]


def make_loader(X, y, indices, train, batch_size=8, num_workers=0, seed=None):
    ds = IndexedDataset(X, y, indices, transform=TRAIN_AUGMENT if train else None)
    gen = None
    if train and seed is not None:
        gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=num_workers, generator=gen)
