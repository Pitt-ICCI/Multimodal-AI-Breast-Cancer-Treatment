"""Clinical spreadsheet loading and encoding.

All sheets are read into one table and encoded with one encoder, so every patient gets the same columns
whatever sheet (outcome group) they come from. Registry codes are categories: 988, 988.0 and "988" (sheets
store the same code as int, float or text) are the same level. Every level gets its own one-hot column.
"""
import re

import numpy as np
import pandas as pd

from . import config as C


def code_str(v):
    """Category label of a spreadsheet cell: 988, 988.0 and ' 988' -> '988'; missing stays NaN."""
    if pd.isna(v):
        return np.nan
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if isinstance(v, (int, np.integer)) or (isinstance(v, (float, np.floating)) and float(v).is_integer()):
        return str(int(v))
    s = str(v).strip()
    return s if s else np.nan


def tnm_str(v):
    """Pathologic T/N label in one spelling: 'pT1b' -> 'p1B', 'pN0' -> 'p0', 'p1C' -> 'p1C'."""
    v = code_str(v)
    if pd.isna(v):
        return v
    m = re.fullmatch(r"([pcy]?)[TN]?(.+)", v)
    return m.group(1).lower() + m.group(2).upper()


def load_clinical(xlsx, sheets=None, features=None, id_col=C.ID_COL, tnm_features=C.TNM_FEATURES):
    """One row per patient (index = Study ID) with a `group` column and the clinical features."""
    sheets = sheets or C.SHEETS
    features = features or C.CLINICAL_FEATURES
    parts = []
    for sheet, group in sheets.items():
        d = pd.read_excel(xlsx, sheet_name=sheet)
        d.columns = [str(c).strip() for c in d.columns]
        missing = [c for c in [id_col, *features] if c not in d.columns]
        if missing:
            raise KeyError(f"sheet {sheet!r} lacks columns {missing}")
        d = d[[id_col, *features]].dropna(subset=[id_col])
        parts.append(d.assign(group=group, sheet=sheet))
    df = pd.concat(parts, ignore_index=True)
    df[id_col] = df[id_col].map(code_str)
    dup = df[id_col][df[id_col].duplicated()].unique()
    if len(dup):
        raise ValueError(f"{len(dup)} Study IDs appear more than once across sheets, e.g. {list(dup[:5])}")
    for f, kind in features.items():
        if kind == "categorical":
            df[f] = df[f].map(tnm_str if f in tnm_features else code_str).astype(object)
        else:
            df[f] = pd.to_numeric(df[f], errors="coerce")
    return df.set_index(id_col)


class ClinicalEncoder:
    """Fit on the training patients, then transform any patients to a float32 matrix.

    continuous: missing -> training median, then z-scored with the training mean / SD.
    categorical: one column per level seen in training; a missing or unseen value sets all of them to 0.
    """

    def __init__(self, features=None):
        self.features = dict(features or C.CLINICAL_FEATURES)
        self.stats = {}
        self.feature_names = []

    def fit(self, df):
        names = []
        for f, kind in self.features.items():
            col = df[f]
            if kind == "continuous":
                x = pd.to_numeric(col, errors="coerce")
                std = float(x.std())
                self.stats[f] = {"median": float(x.median()), "mean": float(x.mean()),
                                 "std": std if std > 1e-8 else 1.0}
                names.append(f)
            elif kind == "categorical":
                levels = sorted(col.dropna().astype(str).unique())
                self.stats[f] = {"levels": levels}
                names += [f"{f}={lvl}" for lvl in levels]
            else:
                raise ValueError(f"{f}: unknown feature type {kind!r}")
        self.feature_names = names
        return self

    def transform(self, df):
        if not self.stats:
            raise RuntimeError("call fit() first")
        cols = []
        for f, kind in self.features.items():
            s, col = self.stats[f], df[f]
            if kind == "continuous":
                x = pd.to_numeric(col, errors="coerce").fillna(s["median"]).to_numpy(float)
                cols.append((x - s["mean"]) / s["std"])
            else:
                miss = col.isna().to_numpy()
                vals = col.astype(str).to_numpy()
                cols += [((vals == lvl) & ~miss).astype(float) for lvl in s["levels"]]
        return np.stack(cols, axis=1).astype(np.float32)

    @property
    def dim(self):
        return len(self.feature_names)
