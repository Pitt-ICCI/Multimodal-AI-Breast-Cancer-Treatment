"""Synthetic-data tests (no patient data needed):  PYTHONPATH=src python -m unittest discover tests"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from mmrec import config as C
from mmrec.clinical import ClinicalEncoder, code_str, load_clinical, tnm_str
from mmrec.data import QuadViewDataset, build_cohort, make_transforms
from mmrec.losses import focal_loss
from mmrec.model import QuadView

FEATURES = {"Age": "continuous", "HER2": "categorical", "Race": "categorical"}
SHEETS = {"Controls": "no_recurrence", "New primaries": "new_primary"}


def write_xlsx(path):
    # the same codes stored differently per sheet (int / float with blanks / text), as in registry exports
    controls = pd.DataFrame({C.ID_COL: ["P1", "P2", "P3", "P4"], "Age": [50, 60, np.nan, 70],
                             "HER2": [10, 20, 988, 10], "Race": ["White", "Black", "Asian", "White"]})
    primaries = pd.DataFrame({C.ID_COL: ["P5", "P6", "P7"], "Age": [55, 65, 75],
                              "HER2": [988.0, np.nan, 20.0], "Race": [" White", "Black", np.nan]})
    with pd.ExcelWriter(path) as w:
        controls.to_excel(w, sheet_name="Controls", index=False)
        primaries.to_excel(w, sheet_name="New primaries", index=False)


class ClinicalTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.xlsx = Path(self.tmp.name) / "clinical.xlsx"
        write_xlsx(self.xlsx)
        self.df = load_clinical(self.xlsx, sheets=SHEETS, features=FEATURES)

    def tearDown(self):
        self.tmp.cleanup()

    def test_code_str(self):
        self.assertEqual({code_str(988), code_str(988.0), code_str("988"), code_str(" 988 ")}, {"988"})
        self.assertTrue(pd.isna(code_str(np.nan)) and pd.isna(code_str("  ")))
        self.assertEqual(code_str(2.5), "2.5")

    def test_tnm_str(self):
        for raw, want in [("pT1b", "p1B"), ("p1B", "p1B"), ("pN0", "p0"), ("p0", "p0"), ("pIS", "pIS"),
                          ("p1MI", "p1MI"), ("p0I-", "p0I-"), ("c0", "c0"), ("pX", "pX"), (" pT2 ", "p2")]:
            self.assertEqual(tnm_str(raw), want, raw)
        self.assertTrue(pd.isna(tnm_str(np.nan)))

    def test_load(self):
        self.assertEqual(list(self.df.index), [f"P{i}" for i in range(1, 8)])
        self.assertEqual(self.df.loc["P5", "HER2"], "988")
        self.assertEqual(self.df.loc["P3", "HER2"], "988")
        self.assertEqual(self.df.loc["P5", "Race"], "White")
        self.assertEqual(self.df.loc["P6", "group"], "new_primary")

    def test_duplicate_ids_rejected(self):
        dup = Path(self.tmp.name) / "dup.xlsx"
        with pd.ExcelWriter(dup) as w:
            for sheet in SHEETS:
                pd.DataFrame({C.ID_COL: ["P1"], "Age": [50], "HER2": [10], "Race": ["White"]}).to_excel(
                    w, sheet_name=sheet, index=False)
        with self.assertRaises(ValueError):
            load_clinical(dup, sheets=SHEETS, features=FEATURES)

    def test_encoder(self):
        enc = ClinicalEncoder(FEATURES).fit(self.df)
        # every level of every sheet gets a column (no level dropped), one code = one column
        self.assertEqual(enc.feature_names, ["Age", "HER2=10", "HER2=20", "HER2=988",
                                             "Race=Asian", "Race=Black", "Race=White"])
        x = enc.transform(self.df)
        self.assertEqual(x.shape, (7, 7))
        self.assertEqual(x.dtype, np.float32)
        age = x[:, 0]
        self.assertAlmostEqual(float(age[[0, 1, 3, 4, 5, 6]].mean()), 0.0, places=5)  # z-scored
        self.assertAlmostEqual(float(age[2]), 0.0, places=5)  # median-imputed (median = mean = 62.5 here)
        np.testing.assert_array_equal(x[4, 1:4], [0, 0, 1])   # 988.0 in sheet 2 == 988 in sheet 1
        np.testing.assert_array_equal(x[5, 1:4], [0, 0, 0])   # missing -> all zeros
        np.testing.assert_array_equal(x[6, 4:7], [0, 0, 0])

    def test_encoder_train_only_levels(self):
        enc = ClinicalEncoder(FEATURES).fit(self.df.loc[["P1", "P2", "P4"]])
        self.assertNotIn("HER2=988", enc.feature_names)
        x = enc.transform(self.df)
        self.assertEqual(x.shape[1], enc.dim)
        np.testing.assert_array_equal(x[2, 1:3], [0, 0])     # level unseen in training -> all zeros


class CohortTest(unittest.TestCase):
    def test_build_cohort(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            xlsx = tmp / "clinical.xlsx"
            write_xlsx(xlsx)
            clin = load_clinical(xlsx, sheets=SHEETS, features=FEATURES)
            folders = {"no_recurrence": "No_Recurrence", "new_primary": "Primary"}
            layout = {"No_Recurrence": ["P10", "P2", "P1", "P3", "P4"], "Primary": ["P5", "P6", "P7", "P99"]}
            for folder, ids in layout.items():
                for sid in ids:
                    for exam in ("baseline", "follow_up_1"):
                        d = tmp / "images" / folder / sid / exam
                        d.mkdir(parents=True)
                        for view in ("CC", "MLO"):
                            if sid == "P7" and exam == "follow_up_1" and view == "MLO":
                                continue      # incomplete patient
                            Image.new("L", (40, 60), 128).save(d / f"{view}_Right.jpg")
            cohort = build_cohort(tmp / "images", clin, task=1, image_folders=folders, verbose=False)
            # P10 / P99 have no clinical row, P7 lacks an image; order: group, then natural Study ID order
            self.assertEqual(list(cohort.index), ["P1", "P2", "P3", "P4", "P5", "P6"])
            self.assertEqual(list(cohort.label), [0, 0, 0, 0, 1, 1])
            self.assertTrue(cohort.loc["P5", "followup_MLO"].endswith("Primary/P5/follow_up_1/MLO_Right.jpg"))

            ds = QuadViewDataset(cohort[C.IMAGE_COLS].to_numpy(), np.zeros((6, 3)), cohort.label.to_numpy(),
                                 make_transforms(64, train=True))
            imgs, clinical, label = ds[4]
            self.assertEqual(tuple(imgs.shape), (4, 3, 64, 64))
            self.assertEqual(int(label), 1)

            clin.loc["P5", "group"] = "no_recurrence"      # folder / sheet disagreement is an error
            with self.assertRaises(ValueError):
                build_cohort(tmp / "images", clin, task=1, image_folders=folders, verbose=False)


class ModelTest(unittest.TestCase):
    def test_forward_backward(self):
        torch.manual_seed(0)
        model = QuadView(clinical_dim=7, backbone="swin_tiny_patch4_window7_224", img_size=224, pretrained=False)
        images, clinical = torch.randn(2, 4, 3, 224, 224), torch.randn(2, 7)
        logits = model(images, clinical)
        self.assertEqual(tuple(logits.shape), (2, 2))
        loss = focal_loss(logits, torch.tensor([0, 1]))
        loss.backward()
        self.assertIsNotNone(model.backbone.patch_embed.proj.weight.grad)
        self.assertIsNotNone(model.clinical_mlp[0].weight.grad)

    def test_focal_loss(self):
        logits, y = torch.tensor([[2.0, -1.0], [0.0, 0.5]]), torch.tensor([0, 1])
        ce = torch.nn.functional.cross_entropy(logits, y, reduction="none")
        expected = (0.25 * (1 - torch.exp(-ce)) ** 2 * ce).mean()
        self.assertAlmostEqual(float(focal_loss(logits, y)), float(expected), places=6)
        self.assertAlmostEqual(float(focal_loss(logits, y, alpha=1, gamma=0)), float(ce.mean()), places=6)


if __name__ == "__main__":
    unittest.main()
