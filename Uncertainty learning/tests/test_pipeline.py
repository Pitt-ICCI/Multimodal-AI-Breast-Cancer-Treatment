"""PYTHONPATH=src python -m unittest discover tests"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ddsm_uq import config, metrics
from ddsm_uq.splits import check_splits, fold_indices, load_splits, make_splits, save_splits
from ddsm_uq.train import TrainConfig, fit_fold

CSV_DIR = config.DATA_DIR / "csv"


def real_patients():
    """Patient ids / labels of the real CBIS-DDSM mass set, in pickle row order (train CSV then test CSV)."""
    df = pd.concat([pd.read_csv(CSV_DIR / "mass_case_description_train_set.csv"),
                    pd.read_csv(CSV_DIR / "mass_case_description_test_set.csv")], ignore_index=True)
    return df["patient_id"].to_numpy(), (df["pathology"] == "MALIGNANT").astype(int).to_numpy()


class TestSplits(unittest.TestCase):
    @unittest.skipUnless((CSV_DIR / "mass_case_description_train_set.csv").exists(), "CBIS-DDSM CSVs not found")
    def test_real_data_no_patient_overlap(self):
        pid, y = real_patients()
        s = make_splits(pid, y, n_folds=5, val_frac=0.15, seed=42)
        check_splits(s)  # raises on any overlap
        self.assertEqual(sorted(s["test_fold"].value_counts().index), [0, 1, 2, 3, 4])
        for k in range(5):
            tr, va, te = fold_indices(s, k)
            self.assertTrue(0.10 < len(va) / (len(tr) + len(va)) < 0.20)
            for idx in (tr, va, te):  # class balance stays near the overall 46%
                self.assertLess(abs(y[idx].mean() - y.mean()), 0.06)

    def test_check_detects_leak(self):
        rng = np.random.default_rng(0)
        pid = np.repeat([f"P{i}" for i in range(60)], 2)
        y = np.repeat(rng.integers(0, 2, 60), 2)
        s = make_splits(pid, y, n_folds=5, seed=1)
        bad = s.copy()
        tr, _, te = fold_indices(bad, 0)
        bad.loc[te[0], "patient_id"] = bad.loc[tr[0], "patient_id"]
        with self.assertRaises(AssertionError):
            check_splits(bad)

    def test_load_checks_alignment(self):
        pid = np.repeat([f"P{i}" for i in range(40)], 2)
        y = np.tile([0, 1], 40)
        s = make_splits(pid, y, n_folds=4, seed=0)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.csv"
            save_splits(s, p)
            df = pd.DataFrame({"patient_id": pid, "labels": y})
            load_splits(p, df)
            with self.assertRaises(ValueError):
                load_splits(p, df.iloc[::-1].reset_index(drop=True))


class TestMetrics(unittest.TestCase):
    def test_perfect_ranking_has_zero_eaurc(self):
        rng = np.random.default_rng(0)
        label = rng.integers(0, 2, 500)
        prob = np.where(rng.random(500) < 0.8, label, 1 - label) * 0.6 + 0.2
        wrong = ((prob >= 0.5) != label).astype(float)
        rc, _ = metrics.risk_coverage(prob, label, uncertainty=wrong + 1e-3 * rng.random(500))
        self.assertAlmostEqual(rc["eaurc"], 0.0, places=6)
        rc_rand, _ = metrics.risk_coverage(prob, label, uncertainty=rng.random(500))
        self.assertGreater(rc_rand["eaurc"], 0.02)

    def test_ece(self):
        rng = np.random.default_rng(1)
        p = rng.random(200000)
        y = (rng.random(200000) < p).astype(int)
        self.assertLess(metrics.ece_toplabel(p, y), 0.01)
        self.assertLess(metrics.ece_binary(p, y), 0.01)
        self.assertGreater(metrics.ece_binary(np.clip(p + 0.2, 0, 1), y), 0.1)

    def test_temperature_recovers_scale(self):
        rng = np.random.default_rng(2)
        z = rng.normal(0, 3, 20000)
        y = (rng.random(20000) < 1 / (1 + np.exp(-z))).astype(int)
        self.assertAlmostEqual(metrics.fit_temperature(2 * z, y), 2.0, delta=0.15)


class TestLosses(unittest.TestCase):
    def test_ratio_weight_is_u_over_u_plus_1(self):
        from ddsm_uq.losses import heteroscedastic_bce_loss, heteroscedastic_ratio_loss
        mu, y = torch.tensor([0.3, -1.0, 2.0]), torch.tensor([1.0, 0.0, 0.0])
        lv = torch.tensor([-2.0, 0.0, 3.0])
        u = torch.exp(lv)
        per = [heteroscedastic_bce_loss(mu[i:i + 1], lv[i:i + 1], y[i:i + 1]) for i in range(3)]
        expected = torch.stack([u[i] / (u[i] + 1) * per[i] for i in range(3)]).mean()
        self.assertAlmostEqual(float(heteroscedastic_ratio_loss(mu, lv, y)), float(expected), places=6)


class TestTrainingSmoke(unittest.TestCase):
    def test_fit_fold_uses_validation_only(self):
        torch.manual_seed(0)
        n = 24
        X = torch.rand(n, 3, 32, 32)
        y = torch.tensor([0.0, 1.0] * (n // 2))
        tr, va = np.arange(0, 16), np.arange(16, 20)   # rows 20-23 = "test", never passed in
        for loss, select in (("sigmoid", "val_nll"), ("ratio", "val_nll"), ("bce", "last")):
            cfg = TrainConfig(loss=loss, epochs=3, min_epochs=1, pretrained=False, select=select,
                              num_workers=0, batch_size=4)
            model, hist, info = fit_fold(X, y, tr, va, cfg, torch.device("cpu"), log=lambda *_: None)
            self.assertEqual(len(hist), 3)
            self.assertIn(info["best_epoch"], (2, 3))
            if select == "last":
                self.assertEqual(info["best_epoch"], 3)


if __name__ == "__main__":
    unittest.main()
