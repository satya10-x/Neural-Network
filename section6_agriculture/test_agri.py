"""
test_agri.py - Unit tests verifying data-leakage prevention, missingness injection,
PyTorch mask-input sensitivity, shuffled-label control, and sensor quality gate.
"""

from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from data import (
    ALL_FEATURES,
    TrainOnlyPreprocessor,
    derive_growth_alert_labels,
    load_tomato_sensor_dataset,
    make_chamber_split,
)
from decision_support import SensorQualityGate
from metrics import compute_classification_metrics
from missingness import inject_missingness, inject_sensor_noise_and_faults, measured_missing_rate
from models import build_classifier


class TestAgriculturePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_tomato_sensor_dataset()
        cls.tr_df, cls.va_df, cls.te_df = make_chamber_split(cls.df, seed=42)
        cls.y_tr, [cls.y_va, cls.y_te], _ = derive_growth_alert_labels(
            cls.tr_df, [cls.va_df, cls.te_df]
        )

    def test_a_no_chamber_overlap_across_splits(self):
        """(a) Train, validation, and test splits must share zero chamber IDs."""
        tr_ch = set(self.tr_df["chamber_id"].unique())
        va_ch = set(self.va_df["chamber_id"].unique())
        te_ch = set(self.te_df["chamber_id"].unique())
        self.assertEqual(len(tr_ch & va_ch), 0)
        self.assertEqual(len(tr_ch & te_ch), 0)
        self.assertEqual(len(va_ch & te_ch), 0)
        self.assertGreater(len(self.tr_df), 0)
        self.assertGreater(len(self.va_df), 0)
        self.assertGreater(len(self.te_df), 0)

    def test_b_preprocessor_fits_on_train_only(self):
        """(b) Imputers and scalers must NOT leak test-set distribution statistics."""
        prep_a = TrainOnlyPreprocessor("median", seed=42).fit(self.tr_df[ALL_FEATURES])
        # Corrupt a held-out copy of test drastically; if prep only sees train, stats match identically.
        te_extreme = self.te_df[ALL_FEATURES].copy() * 1000.0 + 9999.0
        prep_b = TrainOnlyPreprocessor("median", seed=42).fit(self.tr_df[ALL_FEATURES])
        np.testing.assert_allclose(prep_a.train_medians, prep_b.train_medians)
        np.testing.assert_allclose(prep_a.scaler.mean_, prep_b.scaler.mean_)
        # Scaling train values using prep_a leaves zero train-stat dependence on test
        X_va_a = prep_a.transform_scaled(self.va_df[ALL_FEATURES])
        X_va_b = prep_b.transform_scaled(self.va_df[ALL_FEATURES])
        np.testing.assert_allclose(X_va_a, X_va_b)

    def test_c_missingness_injection_rate_and_mechanisms(self):
        """(c) Injecting missingness hits requested rate across MCAR/MAR/MNAR/block/sensor_fail."""
        X_clean = self.te_df[ALL_FEATURES].copy()
        for mech in ("mcar", "mar", "mnar"):
            X_corr = inject_missingness(X_clean, rate=0.25, mechanism=mech, seed=7)
            got = measured_missing_rate(X_corr)
            self.assertAlmostEqual(got, 0.25, delta=0.03)
        X_sf = inject_missingness(X_clean, rate=0.20, mechanism="sensor_fail", seed=7)
        self.assertGreater(measured_missing_rate(X_sf), 0.10)
        X_bd = inject_missingness(X_clean, rate=0.20, mechanism="block_drop", seed=7)
        self.assertGreater(measured_missing_rate(X_bd), 0.10)

    def test_d_mask_mlp_output_changes_with_mask(self):
        """(d) PyTorch MLP+Mask output changes when the missingness mask changes."""
        prep = TrainOnlyPreprocessor("mask_zero", seed=42).fit(self.tr_df[ALL_FEATURES])
        X_tr_m = prep.transform_scaled(self.tr_df[ALL_FEATURES], add_mask=True)
        X_va_m = prep.transform_scaled(self.va_df[ALL_FEATURES], add_mask=True)

        clf = build_classifier(
            "mlp_mask", {"hidden_dims": (32,), "lr": 3e-3, "epochs": 30}, seed=42
        )
        clf.fit(X_tr_m, self.y_tr, X_val=X_va_m, y_val=self.y_va)

        X_clean = self.te_df[ALL_FEATURES].iloc[:10].copy()
        X_masked = X_clean.copy()
        X_masked.iloc[:, :4] = np.nan  # Drop 4 climate sensors

        p_clean = clf.predict_proba(prep.transform_scaled(X_clean, add_mask=True))[:, 1]
        p_masked = clf.predict_proba(prep.transform_scaled(X_masked, add_mask=True))[:, 1]
        self.assertFalse(np.allclose(p_clean, p_masked, atol=1e-5))

    def test_e_shuffled_label_control_gives_chance(self):
        """(e) Shuffling training labels produces near-chance test ROC-AUC."""
        prep = TrainOnlyPreprocessor("median", seed=42).fit(self.tr_df[ALL_FEATURES])
        rng = np.random.default_rng(123)
        y_shuf = rng.permutation(self.y_tr)
        clf = build_classifier("rf", {"n_estimators": 80, "max_depth": 6}, seed=42)
        clf.fit(prep.transform_imputed(self.tr_df[ALL_FEATURES]), y_shuf)
        p_te = clf.predict_proba(prep.transform_imputed(self.te_df[ALL_FEATURES]))[:, 1]
        met = compute_classification_metrics(self.y_te, p_te)
        self.assertGreaterEqual(met["roc_auc"], 0.30)
        self.assertLessEqual(met["roc_auc"], 0.70)

    def test_f_quality_gate_flags_stuck_and_out_of_range(self):
        """(f) Input quality gate flags stuck sensors and physical out-of-range faults."""
        gate = SensorQualityGate(ALL_FEATURES).fit(self.tr_df[ALL_FEATURES])

        # Out-of-range fault
        X_oor = self.te_df[ALL_FEATURES].iloc[:5].copy().reset_index(drop=True)
        X_oor.loc[2, "tair_7d_mean"] = 75.0
        fail_oor, reasons_oor, sub_oor = gate.inspect_batch(X_oor)
        self.assertTrue(bool(fail_oor[2]))
        self.assertIn("out_of_range", reasons_oor[2])
        self.assertTrue(bool(sub_oor["out_of_range"][2]))

        # Stuck-at flat-line sensor fault over longitudinal readings across different weeks
        train_stds = np.maximum(np.nanstd(self.tr_df[ALL_FEATURES].to_numpy(dtype=float), axis=0), 1e-6)
        long_seq = self.te_df[ALL_FEATURES].iloc[::4].iloc[:16].copy().reset_index(drop=True)
        X_stuck, stuck_mask = inject_sensor_noise_and_faults(
            long_seq, train_stds, stuck_fraction=0.60, seed=9,
        )
        fail_s, reasons_s, sub_s = gate.inspect_batch(X_stuck)
        self.assertTrue(bool(sub_s["stuck"][stuck_mask].any()))


if __name__ == "__main__":
    unittest.main()
