"""Independent checks for median classification, paired reporting, and DCA."""

import json
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from run_jbhi_major_revision_20261017 import (
    FROZEN, OUT, digest, median_threshold, net_benefit, ranges,
)
from analysis_utils import ABLATION_PARAMS, GROUPS, score
from features import FEATURES, LOW_RISK_NIPT, OUTCOME_IN_REFERRAL


class MethodTests(unittest.TestCase):
    def test_feature_schema_and_exclusion_rule(self):
        self.assertEqual(len(FEATURES), 26)
        self.assertTrue(LOW_RISK_NIPT.search("NIPT低风险"))
        self.assertTrue(OUTCOME_IN_REFERRAL.search("本次羊水穿刺结果异常"))
        self.assertIsNone(OUTCOME_IN_REFERRAL.search("既往妊娠异常史"))

    def test_median_uses_scores_only(self):
        self.assertEqual(median_threshold([.6, .1, .4, .3, .9]), .4)
        self.assertEqual(median_threshold([.6, .4]), .5)
        with self.assertRaises(ValueError):
            median_threshold([np.nan])

    def test_dca_references_and_binary_rule(self):
        y = np.array([1, 1, 0, 0])
        grid = np.array([.2, .5])
        np.testing.assert_allclose(net_benefit(y, np.ones((4, 2)), grid), [.375, 0])
        np.testing.assert_allclose(net_benefit(y, np.zeros((4, 2)), grid), 0)
        rule = np.repeat(np.array([1, 0, 1, 0])[:, None], 2, axis=1)
        np.testing.assert_allclose(net_benefit(y, rule, grid), [.1875, 0])
        with self.assertRaises(ValueError):
            net_benefit(y, rule, [0, 1])

    def test_disjoint_ranges_not_joined(self):
        self.assertEqual(ranges(np.arange(1, 7) / 100, [0, 1, 1, 0, 1, 0]),
                         [[.02, .03], [.05, .05]])


@unittest.skipUnless((OUT / "summary.json").exists(), "Run the revision analysis first")
class ArtifactTests(unittest.TestCase):
    def test_frozen_inputs_unchanged(self):
        protocol = json.loads((OUT / "protocol.json").read_text())
        for name, value in protocol["input_sha256"].items():
            self.assertEqual(digest(FROZEN / name), value)

    def test_both_thresholds_and_counts(self):
        train = pd.read_csv(FROZEN / "train_predictions.csv")
        predictions = pd.read_csv(OUT / "median_test_predictions.csv")
        summary = json.loads((OUT / "summary.json").read_text())
        for name in ["RF", "LR_26"]:
            t = np.median(train.loc[train.model == name, "oof_raw"])
            self.assertEqual(summary[name]["threshold"], t)
            frame = predictions[predictions.model == name]
            labels = frame.raw.to_numpy() >= t
            np.testing.assert_array_equal(labels, frame.predicted)
            tn, fp, fn, tp = confusion_matrix(frame.y_true, labels).ravel()
            for key, expected in dict(tn=tn, fp=fp, fn=fn, tp=tp).items():
                self.assertEqual(summary[name][key], expected)
        self.assertEqual(summary["RF"]["tp"], 193)

    def test_only_fixed_nipt_features(self):
        model = joblib.load(OUT / "NIPT_only_RF.joblib")
        self.assertEqual(model["preprocess"].transformers_[0][2], GROUPS["NIPT"])
        for key, value in ABLATION_PARAMS.items():
            self.assertEqual(model["model"].get_params()[key], value)

    def test_unchanged_calibration_metrics(self):
        new = pd.read_csv(OUT / "calibration_ci.csv").set_index(["model", "metric"])
        predictions = pd.read_csv(OUT / "median_test_predictions.csv")
        for name in ["RF", "LR_26"]:
            frame = predictions[predictions.model == name]
            for metric in ["brier", "ece"]:
                expected = score(frame.y_true, frame.probability, frame.raw,
                                 frame.threshold.iloc[0])[metric]
                self.assertAlmostEqual(new.loc[(name + "_calibrated", metric), "value"],
                                       expected, places=12)

    def test_dca_against_confusion_matrix(self):
        dca = pd.read_csv(OUT / "dca.csv")
        predictions = pd.read_csv(OUT / "median_test_predictions.csv")
        rules = pd.read_csv(OUT / "nipt_predictions.csv")
        for name, model in [("RF", "RF"), ("LR", "LR_26"), ("NIPT_rule", None)]:
            frame = predictions[predictions.model == model] if model else rules
            p = frame.probability.to_numpy() if model else frame.nipt_rule.to_numpy()
            y = frame.y_true.to_numpy()
            for pt in [.05, .2, .3, .5, .6]:
                tn, fp, fn, tp = confusion_matrix(y, p >= pt).ravel()
                expected = (tp - fp * pt / (1 - pt)) / len(y)
                actual = dca.loc[(dca.strategy == name) & np.isclose(dca.threshold, pt),
                                 "net_benefit"].item()
                self.assertAlmostEqual(actual, expected, places=12)

    def test_subgroups_cover_test_set(self):
        subgroups = pd.read_csv(OUT / "nipt_subgroup_ap.csv")
        self.assertEqual(subgroups.n.sum(), 1208)
        self.assertEqual(subgroups.positives.sum(), 268)
        self.assertTrue((subgroups.valid_bootstrap == 2000).all())


if __name__ == "__main__":
    unittest.main()
