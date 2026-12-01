"""Data semantics, cleaning, leakage guards, and baseline evaluation regression tests."""

import unittest

import numpy as np
import pandas as pd

from historical.baseline import choose_threshold, evaluate, make_estimator
from historical.dataset import BENCHMARK_FIELDS, RAW_FEATURES, WINDOW_FEATURES, prepare_annual, prepare_benchmark


def annual_fixture():
    rows = []
    for company, year, label in [("C_1", 1999, "failed"), ("C_1", 2000, "failed"), ("C_2", 2000, "alive")]:
        rows.append({"company_name": company, "fyear": float(year), "status_label": label,
                     **{name: float(i + 1) for i, name in enumerate(RAW_FEATURES)}, "Division": "D", "MajorGroup": 37})
    return pd.DataFrame(rows)


def benchmark_fixture():
    return {
        split: pd.DataFrame([
            {"cik": f"{split}_{label}", "fyear": year, "status_label": label,
             **{name: float(i + 1) for i, name in enumerate(WINDOW_FEATURES)}}
            for label in ["alive", "failed"]
        ]) for split, year in [("train", 2014), ("validation", 2015), ("test", 2016)]
    }


class HistoricalDataTests(unittest.TestCase):
    def test_repeated_company_label_is_preserved_without_inventing_event_years(self):
        frame, report = prepare_annual(annual_fixture())
        self.assertEqual(frame.loc[frame.company_key.eq("C_1"), "source_status"].tolist(), ["failed", "failed"])
        self.assertEqual(report["label_scope"], "company_status")
        self.assertEqual(report["company_label_distribution"], {"failed": 1, "alive": 1})
        self.assertNotIn("bankrupt_next_year", frame.columns)

    def test_exact_duplicates_removed_but_conflicting_keys_rejected(self):
        raw = annual_fixture()
        cleaned, report = prepare_annual(pd.concat([raw, raw.iloc[[0]]], ignore_index=True))
        self.assertEqual(len(cleaned), 3)
        self.assertEqual(report["exact_duplicates_removed"], 1)
        altered = raw.iloc[[0]].copy()
        altered["X1"] = 999
        with self.assertRaisesRegex(ValueError, "Conflicting rows"):
            prepare_annual(pd.concat([raw, altered], ignore_index=True))

    def test_invalid_numbers_years_and_labels_are_rejected(self):
        for column, value in [("X1", "not-a-number"), ("X1", np.inf), ("fyear", 2000.5), ("status_label", "unknown")]:
            with self.subTest(column=column, value=value):
                raw = annual_fixture().astype(object)
                raw.loc[0, column] = value
                with self.assertRaises(ValueError):
                    prepare_annual(raw)

    def test_missing_financials_remain_missing_and_zero_remains_zero(self):
        raw = annual_fixture()
        raw.loc[0, "X1"] = np.nan
        raw.loc[1, "X1"] = 0
        frame, report = prepare_annual(raw)
        self.assertTrue(pd.isna(frame.loc[0, "x1"]))
        self.assertEqual(frame.loc[1, "x1"], 0)
        self.assertEqual(report["missing_by_column"]["X1"], 1)

    def test_chronology_and_company_overlap_are_enforced(self):
        prepared, _ = prepare_benchmark(benchmark_fixture())
        self.assertEqual(len(prepared), 6)
        parts = benchmark_fixture()
        parts["test"].loc[0, "cik"] = "train_alive"
        with self.assertRaisesRegex(ValueError, "overlap"):
            prepare_benchmark(parts)
        parts = benchmark_fixture()
        parts["validation"]["fyear"] = 2013
        with self.assertRaisesRegex(ValueError, "chronological"):
            prepare_benchmark(parts)

    def test_training_preprocessing_does_not_learn_from_heldout_values(self):
        x_train = pd.DataFrame({"feature": [1.0, 3.0, np.nan, 5.0]})
        estimator = make_estimator().fit(x_train, [0, 0, 1, 1])
        median_before = estimator.named_steps["imputer"].statistics_.copy()
        mean_before = estimator.named_steps["scaler"].mean_.copy()
        estimator.predict_proba(pd.DataFrame({"feature": [1e12, np.nan]}))
        np.testing.assert_array_equal(median_before, [3.0])
        np.testing.assert_array_equal(estimator.named_steps["imputer"].statistics_, median_before)
        np.testing.assert_array_equal(estimator.named_steps["scaler"].mean_, mean_before)

    def test_majority_accuracy_does_not_hide_zero_bankruptcy_recall(self):
        result = evaluate(np.array([0] * 98 + [1] * 2), np.full(100, .02), .5)
        self.assertEqual(result["accuracy"], .98)
        self.assertEqual(result["recall"], 0)
        self.assertEqual(result["confusion_matrix"]["false_negative"], 2)
        self.assertAlmostEqual(result["pr_auc_average_precision"], .02)
        self.assertEqual(choose_threshold([0, 0, 1, 1], [.1, .4, .5, .8]), .5)


if __name__ == "__main__":
    unittest.main()
