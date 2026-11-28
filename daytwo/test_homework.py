"""Unit tests for the Week 11 Class 2 outlier audit."""

import unittest
import pandas as pd

from outlier_audit import audit_data


class TestOutlierAudit(unittest.TestCase):

    def setUp(self):
        self.data = pd.DataFrame({
            "sample_id": ["A", "B", "C", "D", "E", "F"],
            "alcohol": [13.2, 13.3, 13.4, 13.5, 13.6, 13.7],
            "malic_acid": [1.0, 1.1, 1.2, 1.3, 1.4, 10.0],
            "color_intensity": [5, 5, 5, 5, 5, 5],
            "proline": [100, 110, 120, 130, 140, 150],
            "target": [0, 0, 0, 1, 1, 1]
        })

    def test_invalid_proline_is_quarantined(self):
        data = self.data.copy()
        data.loc[0, "proline"] = -45

        results = audit_data(data)

        self.assertEqual(len(results["quarantine"]), 1)
        self.assertEqual(
            results["quarantine"].iloc[0]["sample_id"], "A"
        )

    def test_statistical_outlier_is_retained(self):
        results = audit_data(self.data)

        self.assertEqual(len(results["quarantine"]), 0)
        self.assertEqual(len(results["retained"]), 6)

        flagged = results["retained"].set_index("sample_id")
        self.assertTrue(flagged.loc["F", "malic_acid_iqr_outlier"])

    def test_missing_required_column_raises_error(self):
        incomplete = pd.DataFrame({
            "sample_id": ["A"],
            "alcohol": [13.2]
        })

        with self.assertRaises(ValueError):
            audit_data(incomplete)

    def test_original_values_are_preserved(self):
        results = audit_data(self.data)

        retained = results["retained"].set_index("sample_id")
        self.assertEqual(
            retained.loc["F", "malic_acid"], 10.0
        )


if __name__ == "__main__":
    unittest.main()
