"""Self-checks for the Week 11 feature engineering pipeline."""
import unittest
from pathlib import Path

import pandas as pd

from feature_pipeline import (
    engineer_features,
    load_las,
    load_scada,
    merge_inputs,
)


ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"


class ProjectFilesTest(unittest.TestCase):
    def test_inputs_exist(self):
        self.assertTrue((DATA_DIR / "scada_synthetic.csv").is_file())
        self.assertTrue((DATA_DIR / "well_b_synthetic.las").is_file())


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.scada = load_scada(DATA_DIR / "scada_synthetic.csv")
        self.las = load_las(DATA_DIR / "well_b_synthetic.las")

    def test_inputs_merge_to_nine_depth_aligned_rows(self):
        merged = merge_inputs(self.las, self.scada)

        self.assertEqual(len(merged), 9)
        self.assertFalse(merged.duplicated(["well_id", "depth_m"]).any())
        self.assertTrue(merged["well_id"].notna().all())
        self.assertTrue(merged["depth_m"].notna().all())

    def test_features_include_missing_flags_and_expected_columns(self):
        merged = merge_inputs(self.las, self.scada)
        features = engineer_features(merged)

        expected_columns = {
            "pressure_missing_flag",
            "flow_missing_flag",
            "pressure_delta_psi",
            "pressure_var_3",
            "temperature_delta_c",
            "cumulative_sampled_flow",
            "gamma_density_ratio",
        }
        self.assertTrue(expected_columns.issubset(features.columns))
        self.assertEqual(int(features["pressure_missing_flag"].sum()), 1)
        self.assertEqual(int(features["flow_missing_flag"].sum()), 1)

    def test_duplicate_join_keys_are_rejected(self):
        duplicate_scada = pd.concat(
            [self.scada, self.scada.iloc[[0]]],
            ignore_index=True,
        )

        with self.assertRaisesRegex(ValueError, "duplicate"):
            merge_inputs(self.las, duplicate_scada)


if __name__ == "__main__":
    unittest.main()