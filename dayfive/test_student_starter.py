
from pathlib import Path

import numpy as np
import pandas as pd

from feature_pipeline import run_general, run_industrial


DATA = Path(__file__).resolve().parent / "data"


def test_general_outputs_and_train_test_split(tmp_path):
    """Check that Part A creates all four files and uses an 80/20 split."""

    run_general(
        DATA / "general_measurements_PUBLIC_DERIVED.csv",
        DATA / "site_metadata_SYNTHETIC.json",
        tmp_path
    )

    expected_files = [
        "general_train_features.csv",
        "general_test_features.csv",
        "general_quality_report.csv",
        "general_feature_schema.json"
    ]

    for filename in expected_files:
        assert (tmp_path / filename).exists()

    train = pd.read_csv(tmp_path / "general_train_features.csv")
    test = pd.read_csv(tmp_path / "general_test_features.csv")

    assert len(train) == 143
    assert len(test) == 36
    assert list(train.columns) == list(test.columns)
    assert not train.isna().any().any()
    assert not test.isna().any().any()


def test_general_quality_report_flags_invalid_area(tmp_path):
    """Check that the invalid mean_area record is identified."""

    run_general(
        DATA / "general_measurements_PUBLIC_DERIVED.csv",
        DATA / "site_metadata_SYNTHETIC.json",
        tmp_path
    )

    quality = pd.read_csv(tmp_path / "general_quality_report.csv")

    assert quality["invalid_mean_area"].sum() == 1
    assert quality["missing_mean_area"].sum() == 3
    assert quality["missing_mean_radius"].sum() == 1
    assert quality["missing_mean_texture"].sum() == 4


def test_industrial_join_and_quality_report(tmp_path):
    """Check LAS matching and unmatched-depth quarantine."""

    run_industrial(
        DATA / "well_log_SYNTHETIC.las",
        DATA / "scada_SYNTHETIC.csv",
        tmp_path
    )

    features = pd.read_csv(tmp_path / "industrial_features.csv")
    quality = pd.read_csv(tmp_path / "industrial_quality_report.csv")

    assert len(features) == 17
    assert len(quality) == 18
    assert not features["depth_m"].eq(1499).any()
    assert quality["unmatched_depth"].sum() == 1
    assert quality["missing_pressure"].sum() == 1


def test_industrial_engineered_calculations(tmp_path):
    """Check unit conversions and cumulative sampled flow."""

    run_industrial(
        DATA / "well_log_SYNTHETIC.las",
        DATA / "scada_SYNTHETIC.csv",
        tmp_path
    )

    features = pd.read_csv(tmp_path / "industrial_features.csv")

    first = features.iloc[0]

    expected_pressure = 3032 * 6.89476
    expected_temperature = (184 - 32) * 5 / 9
    expected_difference = expected_temperature - 82

    assert np.isclose(first["pressure_kpa"], expected_pressure)
    assert np.isclose(first["temperature_c"], expected_temperature)
    assert np.isclose(
        first["temperature_difference_c"],
        expected_difference
    )

    assert features["cumulative_sampled_flow"].is_monotonic_increasing
    assert features["rolling_pressure_variance"].notna().any()
