
"""Week 11 Class 5 independent capstone."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import lasio

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def run_general(input_csv: Path, metadata_json: Path, out_dir: Path):
    """Clean, engineer, split and preprocess the general dataset."""

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load and validate the general dataset
    df = pd.read_csv(input_csv)

    required = [
        "sample_id", "mean_radius", "mean_texture",
        "mean_perimeter", "mean_area", "lab_site", "instrument"
    ]
    assert all(column in df.columns for column in required)

    # 2. Load and join synthetic site metadata
    with open(metadata_json, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    sites = pd.DataFrame(metadata["sites"])
    df = df.merge(sites, on="lab_site", how="left", indicator=True)

    # 3. Record quality issues before cleaning
    quality = pd.DataFrame({
        "sample_id": df["sample_id"],
        "missing_mean_radius": df["mean_radius"].isna(),
        "missing_mean_texture": df["mean_texture"].isna(),
        "missing_mean_perimeter": df["mean_perimeter"].isna(),
        "missing_mean_area": df["mean_area"].isna(),
        "invalid_mean_area": df["mean_area"].notna() & (df["mean_area"] <= 0),
        "unmatched_lab_site": df["_merge"] == "left_only"
    })

    # Flag outlier candidates using the IQR method.
    for column in ["mean_radius", "mean_texture",
                   "mean_perimeter", "mean_area"]:
        values = df[column].dropna()
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        quality[f"{column}_outlier_candidate"] = (
            (df[column] < lower) | (df[column] > upper)
        ).fillna(False)

    # 4. Exclude only records with non-positive mean_area.
    valid = df.loc[
        df["mean_area"].isna() | (df["mean_area"] > 0)
    ].copy()

    # 5. Engineer numerical features with denominator checks.
    valid["area_per_radius_sq"] = (
        valid["mean_area"] /
        valid["mean_radius"].pow(2).replace(0, np.nan)
    )
    valid["texture_perimeter_ratio"] = (
        valid["mean_texture"] /
        valid["mean_perimeter"].replace(0, np.nan)
    )

    # Remove metadata merge indicator; keep region as a feature.
    valid = valid.drop(columns=["_merge"])

    # 6. Separate target-free feature columns.
    # sample_id is an identifier, not a model feature.
    X = valid.drop(columns=["sample_id"])
    numeric_columns = [
        "mean_radius", "mean_texture", "mean_perimeter",
        "mean_area", "area_per_radius_sq",
        "texture_perimeter_ratio"
    ]
    categorical_columns = ["lab_site", "instrument", "region"]

    # 7. Split before fitting preprocessing to avoid leakage.
    X_train, X_test = train_test_split(
        X, test_size=0.20, random_state=42
    )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    # Fit only on training data.
    train_array = preprocessor.fit_transform(X_train)
    test_array = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()

    train_features = pd.DataFrame(
        train_array, columns=feature_names, index=X_train.index
    )
    test_features = pd.DataFrame(
        test_array, columns=feature_names, index=X_test.index
    )

    # 8. Validate processed matrices.
    assert list(train_features.columns) == list(test_features.columns)
    assert not train_features.isna().any().any()
    assert not test_features.isna().any().any()
    assert (valid["mean_area"].dropna() > 0).all()

    # 9. Export required files.
    train_features.to_csv(out_dir / "general_train_features.csv", index=False)
    test_features.to_csv(out_dir / "general_test_features.csv", index=False)
    quality.to_csv(out_dir / "general_quality_report.csv", index=False)

    schema = {
        "columns": feature_names.tolist(),
        "source": "Public-derived instructional dataset; see DATASET_CARD.md",
        "metadata_join": "lab_site",
        "excluded_records": int(quality["invalid_mean_area"].sum()),
        "cleaning_decisions": [
            "Records with non-positive mean_area excluded.",
            "Missing numerical values imputed using training medians.",
            "Missing categorical values imputed using training most frequent values.",
            "Numerical features scaled using training data only.",
            "Categorical features one-hot encoded.",
            "IQR outlier candidates flagged, not automatically removed.",
            "Invalid ratio denominators produce missing values before imputation."
        ],
        "split": {
            "method": "train_test_split",
            "test_size": 0.20,
            "random_state": 42,
            "train_count": len(X_train),
            "test_count": len(X_test)
        }
    }

    with open(out_dir / "general_feature_schema.json", "w", encoding="utf-8") as file:
        json.dump(schema, file, indent=2)

    print("Part A completed successfully.")
    print("Training records:", len(train_features))
    print("Testing records:", len(test_features))



def run_industrial(las_path: Path, scada_csv: Path, out_dir: Path):
    """Join LAS and SCADA data and engineer industrial features."""

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Read the LAS and SCADA files.
    las = lasio.read(las_path)
    las_df = las.df().reset_index()
    scada = pd.read_csv(scada_csv)

    required_scada = [
        "timestamp", "well_id", "depth_m",
        "pressure_psi", "temperature_f", "flow_bpd"
    ]
    assert all(column in scada.columns for column in required_scada)
    assert all(column in las_df.columns for column in ["DEPT", "TEMP"])

    # 2. Confirm the LAS depth and temperature units.
    curve_units = {
        curve.mnemonic: curve.unit for curve in las.curves
    }
    assert curve_units["DEPT"].upper() == "M"
    assert curve_units["TEMP"].upper() == "DEGC"

    # 3. Sort sensor readings chronologically.
    scada["timestamp"] = pd.to_datetime(
        scada["timestamp"], errors="raise"
    )
    scada = scada.sort_values("timestamp").reset_index(drop=True)

    # 4. Record data-quality issues.
    scada["missing_pressure"] = scada["pressure_psi"].isna()
    scada["duplicate_depth"] = scada["depth_m"].duplicated(
        keep=False
    )
    scada["unmatched_depth"] = ~scada["depth_m"].isin(
        las_df["DEPT"]
    )

    # 5. Convert pressure from psi to kPa.
    scada["pressure_kpa"] = scada["pressure_psi"] * 6.89476

    # 6. Convert temperature from Fahrenheit to Celsius.
    scada["temperature_c"] = (
        scada["temperature_f"] - 32
    ) * 5 / 9

    # 7. Calculate rolling pressure variance.
    scada["rolling_pressure_variance"] = (
        scada["pressure_kpa"]
        .rolling(window=3, min_periods=2)
        .var()
    )

    # 8. Calculate cumulative sampled flow.
    scada["cumulative_sampled_flow"] = scada["flow_bpd"].cumsum()

    # 9. Join SCADA readings to LAS measurements by depth.
    merged = scada.merge(
        las_df,
        left_on="depth_m",
        right_on="DEPT",
        how="left",
        indicator=True,
        validate="many_to_one"
    )

    # 10. Calculate temperature difference.
    merged["temperature_difference_c"] = (
        merged["temperature_c"] - merged["TEMP"]
    )

    # 11. Keep matched records in the features output.
    features = merged.loc[
        merged["_merge"] == "both"
    ].copy()

    features = features.drop(columns=["_merge"])

    # 12. Create an auditable row-level quality report.
    quality = scada[[
        "timestamp",
        "well_id",
        "depth_m",
        "missing_pressure",
        "duplicate_depth",
        "unmatched_depth"
    ]].copy()

    quality["quality_status"] = np.where(
        quality["unmatched_depth"],
        "QUARANTINED_UNMATCHED_DEPTH",
        "RETAINED"
    )

    # 13. Automated validation checks.
    unmatched_count = int(scada["unmatched_depth"].sum())

    assert len(features) + unmatched_count == len(scada)
    assert features["depth_m"].isin(las_df["DEPT"]).all()
    assert np.isclose(
        scada.loc[0, "pressure_kpa"],
        3032 * 6.89476
    )
    assert np.isclose(
        scada.loc[0, "temperature_c"],
        (184 - 32) * 5 / 9
    )

    # 14. Export the two required industrial outputs.
    features.to_csv(
        out_dir / "industrial_features.csv",
        index=False
    )

    quality.to_csv(
        out_dir / "industrial_quality_report.csv",
        index=False
    )

    print("Part B completed successfully.")
    print("SCADA records:", len(scada))
    print("Matched records:", len(features))
    print("Unmatched records:", unmatched_count)
    print("Missing pressure readings:", int(scada["missing_pressure"].sum()))
    print("Repeated-depth records:", int(scada["duplicate_depth"].sum()))
