"""Week 11 Class 4 — feature engineering from synthetic LAS and SCADA data."""
from pathlib import Path

import lasio
import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "outputs"

KEYS = ["well_id", "depth_m"]
SCADA_NUMERIC_COLUMNS = [
    "depth_m",
    "pressure_psi",
    "flow_m3_h",
    "temperature_c",
]


def load_scada(path: Path) -> pd.DataFrame:
    """Load SCADA CSV, validate its schema, retain missing values, and sort."""
    df = pd.read_csv(path)

    required = {
        "well_id",
        "depth_m",
        "pressure_psi",
        "flow_m3_h",
        "temperature_c",
    }
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"SCADA CSV is missing required columns: {sorted(missing_columns)}"
        )

    df = df[list(required)].copy()
    df["well_id"] = df["well_id"].astype("string").str.strip()

    if df["well_id"].isna().any() or df["well_id"].eq("").any():
        raise ValueError("SCADA well_id values must be present and non-empty.")

    for column in SCADA_NUMERIC_COLUMNS:
        original = df[column]
        converted = pd.to_numeric(original, errors="coerce")

        # Allow blank cells as missing, but reject non-blank text.
        invalid = original.notna() & original.astype("string").str.strip().ne("")
        invalid &= converted.isna()
        if invalid.any():
            examples = original[invalid].head(3).tolist()
            raise ValueError(
                f"SCADA column {column!r} contains non-numeric values: {examples}"
            )

        df[column] = converted

    if df["depth_m"].isna().any():
        raise ValueError("SCADA depth_m must be numeric and non-missing.")

    return df.sort_values(KEYS).reset_index(drop=True)


def load_las(path: Path) -> pd.DataFrame:
    """Read LAS curves and return well_id, depth, gamma, and density."""
    las = lasio.read(str(path))

    # Inspect curve mnemonics, ignoring case and surrounding whitespace.
    curves = {
        curve.mnemonic.strip().upper(): curve.mnemonic
        for curve in las.curves
    }

    def find_curve(*candidates: str) -> str:
        for candidate in candidates:
            mnemonic = curves.get(candidate.upper())
            if mnemonic is not None:
                return mnemonic
        raise ValueError(
            f"LAS file is missing a required curve. Expected one of: {candidates}"
        )

    depth_curve = find_curve("DEPT", "DEPTH", "MD")
    gamma_curve = find_curve("GR", "GAMMA", "GAMMA_API")
    density_curve = find_curve("RHOB", "DEN", "DENSITY")

    # Use the selected depth curve explicitly rather than assuming the index.
    depth = np.asarray(las[depth_curve], dtype=float)
    gamma = np.asarray(las[gamma_curve], dtype=float)
    density = np.asarray(las[density_curve], dtype=float)

    # Replace the LAS-declared NULL sentinel with real missing values.
    null_item = las.well.NULL
    null_value = null_item.value if null_item is not None else None
    if null_value is not None:
        null_value = float(null_value)
        for values in (depth, gamma, density):
            values[np.isclose(values, null_value)] = np.nan

    well_item = las.well.WELL
    well_id = str(well_item.value).strip() if well_item is not None else ""
    if not well_id:
        raise ValueError("LAS WELL header must contain a well identifier.")

    result = pd.DataFrame(
        {
            "well_id": well_id,
            "depth_m": depth,
            "gamma_api": gamma,
            "density_g_cm3": density,
        }
    )

    if result["depth_m"].isna().any():
        raise ValueError("LAS depth values must be numeric and non-missing.")

    return result.sort_values(KEYS).reset_index(drop=True)


def merge_inputs(las_df: pd.DataFrame, scada_df: pd.DataFrame) -> pd.DataFrame:
    """Join on well and depth; reject duplicate keys or incomplete coverage."""
    for name, frame in (("LAS", las_df), ("SCADA", scada_df)):
        missing_columns = set(KEYS) - set(frame.columns)
        if missing_columns:
            raise ValueError(
                f"{name} data is missing join columns: {sorted(missing_columns)}"
            )
        if frame[KEYS].isna().any().any():
            raise ValueError(f"{name} join keys cannot be missing.")
        if frame.duplicated(KEYS).any():
            examples = frame.loc[frame.duplicated(KEYS, keep=False), KEYS]
            raise ValueError(
                f"{name} data contains duplicate well_id/depth_m keys:\n"
                f"{examples.head()}"
            )

    merged = scada_df.merge(
        las_df,
        on=KEYS,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = merged.loc[merged["_merge"] != "both", KEYS + ["_merge"]]
    if not unmatched.empty:
        raise ValueError(
            "LAS and SCADA depth coverage does not match. "
            f"Unmatched rows:\n{unmatched.head()}"
        )

    return (
        merged.drop(columns="_merge")
        .sort_values(KEYS)
        .reset_index(drop=True)
    )


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create past-only features independently within each well."""
    required = {
        "well_id",
        "depth_m",
        "pressure_psi",
        "flow_m3_h",
        "temperature_c",
        "gamma_api",
        "density_g_cm3",
    }
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Input data is missing feature columns: {sorted(missing_columns)}"
        )

    result = df.sort_values(KEYS).reset_index(drop=True).copy()
    groups = result.groupby("well_id", sort=False)

    result["pressure_missing_flag"] = result["pressure_psi"].isna().astype("int8")
    result["flow_missing_flag"] = result["flow_m3_h"].isna().astype("int8")

    # Differences use the previous depth row; missing inputs remain missing.
    result["pressure_delta_psi"] = groups["pressure_psi"].diff()
    result["temperature_delta_c"] = groups["temperature_c"].diff()

    # Trailing window of up to three rows, population variance (ddof=0).
    result["pressure_var_3"] = groups["pressure_psi"].transform(
        lambda values: values.rolling(window=3, min_periods=1).var(ddof=0)
    )

    # Running sum of recorded flow-rate samples, not integrated volume.
    result["cumulative_sampled_flow"] = groups["flow_m3_h"].cumsum()

    # Avoid division by zero; missing inputs produce a missing ratio.
    density = result["density_g_cm3"].replace(0, np.nan)
    result["gamma_density_ratio"] = result["gamma_api"] / density

    return result


def write_quality_summary(
    scada_df: pd.DataFrame,
    las_df: pd.DataFrame,
    features_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Write input/output row counts and missing-value counts."""
    summary = {
        "scada_input_rows": len(scada_df),
        "las_input_rows": len(las_df),
        "output_rows": len(features_df),
    }

    for column in ("pressure_psi", "flow_m3_h", "temperature_c"):
        summary[f"missing_{column}"] = int(features_df[column].isna().sum())

    summary_df = pd.DataFrame(
        [{"metric": name, "value": value} for name, value in summary.items()]
    )
    summary_df.to_csv(output_path, index=False)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    scada_df = load_scada(DATA_DIR / "scada_synthetic.csv")
    las_df = load_las(DATA_DIR / "well_b_synthetic.las")

    merged_df = merge_inputs(las_df, scada_df)
    features_df = engineer_features(merged_df)

    features_df.to_csv(OUTPUT_DIR / "engineered_features.csv", index=False)
    write_quality_summary(
        scada_df,
        las_df,
        features_df,
        OUTPUT_DIR / "quality_summary.csv",
    )

    print(f"Wrote {OUTPUT_DIR / 'engineered_features.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'quality_summary.csv'}")


if __name__ == "__main__":
    main()