"""Audit wine chemistry readings for statistical outliers and invalid domains."""
from pathlib import Path
import pandas as pd

REQUIRED = ["sample_id", "alcohol", "malic_acid", "color_intensity", "proline", "target"]
MEASUREMENTS = ["malic_acid", "proline"]


def audit_data(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return retained, quarantine, and quality summary DataFrames.

    Original observation columns are copied without modifying their values.
    Statistical flags trigger review but never quarantine by themselves.
    """
    missing_columns = [column for column in REQUIRED if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Missing required column(s): {', '.join(missing_columns)}")

    audited = data.copy(deep=True)
    numeric = {
        column: pd.to_numeric(audited[column], errors="coerce")
        for column in MEASUREMENTS
    }

    for column in MEASUREMENTS:
        values = numeric[column]
        mean = values.mean()
        std = values.std(ddof=0)
        # A zero/undefined standard deviation has no meaningful Z-score.
        if pd.isna(std) or std == 0:
            z_flags = pd.Series(False, index=audited.index)
        else:
            z_flags = ((values - mean) / std).abs() > 3

        # Series.quantile uses Pandas defaults (25th and 75th percentiles here).
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr):
            iqr_flags = pd.Series(False, index=audited.index)
        else:
            iqr_flags = (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)

        audited[f"{column}_z_outlier"] = z_flags.fillna(False).astype(bool)
        audited[f"{column}_iqr_outlier"] = iqr_flags.fillna(False).astype(bool)

    # These are the assignment's explicit instructional rules.
    audited["malic_acid_invalid"] = numeric["malic_acid"].isna() | (numeric["malic_acid"] < 0)
    audited["proline_invalid"] = numeric["proline"].notna() & (numeric["proline"] <= 0)
    # Missing proline is visible and requires review, but is not quarantined by
    # the stated proline rule (which only declares values <= 0 invalid).
    audited["proline_missing"] = numeric["proline"].isna()

    statistical_flags = [
        f"{column}_{method}_outlier"
        for column in MEASUREMENTS
        for method in ("z", "iqr")
    ]
    validity_flags = ["malic_acid_invalid", "proline_invalid", "proline_missing"]
    audited["review_needed"] = audited[statistical_flags + validity_flags].any(axis=1)

    quarantine_mask = audited["malic_acid_invalid"] | audited["proline_invalid"]
    retained = audited.loc[~quarantine_mask].copy()
    quarantined = audited.loc[quarantine_mask].copy()

    summary = pd.DataFrame([
        {
            "measurement": column,
            "total_input": len(audited),
            "retained": len(retained),
            "quarantined": len(quarantined),
            "z_score_flags": int(audited[f"{column}_z_outlier"].sum()),
            "iqr_flags": int(audited[f"{column}_iqr_outlier"].sum()),
        }
        for column in MEASUREMENTS
    ])
    return {"retained": retained, "quarantine": quarantined, "summary": summary}


def main() -> None:
    folder = Path(__file__).resolve().parent
    input_path = folder / "wine_sample.csv"
    if not input_path.exists():
        raise SystemExit(f"Input file not found: {input_path}\nCheck that wine_sample.csv exists in the daytwo folder.")
    data = pd.read_csv(input_path)
    results = audit_data(data)
    results["retained"].to_csv(folder / "retained_flagged.csv", index=False)
    results["quarantine"].to_csv(folder / "quarantined_records.csv", index=False)
    results["summary"].to_csv(folder / "quality_summary.csv", index=False)
    print(f"Input rows: {len(data)}")
    print(f"Retained rows: {len(results['retained'])}")
    print(f"Quarantined rows: {len(results['quarantine'])}")
    print(results["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
