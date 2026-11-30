# Week 11 Class 5 Capstone — Student Submission

## 1. Environment and exact commands

This project was implemented using Python in a virtual environment.

**Dependencies**
- Python
- NumPy
- Pandas
- Scikit-learn
- lasio
- pytest

Install the dependencies from the repository root:

```bash
python -m pip install -r dayfive/requirements.txt
```

## 2. Data provenance

### General measurements

The general measurements dataset is derived from the public scikit-learn `load_breast_cancer` dataset, originally associated with the Wisconsin Diagnostic Breast Cancer dataset (UCI).

This exercise uses the first 180 source records and four numeric measurement columns:
- Mean radius
- Mean texture
- Mean perimeter
- Mean area

Diagnosis/outcome labels are excluded. The `sample_id`, `lab_site`, and `instrument` fields, as well as the site metadata, are synthetic. Some missing and implausible values were intentionally introduced for instructional purposes.

Source: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html

See `data/DATASET_CARD.md` for the full dataset description.

### Industrial data

The following files are fully synthetic:
- `well_log_SYNTHETIC.las`
- `scada_SYNTHETIC.csv`

They contain constructed well-log and SCADA-like readings for demonstrating data integration and feature engineering. They are not actual field or operational data.

## 3. Data-quality decisions

### General track

The original dataset contains 180 records.

The pipeline:
- Identifies missing values in the numeric measurement columns.
- Flags potential outliers using the Interquartile Range (IQR) method.
- Flags non-positive `mean_area` values as invalid.
- Excludes the one record with a non-positive `mean_area`.
- Retains missing values for treatment through the preprocessing pipeline.
- Checks whether laboratory site values match the synthetic metadata.
- Preserves a row-level quality report for auditing.

Potential outliers are flagged rather than automatically removed because an extreme measurement is not necessarily an invalid measurement.

Numeric missing values are handled using median imputation. Categorical missing values are handled using most-frequent-value imputation.

### Industrial track

The industrial dataset contains 18 SCADA records.

The pipeline:
- Identifies missing pressure readings.
- Flags repeated depth readings.
- Identifies SCADA depths without a matching LAS depth.
- Quarantines the one unmatched depth record from the industrial feature output.
- Preserves the quality report for all 18 original SCADA records.

Missing pressure values are flagged and retained as missing rather than silently replaced.

## 4. General track: feature engineering and preprocessing

The general track joins the measurement CSV with the synthetic site metadata using `lab_site`.

Two additional features are engineered:

1. `area_per_radius_sq` = `mean_area / mean_radius²`
2. `texture_perimeter_ratio` = `mean_texture / mean_perimeter`

Zero denominators are guarded against to avoid invalid calculations.

The retained records are split into:
- Training set: 143 records
- Testing set: 36 records

The split uses an 80/20 ratio and `random_state=42` for reproducibility.

A Scikit-learn preprocessing pipeline is used:
- Numeric columns: median imputation followed by standard scaling.
- Categorical columns: most-frequent imputation followed by one-hot encoding.

The preprocessing transformations are fitted on the training data only. The fitted transformations are then applied to the test data to prevent data leakage.

The pipeline checks that the training and testing feature columns match and that the processed outputs contain no missing values.

## 5. Industrial track: LAS and SCADA integration

The LAS file is read using `lasio`, while the SCADA CSV is read using Pandas.

The datasets are joined using:
- SCADA `depth_m`
- LAS `DEPT`

The join is performed as a left join from the SCADA records to the LAS depth measurements. Unmatched SCADA depths are identified and quarantined from the final industrial feature dataset.

### Unit conversions

Pressure is converted from psi to kPa:

`pressure_kpa = pressure_psi × 6.89476`

Temperature is converted from Fahrenheit to Celsius:

`temperature_c = (temperature_f - 32) × 5 / 9`

The temperature difference is calculated as:

`temperature_difference_c = temperature_c - TEMP`

### Additional engineered features

- `rolling_pressure_variance`: three-record rolling sample variance of pressure, using a minimum of two observations.
- `cumulative_sampled_flow`: cumulative sum of sampled `flow_bpd` readings.

The cumulative sampled flow is not actual produced volume because calculating actual volume requires integrating flow over time.

## 6. Outputs

The pipeline generates six required output files in `dayfive/outputs/`:

| Output | Description |
|---|---|
| `general_train_features.csv` | Processed training features |
| `general_test_features.csv` | Processed testing features |
| `general_quality_report.csv` | General data-quality audit |
| `general_feature_schema.json` | Feature schema, provenance and processing information |
| `industrial_features.csv` | Matched and engineered industrial features |
| `industrial_quality_report.csv` | Industrial data-quality and quarantine report |

## 7. How to reproduce and test

Run the following commands from the repository root.

### Run both pipelines

```bash
python - <<'PY'
from pathlib import Path
from dayfive.feature_pipeline import run_general, run_industrial

base = Path("dayfive")
data = base / "data"
output = base / "outputs"
output.mkdir(exist_ok=True)

run_general(
    data / "general_measurements_PUBLIC_DERIVED.csv",
    data / "site_metadata_SYNTHETIC.json",
    output
)

run_industrial(
    data / "well_log_SYNTHETIC.las",
    data / "scada_SYNTHETIC.csv",
    output
)
PY
```

### Run automated tests

```bash
python -m pytest -q dayfive/test_student_starter.py
```

The test suite contains four tests covering output generation, train/test splitting, quality flags, LAS/SCADA matching, unit conversions and engineered calculations.

Latest test result: **4 passed**.

## 8. Limitations and next improvements

- The general dataset is a small public-derived instructional sample and is not intended for clinical use.
- The industrial datasets are synthetic and do not represent actual oilfield operating conditions.
- IQR outlier flags identify candidates and do not establish that a measurement is erroneous.
- The cumulative sampled flow feature is not a time-integrated production volume.
- Further improvements could include more extensive validation, configurable quality thresholds, additional automated tests and visualization of quality trends.

## 9. AI assistance disclosure

AI assistance was used for learning support, understanding assessment requirements, implementation guidance, debugging and reviewing parts of the Python pipeline and automated tests.

The submitted code and outputs were reviewed and tested by the student. The student is responsible for understanding and explaining the implementation and its decisions.

## 10. GitHub Pull Request

Pull Request: [Add your GitHub Pull Request link after creating it]
