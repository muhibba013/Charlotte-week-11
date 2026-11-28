# Week 11 – Class 2: Outlier Detection and Treatment

## Overview
This project focuses on identifying, analysing and documenting unusual observations in datasets using statistical methods and domain validation.

The assessed exercise uses a public-derived wine chemistry dataset based on the UCI Wine dataset, modified for educational purposes with instructor-inserted anomalies.

The project demonstrates why statistical outliers should be flagged for investigation rather than automatically deleted.

## Project Files

| File | Description |
|---|---|
| `homework.py` | Homework implementation of the wine data outlier audit. |
| `outlier_audit.py` | Main script for detecting statistical outliers and invalid values, generating review flags, and saving audit results. |
| `test_homework.py` | Unit tests for the audit function. |
| `wine_sample.csv` | Wine chemistry dataset used for the audit. |
| `retail_outliers_SYNTHETIC.csv` | Synthetic retail dataset used in the teaching exercises. |
| `Week11_Class2_Detailed_Interactive_Notebook.ipynb` | Interactive teaching notebook. |
| `retained_flagged.csv` | Records retained with statistical and validation flags. |
| `quarantined_records.csv` | Records that violate the specified domain rules. |
| `quality_summary.csv` | Summary of outlier flags and record counts. |

## Tools and Technologies
- Python
- Pandas
- Jupyter Notebook
- Unittest

## Installation

Install Pandas:

```bash
python -m pip install pandas
```

## How to Run

From the repository root directory:

```bash
python daytwo/outlier_audit.py
```

The script generates three output files inside the `daytwo/` folder:

1. `retained_flagged.csv`
2. `quarantined_records.csv`
3. `quality_summary.csv`

## Outlier Detection Methods

**1. Z-score**

Measures how far a value is from the mean in standard deviations.

- Population standard deviation (`ddof=0`) is used.
- Values with an absolute Z-score greater than 3 are flagged.

**2. Interquartile Range (IQR)**

Uses the first quartile (Q1), third quartile (Q3), and interquartile range to identify unusual values.

- IQR = Q3 − Q1
- Lower fence = Q1 − 1.5 × IQR
- Upper fence = Q3 + 1.5 × IQR

## Validation and Decision Policy

Statistical outliers are not automatically removed because unusual values may represent genuine observations.

The audit applies explicit domain rules:

- Missing or negative malic acid values are invalid.
- Proline values less than or equal to zero are invalid.
- Missing proline values are flagged for review.
- Statistical outliers are retained unless they also violate a domain validity rule.

Original observations are preserved to support traceability and auditability.

## Results

The audit processed 178 wine records.

| Measurement | Z-score flags | IQR flags |
|---|---:|---:|
| Malic acid | 1 | 4 |
| Proline | 1 | 1 |

Overall results:
- Total input records: 178
- Retained records: 177
- Quarantined records: 1

The quarantined record, WINE-013, contained a negative proline value of -45.0.

## Testing

Run the unit tests from the repository root:

```bash
python -m unittest discover -s daytwo -p "test_*.py" -v
```

Four tests currently verify:
- Invalid proline values are quarantined.
- Missing required columns raise an error.
- Original observations are preserved.
- Statistical outliers can be retained and flagged.

## Limitations

- Z-score and IQR methods are screening techniques, not proof of invalid data.
- Statistical thresholds may behave differently with skewed distributions and small samples.
- Domain validation rules depend on the context of the dataset.
- Further investigation may be required before correcting or removing unusual records.
