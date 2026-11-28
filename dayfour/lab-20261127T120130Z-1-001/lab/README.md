Week 11 Lab: Feature Engineering from LAS and SCADA-Style CSV
Lab summary
This project builds a small feature table by combining borehole measurements from a LAS file with nearby sensor readings from a SCADA-style CSV. The data is intentionally synthetic and aligned by well identifier and depth to make the exercise reproducible.

The goal is to practise safe data loading, schema checks, join validation, feature creation, missing-value reporting, and automated testing. The example is educational: it does not represent a real well, real industrial sensors, or a validated method for joining field data.
Project files
- feature_pipeline.py — loads and validates the inputs, joins them, creates features, and writes output files.
- data/scada_synthetic.csv — synthetic sensor readings.
- data/well_b_synthetic.las — synthetic well log.
- test_feature_pipeline.py — automated checks for the files, join, features, and duplicate-key handling.
- outputs/engineered_features.csv — depth-aligned records with engineered features.
- outputs/quality_summary.csv — input/output row counts and missing sensor counts.
Data and units
The LAS file contains:
- WELL — well identifier.
- DEPT — measured depth in metres.
- GR — gamma ray in API units.
- RHOB — bulk density in g/cm³.
- NULL — LAS missing-value sentinel, such as -999.25.
The SCADA-style CSV contains:
- well_id — well identifier.
- depth_m — depth in metres.
- pressure_psi — pressure in psi.
- flow_rate — recorded flow rate. The sample-rate unit is not specified.
- temperature_c — temperature in °C.
The well names and depths in these files are deliberately constructed to align. Do not treat this synthetic alignment as evidence that real LAS and SCADA data can be joined safely by depth alone.
Pipeline steps
1. Load SCADA data. The pipeline checks for required columns, converts sensor fields to numeric values, preserves blank readings as missing values, and sorts rows by well and depth.
2. Load LAS data. It reads the LAS file with lasio, checks the curve mnemonics, and converts the LAS null sentinel to missing values.
3. Validate and merge. The pipeline checks that each input has unique (well_id, depth_m) keys. It then performs a one-to-one join and reports an error if any input rows lack a match.
4. Create features. Rows are sorted by well and depth before calculating features independently within each well.
5. Save results. The pipeline writes the engineered table and a quality summary under outputs/.
Engineered features
- pressure_missing_flag — 1 when pressure is missing, otherwise 0.
- flow_missing_flag — 1 when flow rate is missing, otherwise 0.
- pressure_delta_psi — current pressure minus pressure at the previous depth. The first value in each well and values involving missing pressure remain missing.
- pressure_var_3 — population variance (ddof=0) over the current and up to two previous depth rows within the well. Missing pressures are not filled in.
- temperature_delta_c — current temperature minus temperature at the previous depth. The first value in each well and values involving missing temperature remain missing.
- cumulative_sampled_flow — running sum of the recorded flow-rate samples within a well. This is not a measured or physically integrated total volume. Calculating volume requires a known rate unit, sample timing, and an explicit integration method.
- gamma_density_ratio — gamma ray divided by bulk density. A zero or missing density produces a missing ratio.
Missing values, leakage, and limitations
The pipeline does not impute missing sensor readings. It preserves them, adds flags for missing pressure and flow, and leaves dependent calculations missing when their inputs are unavailable.

The rolling variance and changes use the current row and earlier rows only; they do not use future measurements. If the data is later used for prediction, define the prediction time and target horizon, then check that the target or any target-derived values do not leak into the features.

Real LAS and SCADA integrations may need additional checks for units, timestamps, depth references, sampling intervals, sensor calibration, and alignment quality. This exercise does not address those production concerns.