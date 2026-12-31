# F1 Driver Fingerprint & Telemetry Anomaly Detector

**Live 3D Interactive App:** [https://anand0295.github.io/F1-Driver-Fingerprint-Anomaly-Detector/](https://anand0295.github.io/F1-Driver-Fingerprint-Anomaly-Detector/)  
**Unified 8-Tab Pit-Wall HQ Portal:** [https://anand0295.github.io/F1-Race-Engineering-Command-Centre/](https://anand0295.github.io/F1-Race-Engineering-Command-Centre/)

## About Dataset

This dataset contains real Formula 1 race telemetry across 28 Grand Prix events from the 2025 Formula 1 season sourced from `TracingInsights-Archive/2025`. Each row records a driver's lap time, sector splits (`s1`, `s2`, `s3`), tyre compound, tyre age, and stint.

Using this real telemetry, the project trains an `IsolationForest` anomaly detector to flag abnormal laps (safety cars, pit in/out, sensor drops) and compares `LogisticRegression`, `RandomForestClassifier`, and `XGBClassifier` to fingerprint driver pace signatures.

## Dataset Features

- **race:** Grand Prix event name.
- **driver:** Three-letter driver abbreviation (`VER`, `NOR`, `LEC`, `HAM`, `PIA`, `RUS`, `ALO`, `ANT`, `SAI`, `ALB`).
- **lap:** Lap number in the race.
- **lap_time:** Total lap time in seconds.
- **compound:** Tyre compound (`SOFT`, `MEDIUM`, `HARD`, `INTERMEDIATE`).
- **stint:** Stint number.
- **s1, s2, s3:** Sector 1, Sector 2, and Sector 3 times in seconds.
- **life:** Tyre age in laps.
- **pos:** Track position.

## Potential Applications

- Detecting anomalous race laps and telemetry sensor dropouts using `IsolationForest`.
- Fingerprinting driver sector-pace signatures across compounds and stints.
- Supporting race engineering and aerospace-style telemetry health monitoring.

## Learning Objectives

- Clean and validate multi-event F1 timing data.
- Combine unsupervised `IsolationForest` anomaly detection with supervised `ColumnTransformer` + `Pipeline` classification.
- Deploy an interactive Streamlit telemetry dashboard and static GitHub Pages summary.

## Dataset Characteristics

- **Rows:** 13,491 real race laps across 28 Grand Prix events
- **Format:** CSV (`data/f1_telemetry_raw.csv` and `cleaned_f1_telemetry.csv`)
- **Domain:** Motorsport & Aerospace Telemetry Anomaly Detection

All data is sourced from real public Formula 1 timing archives.
