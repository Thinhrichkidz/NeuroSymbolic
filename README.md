# Neuro-symbolic dementia prediction (ADNI proof of concept)

`python build_and_model.py` reads the ADNI CSVs in `download/ADNI_data_2026-11-25/raw/` (read-only; override with env `ADNI_RAW`)
and writes `processed/`: `adni_baseline_merged.csv`, `task1_predictions_with_rules.csv`,
`task2_mci_conversion_predictions.csv`, `results.json`. Numbers in any write-up must come from `results.json`.

Design: one row per participant at the `bl` diagnosis visit; features from the `bl` row, else `sc` (most tests are done at screening);
FreeSurfer scan within 180 days. Task 2 label: dementia within 24 months = 1; no dementia and >= 22 months follow-up = 0; else excluded.
Rule cut-offs that are tertiles (hippocampus, memory) are computed inside each training fold.
Data is private (ADNI data-use agreement): `.gitignore` excludes it.
