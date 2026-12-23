# Neuro-symbolic dementia prediction (ADNI proof of concept)

ADNI data is private (data use agreement): never commit it. `.gitignore` excludes `data/`, `*.csv`, scans and IDA XML.
Data paths are in `config/paths.yaml` (relative to the project root).

- `python scripts/run_pipeline.py`: 2,946-participant prototype (base env, `requirements.txt`) -> `outputs/metrics/results.json`
- `.venv/Scripts/python scripts/run_mri_pilot.py`: 402-scan MRI pilot (MRI venv, `requirements-mri.txt`) -> `mri_pilot_results.json`
- `bash scripts/rerun_all.sh`: everything above plus cross-phase checks, figures and `outputs/report/results_report.md`
- Framework B (rules decide) vs C (neural score adjusted by rules), Task 2; run after the pipeline, base env, not in `rerun_all.sh`:
  `python scripts/<name>.py` with `compare_b_vs_c`, `cross_phase_b_vs_c`, `explain_b_vs_c`, `concept_probe_b_vs_c`,
  `amyloid_b_vs_c` (also with argument `nocog`); `task2_nested_cv` holds the Task 2 model tuning; `review_checks_b_vs_c` holds the follow-up checks for `review_log.md`

Design: one row per participant at baseline (`bl`, else `sc`); folds split by participant; Task 2 label = dementia within
24 months (stable needs >= 22 months follow-up). Numbers in any write-up must come from `outputs/metrics/*.json`.
