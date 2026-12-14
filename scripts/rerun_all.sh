set -e
cd "$(dirname "$0")/.."
L=outputs/logs
python scripts/run_pipeline.py > $L/01_prototype.log 2>&1
python scripts/run_cross_phase.py > $L/02_cross_phase.log 2>&1
python scripts/run_cross_phase_reg.py > $L/03_cross_phase_reg.log 2>&1
.venv/Scripts/python scripts/run_mri_pilot.py > $L/04_mri_pilot.log 2>&1
for k in 1 2 3; do .venv/Scripts/python scripts/mri_pilot_checks.py $k > $L/05_checks_$k.log 2>&1; done
python scripts/make_pilot_figures.py > $L/06_figures.log 2>&1
python scripts/make_report.py
echo ALL_DONE
