"""MRI pilot (402 participants): preprocess + embed (cached), then evaluate. Run with the MRI venv:
    .venv/Scripts/python scripts/run_mri_pilot.py [--prep-only]"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neurosymbolic import mri  # noqa: E402
from neurosymbolic.config import load_config  # noqa: E402

if __name__ == "__main__":
    cfg = load_config(); m = cfg["mri"]; t0 = time.time()
    tab = mri.scan_table(m["scans"], m["pilot_list"])
    print(f"linked {len(tab)} scans", flush=True)
    mri.skull_strip(tab, m["work"]); print(f"skull-strip done {time.time() - t0:.0f}s", flush=True)
    qc = mri.register_all(tab, m["work"]); print(f"registration done {time.time() - t0:.0f}s", flush=True)
    emb = mri.sfcn_embed(tab, m["work"], m["sfcn_weights"]); print(f"SFCN done {time.time() - t0:.0f}s", flush=True)
    if "--prep-only" not in sys.argv:
        from neurosymbolic.pilot import run
        print(json.dumps(run(cfg, tab, qc, emb), indent=2, default=float))
