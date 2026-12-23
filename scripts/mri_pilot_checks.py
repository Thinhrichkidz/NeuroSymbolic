"""MRI pilot follow-up checks: 1 = CN vs Dementia, 2 = AD-signature regions, 3 = GBM vs logistic regression.
    .venv/Scripts/python scripts/mri_pilot_checks.py 1|2|3   (make_report.py includes the printed output)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neurosymbolic import mri  # noqa: E402
from neurosymbolic.config import load_config  # noqa: E402
from neurosymbolic.evaluate import bacc, macro_auc  # noqa: E402
from neurosymbolic.models import GBM, SEED, cv_folds, cv_proba, lr  # noqa: E402
from neurosymbolic.pilot import DEM, FS, T2_TAB, TAB, boot42, load_pilot  # noqa: E402

MODELS = {"GBM": GBM(random_state=SEED), "LR": lr()}


def report(title, d, y, arms, models=("GBM",)):
    auc = macro_auc if len(np.unique(y)) > 2 else (lambda yy, pp: roc_auc_score(yy, pp[:, 1]))
    print(f"\n== {title} (n={len(y)}, classes {np.bincount(y).tolist()})", flush=True)
    for name, cols in arms.items():
        for mn in models:
            p = cv_proba(d[cols], y, cv_folds(y), MODELS[mn])
            b, a = boot42(y, p, bacc)["ci95"], boot42(y, p, auc)["ci95"]
            print(f"  {name:34s} {mn:3s} bacc {bacc(y, p):.3f} [{b[0]:.3f}, {b[1]:.3f}]"
                  f"  AUC {auc(y, p):.3f} [{a[0]:.3f}, {a[1]:.3f}]", flush=True)


cfg = load_config()
emb = pd.read_csv(cfg["mri"]["work"] / "sfcn_embeddings.csv", dtype={"image_id": str})
d, SFCN, FSR = load_pilot(cfg, mri.scan_table(cfg["mri"]["scans"], cfg["mri"]["pilot_list"]), emb)
# A-priori AD signature (Jack et al. 2015 cortical signature: entorhinal, inferior/middle temporal, fusiform thickness)
# + medial temporal volumes + ventricles; left and right combined.
for a in ["entorhinal", "inferiortemporal", "middletemporal", "fusiform", "parahippocampal"]:
    d[f"SIG_{a}"] = (d[f"FSR_lh_{a}_thickness"] + d[f"FSR_rh_{a}_thickness"]) / 2
for a in ["Hippocampus", "Amygdala", "Lateral_Ventricle", "Inf_Lat_Vent"]:
    d[f"SIG_{a}"] = d[f"FSR_Left_{a}"] + d[f"FSR_Right_{a}"]
SIG = [k for k in d.columns if k.startswith("SIG_")]
assert len(SIG) == 9 and len(FSR) == 192

y1 = d.DIAGNOSIS.values - 1
cd = d[d.DIAGNOSIS != 2].reset_index(drop=True)
y_cd = (cd.DIAGNOSIS.values == 3).astype(int)
which = sys.argv[1]
if which == "1":
    report("CHECK 1: CN vs Dementia only", cd, y_cd,
           {"fs_regional_only": FSR, "fs_volumes_only (2)": FS, "mri_only_sfcn": SFCN, "tabular_only": TAB})
elif which == "2":
    report("CHECK 2a: 3-class, AD-signature vs all regions", d, y1,
           {"ad_signature_only (9)": SIG, "fs_regional_only (192)": FSR, "fs_volumes_only (2)": FS,
            "demog_apoe + ad_signature": DEM + SIG, "tabular + ad_signature": TAB + SIG, "tabular_only": TAB})
    report("CHECK 2b: CN vs Dementia, AD-signature", cd, y_cd,
           {"ad_signature_only (9)": SIG, "fs_regional_only (192)": FSR})
elif which == "3":
    report("CHECK 3a: 3-class, GBM vs logistic regression", d, y1,
           {"ad_signature_only (9)": SIG, "fs_regional_only (192)": FSR, "tabular_only": TAB,
            "tabular + ad_signature": TAB + SIG, "demog_apoe + ad_signature": DEM + SIG}, MODELS)
    m = d[d.CONV24.notna()].reset_index(drop=True)
    report("CHECK 3b: Task 2 MCI->dementia, GBM vs logistic regression", m, m.CONV24.astype(int).values,
           {"tabular_only": T2_TAB, "ad_signature_only (9)": SIG, "tabular + ad_signature": T2_TAB + SIG,
            "tabular + fs_regional (192)": T2_TAB + FSR, "tabular + sfcn": T2_TAB + SFCN}, MODELS)
