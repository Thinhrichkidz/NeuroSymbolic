"""Ad-hoc MRI pilot checks (2 Dec): 1 = CN vs Dementia, 2 = AD-signature regions, 3 = GBM vs logistic regression.
    .venv/Scripts/python scripts/mri_pilot_checks.py 1|2|3   (prints results; reuses pilot.py helpers, seed-42 folds)"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as GBM
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from neurosymbolic import mri
from neurosymbolic.config import load_config
from neurosymbolic.evaluate import bacc, macro_auc
from neurosymbolic.merge import build_baseline, fs_regions
from neurosymbolic.pilot import FS, TAB, DEM, T2_TAB, SEED, _boot

c = load_config(); tab = mri.scan_table(c["mri"]["scans"], c["mri"]["pilot_list"])
df = build_baseline(c["raw"]); emb = pd.read_csv(c["mri"]["work"] / "sfcn_embeddings.csv", dtype={"image_id": str})
d = tab[["RID", "image_id"]].merge(df, on="RID").merge(emb, on="image_id").merge(fs_regions(c["raw"], df[df.RID.isin(tab.RID)]), on="RID")
FSR = [k for k in d.columns if k.startswith("FSR_")]
SFCN = [k for k in emb.columns if k.startswith("SFCN_")] + ["BRAIN_AGE"]
# A-priori AD signature (Jack et al. 2015 cortical signature: entorhinal, inferior/middle temporal, fusiform thickness)
# + medial temporal volumes + ventricles; left and right combined.
lr2 = lambda a: d[f"FSR_lh_{a}_thickness"].add(d[f"FSR_rh_{a}_thickness"]) / 2
for a in ["entorhinal", "inferiortemporal", "middletemporal", "fusiform", "parahippocampal"]: d[f"SIG_{a}"] = lr2(a)
for a in ["Hippocampus", "Amygdala", "Lateral_Ventricle", "Inf_Lat_Vent"]: d[f"SIG_{a}"] = d[f"FSR_Left_{a}"] + d[f"FSR_Right_{a}"]
SIG = [k for k in d.columns if k.startswith("SIG_")]
assert len(SIG) == 9 and len(FSR) == 192

gbm = lambda: GBM(random_state=SEED)
lr = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))

def oof(X, y, folds, make):
    p = np.zeros((len(y), len(np.unique(y))))
    for tr, te in folds: p[te] = make().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])
    return p

def report(title, data, y, arms, models=(("GBM", gbm),)):
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(data, y))
    auc = macro_auc if len(np.unique(y)) > 2 else (lambda yy, pp: roc_auc_score(yy, pp[:, 1]))
    print(f"\n== {title} (n={len(y)}, classes {np.bincount(y).tolist()})", flush=True)
    for name, cols in arms.items():
        for mn, mk in models:
            p = oof(data[cols], y, folds, mk); b, a = _boot(y, p, bacc), _boot(y, p, auc)
            print(f"  {name:34s} {mn:3s} bacc {bacc(y, p):.3f} [{b['ci95'][0]:.3f}, {b['ci95'][1]:.3f}]  AUC {auc(y, p):.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}]", flush=True)

y1 = d.DIAGNOSIS.values - 1
which = sys.argv[1]
if which == "1":
    cd = d[d.DIAGNOSIS != 2].reset_index(drop=True)
    report("CHECK 1: CN vs Dementia only", cd, (cd.DIAGNOSIS.values == 3).astype(int),
           {"fs_regional_only": FSR, "fs_volumes_only (2)": FS, "mri_only_sfcn": SFCN, "tabular_only": TAB})
if which == "2":
    report("CHECK 2a: 3-class, AD-signature vs all regions", d, y1,
           {"ad_signature_only (9)": SIG, "fs_regional_only (192)": FSR, "fs_volumes_only (2)": FS,
            "demog_apoe + ad_signature": DEM + SIG, "tabular + ad_signature": TAB + SIG, "tabular_only": TAB})
    cd = d[d.DIAGNOSIS != 2].reset_index(drop=True)
    report("CHECK 2b: CN vs Dementia, AD-signature", cd, (cd.DIAGNOSIS.values == 3).astype(int),
           {"ad_signature_only (9)": SIG, "fs_regional_only (192)": FSR})
if which == "3":
    both = (("GBM", gbm), ("LR", lr))
    report("CHECK 3a: 3-class, GBM vs logistic regression", d, y1,
           {"ad_signature_only (9)": SIG, "fs_regional_only (192)": FSR, "tabular_only": TAB,
            "tabular + ad_signature": TAB + SIG, "demog_apoe + ad_signature": DEM + SIG}, both)
    m = d[d.CONV24.notna()].reset_index(drop=True)
    report("CHECK 3b: Task 2 MCI->dementia, GBM vs logistic regression", m, m.CONV24.astype(int).values,
           {"tabular_only": T2_TAB, "ad_signature_only (9)": SIG, "tabular + ad_signature": T2_TAB + SIG,
            "tabular + fs_regional (192)": T2_TAB + FSR, "tabular + sfcn": T2_TAB + SFCN}, both)
