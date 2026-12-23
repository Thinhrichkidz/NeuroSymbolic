"""Frozen-encoder arm for Framework B (and C): hippocampus/ICV is PREDICTED from the frozen SFCN embedding by a ridge
probe instead of read from FreeSurfer; the rules and the neural model then use the predicted concept.
Probe training pool = all pilot participants outside the test fold (402 incl. CN/dementia; no CONV24 label is used).
Training-row predictions are out-of-fold so the cut-offs see the same noise as test rows.
Control: same probe from age + sex only, to show what the image adds. Pilot only (402 scans, 134 MCI).
Usage: .venv or base python scripts/concept_probe_b_vs_c.py -> outputs/metrics/concept_probe_b_vs_c.json"""
import json

import numpy as np
import pandas as pd
from compare_b_vs_c import C_ADJUST, ROOT, arm_stats, arms_for_fold, paired_stats, print_stats, repeated_auc  # also puts src/ on the path
from neurosymbolic.load import load_baseline
from neurosymbolic.models import SEED, cv_folds
from neurosymbolic.rules import rule_flags
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import cohen_kappa_score, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SFCN = [f"SFCN_{i:02d}" for i in range(64)] + ["BRAIN_AGE"]
MEASURED, PROBE, CONTROL = "measured (FreeSurfer)", "SFCN probe", "age+sex control probe"
VARIANTS = {MEASURED: None, PROBE: SFCN, CONTROL: ["AGE", "MALE"]}  # hippocampus source -> probe inputs
B5, B4 = "B rules, 5 (score)", "B 4 rules, no hippocampus"
KEEP = [B5, "Neural LR", C_ADJUST, "C feature (LR + flags)"]
HIP = "Hippocampus/ICV low (bottom tertile)"


def predicted_hippo(pool, dtr, dte, cols, seed):
    """Fit the probe on pool; OOF predictions for training rows with a measured value, plain fit for the rest."""
    pool = pool[pool.HIPPO_ICV.notna()]
    probe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12)))
    oof = pd.Series(cross_val_predict(probe, pool[cols], pool.HIPPO_ICV, cv=KFold(5, shuffle=True, random_state=seed)),
                    index=pool.RID.values)
    m = probe.fit(pool[cols], pool.HIPPO_ICV)
    p_tr = pd.Series(m.predict(dtr[cols]), index=dtr.RID.values)
    p_tr.update(oof[oof.index.isin(p_tr.index)])
    return p_tr.values, m.predict(dte[cols])


def cv(allp, mci, y, seed):
    """Out-of-fold scores {"arm | hippocampus source": scores} and per-row concept quality of the SFCN probe."""
    names = [f"{k} | {v}" for v in VARIANTS for k in KEEP] + [B4]
    oof, quality = {k: np.zeros(len(y)) for k in names}, []
    for tr, te in cv_folds(y, seed):
        dtr, dte = mci.iloc[tr], mci.iloc[te]
        pool = allp[~allp.RID.isin(dte.RID)]
        for v, cols in VARIANTS.items():
            a, b = dtr.copy(), dte.copy()
            if cols:
                a["HIPPO_ICV"], b["HIPPO_ICV"] = predicted_hippo(pool, dtr, dte, cols, seed)
            if v == PROBE:
                quality.append(pd.DataFrame({"true": dte.HIPPO_ICV, "pred": b.HIPPO_ICV,
                                             "flag_true": dte.HIPPO_ICV <= dtr.HIPPO_ICV.quantile(1 / 3),
                                             "flag_pred": b.HIPPO_ICV <= a.HIPPO_ICV.quantile(1 / 3)}))
            res, _ = arms_for_fold(a, b, y[tr], seed, len(mci))
            for k in KEEP:
                oof[f"{k} | {v}"][te] = res[k]
        oof[B4][te] = rule_flags(dte, dtr).drop(columns=HIP).sum(axis=1).values
    return oof, pd.concat(quality).dropna(subset="true")


emb = pd.read_csv(ROOT / "data/interim/mri/sfcn_embeddings.csv")
pl = pd.read_csv(ROOT / "data/raw/adni/imaging/mri_pilot_list.csv").rename(columns={"Image ID": "image_id"})
allp = pl[["RID", "image_id"]].merge(emb, on="image_id", how="left").merge(load_baseline(), on="RID", how="left")
assert len(allp) == 402 and allp[SFCN + ["AGE", "MALE"]].notna().all().all(), "embedding/baseline link broken"
mci = allp[allp.CONV24.notna()].reset_index(drop=True)
y = mci.CONV24.astype(int).values
assert len(mci) == 134 and y.sum() == 50

rng = np.random.default_rng(SEED)
oof, q = cv(allp, mci, y, SEED)
arms = arm_stats(rng, y, oof)
pairs = {f"B5 {PROBE} - {MEASURED}": (f"{B5} | {PROBE}", f"{B5} | {MEASURED}"),
         f"B5 {PROBE} - {CONTROL}": (f"{B5} | {PROBE}", f"{B5} | {CONTROL}"),
         f"B5 {PROBE} - B4 no hippocampus": (f"{B5} | {PROBE}", B4),
         f"C {PROBE} - {MEASURED}": (f"{C_ADJUST} | {PROBE}", f"{C_ADJUST} | {MEASURED}"),
         f"C {PROBE} - {CONTROL}": (f"{C_ADJUST} | {PROBE}", f"{C_ADJUST} | {CONTROL}")}
r = {"n": len(y), "arms": arms, "paired": dict(zip(pairs, paired_stats(rng, y, oof, pairs.values()).values())),
     "concept_quality_sfcn_vs_freesurfer": {
         "n": len(q), "pearson_r": float(pearsonr(q.true, q.pred)[0]), "r2": float(r2_score(q.true, q.pred)),
         "bottom_tertile_flag_agreement": float((q.flag_true == q.flag_pred).mean()),
         "cohen_kappa": float(cohen_kappa_score(q.flag_true, q.flag_pred))},
     "repeated_cv_mean_auc": repeated_auc(y, lambda seed: cv(allp, mci, y, seed)[0])}
print_stats(f"probe pool {allp.HIPPO_ICV.notna().sum()}/402 with measured hippocampus; MCI test set {len(mci)}", r)
print(json.dumps(r["concept_quality_sfcn_vs_freesurfer"], indent=1))
(ROOT / "outputs/metrics/concept_probe_b_vs_c.json").write_text(json.dumps(r, indent=2))
