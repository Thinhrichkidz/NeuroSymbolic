"""Does an amyloid rule help? Framework B and C on the MCI who have an amyloid PET reading near baseline.
Amyloid status = ADNI's own PHC_AMYLOID_STATUS (ADSP_PHC_PET_Amyloid_Simple), scan nearest baseline within +-180 days.
The positivity threshold is ADNI's; its definition is NOT verified here and needs a citation before publication.
B5 = the 5 existing rules, B6 = B5 + "amyloid positive". C adds the amyloid rule to the neural logit WITHOUT giving the
neural model amyloid ("C6 rule only"); "Neural+A" gives the neural model amyloid as a feature (upper reference).
Also checks selection: how the PET subset differs from MCI without PET. Same 5-fold participant CV as compare_b_vs_c.py.
Usage: python scripts/amyloid_b_vs_c.py -> outputs/metrics/amyloid_b_vs_c.json"""
import json
import sys

import numpy as np
import pandas as pd
import pyreadr
from compare_b_vs_c import ROOT, adjust, arm_stats, paired_stats, print_stats, repeated_auc  # also puts src/ on the path
from neurosymbolic.evaluate import boot
from neurosymbolic.load import load_mci
from neurosymbolic.models import ALL, SEED, cv_folds, lr
from neurosymbolic.rules import rule_flags
from sklearn.metrics import roc_auc_score

# Mode "all": all features and all 5 rules (first run). Mode "nocog": neural model and rules without any cognitive or
# functional test (no MMSE/CDR/FAQ/ADAS/composites), so amyloid is not competing with cognition.
MODE = sys.argv[1] if __name__ == "__main__" and len(sys.argv) > 1 else "all"
assert MODE in ("all", "nocog"), MODE
NOCOG = ["AGE", "MALE", "EDUC", "APOE4", "HIPPO_ICV", "VENT_ICV"]
FEATS = ALL if MODE == "all" else NOCOG
KEEP_RULES = None if MODE == "all" else ["APOE4>=1", "Hippocampus/ICV low (bottom tertile)"]
PAIRS = [("B + amyloid rule", "B base rules"), ("C + amyloid rule only", "C base (neural + base rules)"),
         ("C + amyloid rule only", "Neural"), ("Neural+A (amyloid feature)", "Neural"),
         ("C + amyloid rule + A in neural", "Neural+A (amyloid feature)"), ("B + amyloid rule", "Neural"),
         ("C + amyloid rule only", "Neural+A (amyloid feature)")]


def fold(tr, te, ytr, seed):
    ftr, fte = rule_flags(tr, tr), rule_flags(te, tr)
    if KEEP_RULES:
        ftr, fte = ftr[KEEP_RULES], fte[KEEP_RULES]
    f6tr, f6te = ftr.assign(A=(tr.AMY == 1).astype(float)), fte.assign(A=(te.AMY == 1).astype(float))
    A = FEATS + ["AMY"]
    return {"B base rules": fte.sum(1).values, "B + amyloid rule": f6te.sum(1).values,
            "Amyloid alone": (te.AMY == 1).astype(float).values,
            "Neural": lr().fit(tr[FEATS], ytr).predict_proba(te[FEATS])[:, 1],
            "Neural+A (amyloid feature)": lr().fit(tr[A], ytr).predict_proba(te[A])[:, 1],
            "C base (neural + base rules)": adjust(FEATS, tr, te, ytr, ftr, fte, seed)[0],
            "C + amyloid rule only": adjust(FEATS, tr, te, ytr, f6tr, f6te, seed)[0],
            "C + amyloid rule + A in neural": adjust(A, tr, te, ytr, f6tr, f6te, seed)[0]}


def cv(d, y, seed):
    oof = {}
    for tr, te in cv_folds(y, seed):
        for k, v in fold(d.iloc[tr], d.iloc[te], y[tr], seed).items():
            oof.setdefault(k, np.zeros(len(y)))[te] = v
    return oof


def load(max_gap=180):
    """The 940 MCI with AMY = amyloid status (0/1, NaN = no usable PET near baseline) and gap = days to the scan.
    Scans from 180 days before to max_gap days after baseline; max_gap=0 keeps only scans available at baseline."""
    mci = load_mci()
    mci["BL_DATE"] = pd.to_datetime(mci.BL_DATE)
    a = list(pyreadr.read_r(ROOT / "data/raw/adni/merged/ADNIMERGE2/data/ADSP_PHC_PET_Amyloid_Simple.rda").values())[0]
    a = a[["RID", "PHC_SCANDATE", "PHC_AMYLOID_STATUS"]].dropna()
    a["PHC_SCANDATE"] = pd.to_datetime(a.PHC_SCANDATE, errors="coerce")
    j = mci[["RID", "BL_DATE"]].merge(a, on="RID")
    j["gap"] = (j.PHC_SCANDATE - j.BL_DATE).dt.days
    j = j[j.gap.between(-180, max_gap)].sort_values("gap", key=abs).drop_duplicates("RID")
    j = j[j.PHC_AMYLOID_STATUS.isin([0, 1])]  # code 9 = not interpretable, dropped
    return mci.merge(j[["RID", "PHC_AMYLOID_STATUS", "gap"]], on="RID", how="left").rename(columns={"PHC_AMYLOID_STATUS": "AMY"})


if __name__ == "__main__":
    mci = load()
    has = mci.AMY.notna()
    d, y = mci[has].reset_index(drop=True), mci[has].CONV24.astype(int).values
    assert set(d.AMY) <= {0.0, 1.0} and len(np.unique(y)) == 2
    res = {"n": len(d), "converters": int(y.sum()), "amyloid_pos": int((d.AMY == 1).sum()),
           "conv_rate_pos": float(y[d.AMY.values == 1].mean()), "conv_rate_neg": float(y[d.AMY.values == 0].mean()),
           "scan_gap_days_max_abs": int(d.gap.abs().max())}
    # selection: PET subset vs MCI without PET (standardised mean difference on the model features)
    no = mci[~has]
    smd = {c: float((d[c].mean() - no[c].mean()) / np.sqrt((d[c].var() + no[c].var()) / 2)) for c in ALL}
    res["selection"] = {"n_with_pet": len(d), "n_without_pet": len(no), "conv_rate_with": float(y.mean()),
                        "conv_rate_without": float(no.CONV24.mean()),
                        "phase_with": d.PHASE.value_counts().to_dict(), "phase_without": no.PHASE.value_counts().to_dict(),
                        "smd_with_minus_without": {k: round(v, 2) for k, v in sorted(smd.items(), key=lambda kv: -abs(kv[1]))}}
    rng = np.random.default_rng(SEED)
    oof = cv(d, y, SEED)
    res["arms"] = arm_stats(rng, y, oof)
    res["paired"] = paired_stats(rng, y, oof, PAIRS)
    pos = d.AMY.values == 1  # subgroup AUC from the same out-of-fold predictions (A-: very few converters, unstable)
    res["subgroup_auc_amyloid_pos"] = {k: boot(rng, y[pos], p[pos], roc_auc_score) for k, p in oof.items() if k != "Amyloid alone"}
    res["subgroup_amyloid_neg_n_conv"] = [int((~pos).sum()), int(y[~pos].sum())]
    res["repeated_cv_mean_auc"] = repeated_auc(y, lambda seed: cv(d, y, seed))
    res["mode"], res["neural_features"], res["base_rules"] = MODE, FEATS, KEEP_RULES or "all 5"
    s = res["selection"]
    print(f"selection: conv rate with PET {s['conv_rate_with']:.3f} vs without {s['conv_rate_without']:.3f}; "
          f"phases with {s['phase_with']} without {s['phase_without']}")
    print("largest SMDs (with-PET minus without):", dict(list(s["smd_with_minus_without"].items())[:6]))
    print_stats(f"n={res['n']} conv={res['converters']} A+={res['amyloid_pos']} "
                f"conv A+ {res['conv_rate_pos']:.2f} A- {res['conv_rate_neg']:.2f}", res)
    print("A+ subgroup AUC:", {k: round(v["mean"], 3) for k, v in res["subgroup_auc_amyloid_pos"].items()})
    (ROOT / f"outputs/metrics/amyloid_b_vs_c{'' if MODE == 'all' else '_nocog'}.json").write_text(json.dumps(res, indent=2, default=float))
