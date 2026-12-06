"""Overfit-vs-shift check: rerun the cross-phase Task 1 with shallower, regularised GBMs.

Reuses run_cross_phase.task1 by swapping its GBM class. Read-only on data/other outputs; writes ONLY
outputs/metrics/cross_phase_reg_results.json. Configs are fixed in advance (not picked on the test phase).
Run: python scripts/run_cross_phase_reg.py
"""
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as GBM
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_cross_phase as cp  # noqa: E402
from neurosymbolic.models import NO_CDR_MMSE, SEED  # noqa: E402

CONFIGS = {
    "default": {},
    "moderate": dict(max_depth=3, min_samples_leaf=40, learning_rate=0.05, max_iter=200, l2_regularization=1.0),
    "strong": dict(max_depth=2, min_samples_leaf=80, learning_rate=0.05, max_iter=150, l2_regularization=5.0),
}


def cv_in_group(df, phases, params):
    """5-fold stratified CV inside one group of phases: the 'no shift' reference."""
    d = df[df.PHASE.isin(phases)].reset_index(drop=True)
    y, p = d.DIAGNOSIS.values - 1, np.zeros((len(d), 3))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(d, y):
        p[te] = GBM(random_state=SEED, **params).fit(d.loc[tr, NO_CDR_MMSE], y[tr]).predict_proba(d.loc[te, NO_CDR_MMSE])
    return [float(balanced_accuracy_score(y, p.argmax(1))), float(roc_auc_score(y, p, multi_class="ovr"))]


if __name__ == "__main__":
    df = pd.read_csv(cp.ROOT / "data" / "processed" / "adni_baseline_merged.csv")
    scen = {"train_ADNI1": (["ADNI1"], {"ADNI2": ["ADNI2"], "ADNI3": ["ADNI3"], "ADNI4": ["ADNI4"]}),
            "train_ADNI1_GO_2": (["ADNI1", "ADNIGO", "ADNI2"], {"ADNI3": ["ADNI3"], "ADNI4": ["ADNI4"]}),
            "train_ADNI1_GO_2_3": (["ADNI1", "ADNIGO", "ADNI2", "ADNI3"], {"ADNI4": ["ADNI4"]})}
    res = {"note": "values [point, ci95_low, ci95_high]; cv_* = 5-fold CV [bacc, macro_auc] inside the group (no phase shift)"}
    for cname, params in CONFIGS.items():
        cp.GBM = partial(GBM, **params)  # task1 builds GBM(random_state=...) from this module-level name
        r = {s: cp.task1(df, tr, te) for s, (tr, te) in scen.items()}
        for k in r:  # keep the output short: drop per-class counts and flag detail
            for t in r[k]:
                if isinstance(r[k][t], dict):
                    r[k][t] = {a: b for a, b in r[k][t].items() if a in ("n", "ml_balanced_acc", "ml_macro_auc", "rule_balanced_acc")}
        r["cv_pooled_all_phases"] = cv_in_group(df, list(df.PHASE.unique()), params)
        r["cv_within_ADNI4"] = cv_in_group(df, ["ADNI4"], params)
        res[cname] = {"params": params, **r}
    cp.OUT.with_name("cross_phase_reg_results.json").write_text(json.dumps(res, indent=2))
    print("done")
