"""Overfit-vs-shift check: rerun the cross-phase Task 1 with shallower, regularised GBMs.

Writes ONLY outputs/metrics/cross_phase_reg_results.json. Configs are fixed in advance (not picked on the test phase).
Run: python scripts/run_cross_phase_reg.py
"""
import json

import run_cross_phase as cp  # also puts src/ on the path
from neurosymbolic.evaluate import bacc, macro_auc
from neurosymbolic.load import load_baseline
from neurosymbolic.models import GBM, NO_CDR_MMSE, SEED, cv_folds, cv_proba

KEEP = ("n", "ml_balanced_acc", "ml_macro_auc", "rule_balanced_acc")  # no per-class counts or flag detail in the output
CONFIGS = {
    "default": {},
    "moderate": dict(max_depth=3, min_samples_leaf=40, learning_rate=0.05, max_iter=200, l2_regularization=1.0),
    "strong": dict(max_depth=2, min_samples_leaf=80, learning_rate=0.05, max_iter=150, l2_regularization=5.0),
}


def cv_in_group(df, phases, params):
    """5-fold stratified CV inside one group of phases: the 'no shift' reference."""
    d = df[df.PHASE.isin(phases)].reset_index(drop=True)
    y = d.DIAGNOSIS.values - 1
    p = cv_proba(d[NO_CDR_MMSE], y, cv_folds(y), GBM(random_state=SEED, **params))
    return [float(bacc(y, p)), float(macro_auc(y, p))]


if __name__ == "__main__":
    df = load_baseline()
    scen = {"train_ADNI1": (["ADNI1"], {"ADNI2": ["ADNI2"], "ADNI3": ["ADNI3"], "ADNI4": ["ADNI4"]}),
            "train_ADNI1_GO_2": (["ADNI1", "ADNIGO", "ADNI2"], {"ADNI3": ["ADNI3"], "ADNI4": ["ADNI4"]}),
            "train_ADNI1_GO_2_3": (["ADNI1", "ADNIGO", "ADNI2", "ADNI3"], {"ADNI4": ["ADNI4"]})}
    res = {"note": "values [point, ci95_low, ci95_high]; cv_* = 5-fold CV [bacc, macro_auc] inside the group (no phase shift)"}
    for cname, params in CONFIGS.items():
        r = {name: {k: {a: v[a] for a in KEEP} if isinstance(v, dict) else v
                    for k, v in cp.task1(df, train, tests, **params).items()} for name, (train, tests) in scen.items()}
        r["cv_pooled_all_phases"] = cv_in_group(df, list(df.PHASE.unique()), params)
        r["cv_within_ADNI4"] = cv_in_group(df, ["ADNI4"], params)
        res[cname] = {"params": params, **r}
    cp.OUT.with_name("cross_phase_reg_results.json").write_text(json.dumps(res, indent=2))
    print("done")
