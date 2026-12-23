"""Cross-phase check: train on earlier ADNI phases, test on later ones (baseline phase per participant).

Read-only on existing data/outputs. Writes ONLY outputs/metrics/cross_phase_results.json (new file).
Does not call pipeline.run / build_baseline, so results.json, the merged CSV and the predictions are untouched.
Run: python scripts/run_cross_phase.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from neurosymbolic.evaluate import bacc, boot, macro_auc, one_hot, rule_vs_ml  # noqa: E402
from neurosymbolic.load import load_baseline  # noqa: E402
from neurosymbolic.models import ALL, GBM, NO_CDR_MMSE, SEED  # noqa: E402
from neurosymbolic.rules import rule_dx, rule_flags  # noqa: E402

OUT = ROOT / "outputs" / "metrics" / "cross_phase_results.json"
rng = np.random.default_rng(SEED)


def with_ci(y, p, metric):
    """[point, ci95 low, ci95 high]; bootstrap over test participants (test sampling only, not training variance)."""
    return [float(metric(y, p)), *boot(rng, y, p, metric)["ci95"]]


def t1_metrics(te, p, y):
    """Task 1 on one test group. Classes missing from the group (e.g. ADNI GO has no dementia) -> skip bacc/AUC."""
    r = {"n": int(len(te)), "dx_counts": te.DX.value_counts().to_dict()}
    ml = p.argmax(1)
    rule, flag, stats = rule_vs_ml(rule_dx(te)[0], ml, y)
    r["ml_agreement_with_rule_rate"] = 1 - stats["disagreement_rate"]
    r["flagged"] = stats["disagreements"]
    if flag.any():
        r.update({k: stats[k] for k in ("rule_correct_when_flagged", "ml_correct_when_flagged")})
    if len(np.unique(y)) == 3:
        r["ml_balanced_acc"] = with_ci(y, p, bacc)
        r["ml_macro_auc"] = with_ci(y, p, macro_auc)
        r["rule_balanced_acc"] = with_ci(y, one_hot(rule), bacc)
    else:
        r["note"] = "class missing in test group: balanced acc/AUC undefined; overall accuracy only"
        r["ml_accuracy"] = float((ml == y).mean())
        r["rule_accuracy"] = float((rule == y).mean())
    return r


def task1(df, train_phases, test_groups, **params):
    """GBM(**params) trained on train_phases, tested on each group."""
    tr = df[df.PHASE.isin(train_phases)]
    m = GBM(random_state=SEED, **params).fit(tr[NO_CDR_MMSE], tr.DIAGNOSIS.values - 1)  # CDR/MMSE/CDRSB excluded, as in the prototype
    out = {"train_phases": train_phases, "n_train": int(len(tr)),
           "train_balanced_acc": float(balanced_accuracy_score(tr.DIAGNOSIS.values - 1, m.predict(tr[NO_CDR_MMSE])))}  # overfit check
    for name, phases in test_groups.items():
        te = df[df.PHASE.isin(phases)]
        out[name] = t1_metrics(te, m.predict_proba(te[NO_CDR_MMSE]), te.DIAGNOSIS.values - 1)
    return out


def task2(df, train_phases, test_groups):
    t2 = df[df.CONV24.notna()]
    tr = t2[t2.PHASE.isin(train_phases)]
    ytr = tr.CONV24.astype(int).values
    m = GBM(random_state=SEED).fit(tr[ALL], ytr)
    out = {"train_phases": train_phases, "n_train": int(len(tr)), "converters_train": int(ytr.sum())}
    for name, phases in test_groups.items():
        te = t2[t2.PHASE.isin(phases)]
        y = te.CONV24.astype(int).values
        if len(np.unique(y)) < 2:
            out[name] = {"n": int(len(te)), "note": "one class only"}
            continue
        score = rule_flags(te, tr).sum(axis=1).values  # tertile cut-offs from the TRAINING phases only
        p = m.predict_proba(te[ALL])[:, 1]
        out[name] = {"n": int(len(te)), "converters": int(y.sum()),
                     "auc_rules_only": with_ci(y, score, roc_auc_score),
                     "auc_gbm": with_ci(y, p, roc_auc_score)}
    return out


if __name__ == "__main__":
    df = load_baseline()
    assert df.RID.is_unique and set(df.PHASE) == {"ADNI1", "ADNIGO", "ADNI2", "ADNI3", "ADNI4"}
    single = {"ADNIGO": ["ADNIGO"], "ADNI2": ["ADNI2"], "ADNI3": ["ADNI3"], "ADNI4": ["ADNI4"]}
    res = {"note": "values are [point, ci95_low, ci95_high]; phase = baseline phase; one row per participant",
           "task1_train_ADNI1": task1(df, ["ADNI1"], single),
           "task1_train_ADNI1_GO_2": task1(df, ["ADNI1", "ADNIGO", "ADNI2"], {"ADNI3": ["ADNI3"], "ADNI4": ["ADNI4"]}),
           # converters: ADNI3 14, ADNI4 15, GO 3 -> pool the later phases for Task 2
           "task2_train_ADNI1": task2(df, ["ADNI1"], {"ADNI2": ["ADNI2"], "GO_3_4_pooled": ["ADNIGO", "ADNI3", "ADNI4"]}),
           # added last so earlier bootstrap draws (global rng order) stay identical
           "task1_train_ADNI1_GO_2_3": task1(df, ["ADNI1", "ADNIGO", "ADNI2", "ADNI3"], {"ADNI4": ["ADNI4"]})}
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
