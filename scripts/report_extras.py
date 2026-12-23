"""Descriptive numbers used in docs/framework_c_vs_b_report.tex that no other script saves (aggregates only, no IDs).
Usage: python scripts/report_extras.py -> outputs/metrics/report_extras.json"""
import json

import numpy as np
from compare_b_vs_c import C_ADJUST, ROOT, arms_for_fold  # also puts src/ on the path
from neurosymbolic.load import load_baseline, load_mci
from neurosymbolic.models import ALL, SEED, cv_folds
from neurosymbolic.rules import RULES, rule_flags
from scipy.special import logit

mci = load_mci()
y = mci.CONV24.astype(int).values
base = load_baseline()
excl = base[(base.DX == "MCI") & base.CONV24.isna()]

oof, weights = {}, []
for tr, te in cv_folds(y):
    dtr, dte = mci.iloc[tr], mci.iloc[te]
    res, w = arms_for_fold(dtr, dte, y[tr], SEED, len(mci))
    # C must equal intercept + w0 * neural logit + sum(w_i * rule_i) for every test participant
    b0 = logit(res[C_ADJUST]) - w[0] * logit(res["Neural LR"]) - rule_flags(dte, dtr).values @ w[1:]
    assert np.allclose(b0, b0[0]), "C is not an exact sum of its parts"
    weights.append([b0[0], *w])
    for k, v in res.items():
        oof.setdefault(k, np.zeros(len(y)))[te] = v

flags = rule_flags(mci, mci)  # descriptive: cut-offs from the whole sample
out = {
    "flow": {"participants": len(base), "mci": int((base.DX == "MCI").sum()), "excluded": len(excl),
             "excluded_no_follow_up": int(excl.last_fu.isna().sum()),
             "excluded_short_follow_up": int(excl.last_fu.notna().sum()), "analysed": len(mci)},
    "phase_counts": mci.PHASE.value_counts().to_dict(),
    "missing": {**mci[ALL].isna().sum().to_dict(), "any_of_15": int(mci[ALL].isna().any(axis=1).sum())},
    "characteristics": {name: {"n": int(m.sum()), "male_pct": 100 * mci.MALE[m].mean(),
                               "apoe4_carrier_pct": 100 * (mci.APOE4[m].dropna() >= 1).mean(),
                               **{c: [mci[c][m].mean(), mci[c][m].std()]
                                  for c in ["AGE", "EDUC", "MMSE", "CDRSB", "FAQ", "ADAS13", "MEM", "HIPPO_ICV"]}}
                        for name, m in [("stable", y == 0), ("converter", y == 1)]},
    "rules": {k: {"fired_n": int(flags[k].sum()), "conversion_fired": y[flags[k] == 1].mean(),
                  "conversion_not_fired": y[flags[k] == 0].mean()} for k in flags},
    "c_weights_by_fold": {k: [row[i] for row in weights] for i, k in enumerate(["intercept", "neural_logit", *RULES])},
    "achieved_specificity_at_80_threshold": {k: (p[y == 0] <= np.quantile(p[y == 0], 0.8)).mean() for k, p in oof.items()},
}
(ROOT / "outputs" / "metrics" / "report_extras.json").write_text(json.dumps(out, indent=2, default=float))
print(json.dumps(out, indent=1, default=float))
