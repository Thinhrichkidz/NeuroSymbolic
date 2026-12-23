"""Framework B (rules decide) vs Framework C (neural score adjusted by rules) on Task 2, MCI -> dementia in 24 m.
B arms use only the concepts (the 5 rule features). C and the neural reference use all features.
Same participant-level 5-fold CV as models.run_task2. Run on the 940 MCI and on the 134-MCI pilot subset.
Usage: python scripts/compare_b_vs_c.py  -> outputs/metrics/b_vs_c_task2.json (no participant IDs written)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from neurosymbolic.evaluate import N_REP, boot, boot_diff, sens_at_spec80  # noqa: E402
from neurosymbolic.load import load_mci, pilot_subset  # noqa: E402
from neurosymbolic.models import ALL, GBM, SEED, T2_PARAMS, cv_folds, lr  # noqa: E402
from neurosymbolic.rules import RULES, conversion_by_score, rule_flags  # noqa: E402

CONCEPTS = ["APOE4", "HIPPO_ICV", "FAQ", "MEM", "MMSE"]  # the raw values behind the 5 rules
C_ADJUST = "C adjust (logit + rule weights)"
PAIRS = [(C_ADJUST, "B rules, 5 (score)"), (C_ADJUST, "Neural LR"), ("B rules, 5 (score)", "Neural LR"),
         ("B+ learned tree (depth 3)", "B rules, 5 (score)"), ("B weighted flags (LR)", "B rules, 5 (score)"),
         ("C feature (LR + flags)", "Neural LR")]
SCORE_ARMS = ("B rules, 5 (score)", "B rules, 4 no MMSE (score)")  # rule counts, not probabilities: no Brier score


def concept_tree(n, seed):
    """Shallow tree on the raw concepts; leaves hold at least 3% of the n participants."""
    return make_pipeline(SimpleImputer(strategy="median"),
                         DecisionTreeClassifier(max_depth=3, min_samples_leaf=max(10, round(0.03 * n)), random_state=seed))


def rate_by_score(s_tr, y_tr, s_te):
    """B risk probability = smoothed training conversion rate at each rule score (k=2 pseudo-counts)."""
    prior, out = y_tr.mean(), np.full(len(s_te), np.nan)
    for v in np.unique(s_te):
        m = s_tr == v
        out[s_te == v] = (y_tr[m].sum() + 2 * prior) / (m.sum() + 2)
    return out


def adjust(cols, tr, te, ytr, ftr, fte, seed):
    """C as the survey defines it: logit(neural) + sum w_i * rule_i, w fitted on inner out-of-fold neural logits.
    Returns (test probabilities, [neural weight, rule weights...])."""
    inner = cross_val_predict(lr(), tr[cols], ytr, method="decision_function", cv=cv_folds(ytr, 100 + seed))
    adj = LogisticRegression(C=1.0, max_iter=2000).fit(np.column_stack([inner, ftr]), ytr)
    neural = lr().fit(tr[cols], ytr).decision_function(te[cols])
    return adj.predict_proba(np.column_stack([neural, fte]))[:, 1], adj.coef_[0]


def arms_for_fold(tr, te, ytr, seed, n):
    """All B and C arms fitted on tr -> ({arm: test scores}, C-adjust weights). n sets the tree leaf size."""
    ftr, fte = rule_flags(tr, tr), rule_flags(te, tr)
    s5_tr, s5_te = ftr.sum(axis=1).values, fte.sum(axis=1).values
    out = {"B rules, 5 (score)": s5_te, "B rules, 5 (risk)": rate_by_score(s5_tr, ytr, s5_te),
           "B rules, 4 no MMSE (score)": fte.drop(columns="MMSE<=26").sum(axis=1).values}
    out["B weighted flags (LR)"] = lr(1.0).fit(ftr, ytr).predict_proba(fte)[:, 1]
    out["B+ learned tree (depth 3)"] = concept_tree(n, seed).fit(tr[CONCEPTS], ytr).predict_proba(te[CONCEPTS])[:, 1]
    # neural references
    out["Neural LR"] = lr().fit(tr[ALL], ytr).predict_proba(te[ALL])[:, 1]
    out["Neural GBM"] = GBM(random_state=seed, **T2_PARAMS).fit(tr[ALL], ytr).predict_proba(te[ALL])[:, 1]
    out["C feature (LR + flags)"] = lr().fit(pd.concat([tr[ALL], ftr.add_prefix("r_")], axis=1), ytr) \
        .predict_proba(pd.concat([te[ALL], fte.add_prefix("r_")], axis=1))[:, 1]
    out[C_ADJUST], coef = adjust(ALL, tr, te, ytr, ftr, fte, seed)
    return out, coef


def cv_arms(d, y, seed):
    """Out-of-fold scores per arm and the mean C-adjust weights."""
    oof, coefs = {}, []
    for tr, te in cv_folds(y, seed):
        res, coef = arms_for_fold(d.iloc[tr], d.iloc[te], y[tr], seed, len(d))
        coefs.append(coef)
        for k, v in res.items():
            oof.setdefault(k, np.zeros(len(d)))[te] = v
    return oof, np.mean(coefs, axis=0)


# ---- shared by the other *_b_vs_c.py scripts
def arm_stats(rng, y, oof):
    for k, p in oof.items():
        assert np.isfinite(p).all(), k
    return {k: {"auc": boot(rng, y, p, roc_auc_score), "sens_at_80_spec": sens_at_spec80(y, p)} for k, p in oof.items()}


def paired_stats(rng, y, oof, pairs):
    return {f"{a} - {b}": boot_diff(rng, y, oof[a], oof[b], roc_auc_score) for a, b in pairs}


def repeated_auc(y, oof_for_seed):
    """Mean AUC per arm over N_REP reseeded CVs; oof_for_seed(seed) -> {arm: out-of-fold scores}."""
    runs = [{k: roc_auc_score(y, p) for k, p in oof_for_seed(SEED + 100 + r).items()} for r in range(N_REP)]
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}


def print_stats(title, res):
    print(f"\n=== {title} ===")
    for k, v in res["arms"].items():
        lo, hi = v["auc"]["ci95"]
        rep = f"  5xCV {res['repeated_cv_mean_auc'][k]:.3f}" if "repeated_cv_mean_auc" in res else ""
        brier = f"  Brier {v['brier']:.3f}" if "brier" in v else ""
        print(f"{k:50s} AUC {v['auc']['mean']:.3f} [{lo:.3f}, {hi:.3f}]{rep}  sens@80spec {v['sens_at_80_spec']:.2f}{brier}")
    for k, v in res["paired"].items():
        print(f"  {k}: {v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")


def evaluate(name, d):
    y = d.CONV24.astype(int).values
    rng = np.random.default_rng(SEED)
    oof, coef = cv_arms(d, y, SEED)
    arms = arm_stats(rng, y, oof)
    for k in arms:
        if k not in SCORE_ARMS:
            arms[k]["brier"] = float(brier_score_loss(y, oof[k]))
    tree = concept_tree(len(d), SEED).fit(d[CONCEPTS], y)
    res = {"n": len(y), "converters": int(y.sum()), "arms": arms, "paired": paired_stats(rng, y, oof, PAIRS),
           "repeated_cv_mean_auc": repeated_auc(y, lambda seed: cv_arms(d, y, seed)[0]),
           "c_adjust_mean_coef": dict(zip(["neural_logit", *RULES], coef.round(3).tolist())),
           # descriptive only: tertiles on the whole sample
           "b_conversion_rate_by_score": conversion_by_score(rule_flags(d, d).sum(axis=1).values, y),
           "missing_any_rule_feature_frac": float(d[CONCEPTS].isna().any(axis=1).mean()),
           "b_plus_tree_rules_full_data": export_text(tree[-1], feature_names=CONCEPTS)}
    print_stats(f"{name}: n={len(y)}, converters={y.sum()}", res)
    return res


if __name__ == "__main__":
    mci = load_mci()
    out = {"940_MCI": evaluate("940 MCI", mci), "134_pilot_MCI": evaluate("134 pilot MCI", pilot_subset(mci))}
    (ROOT / "outputs" / "metrics" / "b_vs_c_task2.json").write_text(json.dumps(out, indent=2))
    print("\n", out["940_MCI"]["b_plus_tree_rules_full_data"])
