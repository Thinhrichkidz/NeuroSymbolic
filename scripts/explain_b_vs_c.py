"""Explainability tests for Framework B (rule score) and C (neural logit + rule weights), Task 2, 5-fold CV x 5 seeds.
1 global: rank agreement of rule importance (B leave-one-rule-out AUC drop) with neural permutation importance.
2 local: per patient, do the fired rules match the neural model's top-k contributing features? (exact linear attribution)
3 C: how much the rules change the neural prediction. 4 missing data. 5 stability of tertile cut-offs.
B is faithful by construction (score = number of fired rules), so no deletion test is run for it.
Usage: python scripts/explain_b_vs_c.py -> outputs/metrics/explainability_b_vs_c.json"""
import itertools
import json

import numpy as np
from compare_b_vs_c import C_ADJUST, CONCEPTS, ROOT, arms_for_fold  # also puts src/ on the path
from neurosymbolic.load import load_mci, pilot_subset
from neurosymbolic.models import ALL, SEED, cv_folds, lr
from neurosymbolic.rules import rule_flags
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

N_SEEDS, N_PERM = 5, 10


def jac(a, b):
    return len(a & b) / len(a | b)


# expected Jaccard between a fixed k-subset of 5 features and a random k-subset (exact enumeration)
EXP_J = {k: float(np.mean([jac(set(range(k)), set(s)) for s in itertools.combinations(range(5), k)])) for k in range(1, 5)}


def one_seed(d, y, seed):
    n, rng = len(d), np.random.default_rng(seed)
    ci = [ALL.index(c) for c in CONCEPTS]
    flags, contrib, pN, pC = np.zeros((n, 5)), np.zeros((n, 5)), np.zeros(n), np.zeros(n)
    perm, cuts = [], []
    for tr, te in cv_folds(y, seed):
        dtr, dte = d.iloc[tr], d.iloc[te]
        res, _ = arms_for_fold(dtr, dte, y[tr], seed, n)
        pN[te], pC[te] = res["Neural LR"], res[C_ADJUST]
        flags[te] = rule_flags(dte, dtr).values
        cuts.append((dtr.HIPPO_ICV.quantile(1 / 3), dtr.MEM.quantile(1 / 3)))
        m = lr().fit(dtr[ALL], y[tr])
        Z, w = m[:-1].transform(dte[ALL]), m[-1].coef_[0]
        assert np.allclose(Z @ w + m[-1].intercept_[0], m.decision_function(dte[ALL])), "attribution is not exact"
        contrib[te] = (Z * w)[:, ci]  # signed toward conversion risk
        base, drops = roc_auc_score(y[te], m.predict_proba(dte[ALL])[:, 1]), []
        for c in CONCEPTS:
            dd = []
            for _ in range(N_PERM):
                x = dte[ALL].copy()
                x[c] = rng.permutation(x[c].values)
                dd.append(base - roc_auc_score(y[te], m.predict_proba(x)[:, 1]))
            drops.append(np.mean(dd))
        perm.append(drops)
    perm = np.mean(perm, axis=0)
    full = roc_auc_score(y, flags.sum(1))
    loo = np.array([full - roc_auc_score(y, np.delete(flags, j, axis=1).sum(1)) for j in range(5)])
    k = flags.sum(1).astype(int)
    sel = (k >= 1) & (k <= 4)
    obs = [jac(set(np.flatnonzero(flags[i])), set(np.argsort(-contrib[i])[:k[i]])) for i in np.flatnonzero(sel)]
    fired = flags == 1
    adj = logit(pC) - logit(pN)
    top = lambda p: set(np.argsort(-p)[: int(0.2 * n)])
    miss = d[CONCEPTS].isna().any(axis=1).values
    return {"rule_loo_auc_drop": loo, "neural_perm_auc_drop": perm,
            "spearman_rule_vs_neural_importance": spearmanr(loo, perm)[0],
            "top2_overlap": len(set(np.argsort(-loo)[:2]) & set(np.argsort(-perm)[:2])),
            "local_jaccard_observed": float(np.mean(obs)),
            "local_jaccard_random_expected": float(np.mean([EXP_J[k[i]] for i in np.flatnonzero(sel)])),
            "fired_rule_contradicted_by_neural": float((contrib[fired] <= 0).mean()),
            "c_mean_abs_adjustment_logit": float(np.abs(adj).mean()),
            "c_adjustment_share_of_logit_variance": float(np.var(adj) / np.var(logit(pC))),
            "c_vs_neural_spearman": float(spearmanr(pN, pC)[0]),
            "c_top20pct_set_changed": float(1 - len(top(pN) & top(pC)) / len(top(pN))),
            "hippo_cut": [min(c[0] for c in cuts), max(c[0] for c in cuts)],
            "mem_cut": [min(c[1] for c in cuts), max(c[1] for c in cuts)],
            "missing": {"n": int(miss.sum()), "converters": int(y[miss].sum()),
                        "rate_missing": float(y[miss].mean()), "rate_complete": float(y[~miss].mean()),
                        "mean_b_score_missing": float(flags[miss].sum(1).mean()),
                        "mean_b_score_complete": float(flags[~miss].sum(1).mean()),
                        "auc_b_complete_only": float(roc_auc_score(y[~miss], flags[~miss].sum(1))),
                        "auc_b_all": full}}


def agg(rs):
    out = {}
    for k in rs[0]:
        v = [r[k] for r in rs]
        if isinstance(v[0], dict):
            out[k] = {kk: float(np.mean([x[kk] for x in v])) for kk in v[0]}
        else:
            a = np.array(v, dtype=float)
            # cut-offs: widest range over seeds; everything else: mean over seeds
            out[k] = [float(a[:, 0].min()), float(a[:, 1].max())] if k.endswith("_cut") else a.mean(0).round(4).tolist()
    out["feature_order"] = CONCEPTS
    return out


if __name__ == "__main__":
    mci, res = load_mci(), {}
    for name, d in [("940_MCI", mci), ("134_pilot_MCI", pilot_subset(mci))]:
        y = d.CONV24.astype(int).values
        res[name] = agg([one_seed(d, y, SEED + s) for s in range(N_SEEDS)])
        print(f"\n=== {name} (n={len(y)}), mean over {N_SEEDS} seeds ===")
        for k, v in res[name].items():
            print(f"{k}: {v}")
    (ROOT / "outputs" / "metrics" / "explainability_b_vs_c.json").write_text(json.dumps(res, indent=2))
