"""Neural/ML layer: gradient boosting with participant-level stratified CV (one row per participant)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as GBM
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold

from .rules import rule_flags

SEED = 42
ALL = ["AGE", "MALE", "EDUC", "APOE4", "MMSE", "CDR", "CDRSB", "FAQ", "ADAS13", "MEM", "EXF", "LAN", "VSP",
       "HIPPO_ICV", "VENT_ICV"]
NO_CDR_MMSE = [c for c in ALL if c not in ("MMSE", "CDR", "CDRSB")]  # CDR/MMSE help define the diagnosis


def cv_proba(X, y, n_class, seed=SEED):
    """5-fold stratified out-of-fold probabilities."""
    p = np.zeros((len(y), n_class))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        p[te] = GBM(random_state=seed).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])
    return p


def run_task2(t2, y2, seed):
    """One 5-fold CV pass -> out-of-fold (gbm prob, hybrid prob, rule score, rule flags)."""
    p_g = np.zeros(len(t2)); p_h = np.zeros(len(t2)); sc = np.zeros(len(t2))
    fl = pd.DataFrame(index=t2.index, columns=list(rule_flags(t2.iloc[:1], t2).columns), dtype=float)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(t2, y2):
        ftr, fte = rule_flags(t2.iloc[tr], t2.iloc[tr]), rule_flags(t2.iloc[te], t2.iloc[tr])
        fl.iloc[te] = fte.values
        sc[te] = fte.sum(axis=1)  # missing feature -> rule counts as not fired (see missing_features column)
        p_g[te] = GBM(random_state=seed).fit(t2.iloc[tr][ALL], y2[tr]).predict_proba(t2.iloc[te][ALL])[:, 1]
        Xh_tr = pd.concat([t2.iloc[tr][ALL], ftr.add_prefix("rule_")], axis=1)
        Xh_te = pd.concat([t2.iloc[te][ALL], fte.add_prefix("rule_")], axis=1)
        p_h[te] = GBM(random_state=seed).fit(Xh_tr, y2[tr]).predict_proba(Xh_te)[:, 1]
    return p_g, p_h, sc, fl


def importance(t2, y2):
    """Permutation importance (AUC drop) on training data; dict sorted high to low."""
    m = GBM(random_state=SEED).fit(t2[ALL], y2)
    pi = permutation_importance(m, t2[ALL], y2, scoring="roc_auc", n_repeats=10, random_state=SEED)
    return dict(sorted(zip(ALL, pi.importances_mean.round(4).tolist()), key=lambda kv: -kv[1]))
