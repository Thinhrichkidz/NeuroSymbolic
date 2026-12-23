"""Neural/ML layer: gradient boosting and logistic regression with participant-level CV (one row per participant)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as GBM
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .rules import oof_rule_flags, rule_flags

SEED = 42
ALL = ["AGE", "MALE", "EDUC", "APOE4", "MMSE", "CDR", "CDRSB", "FAQ", "ADAS13", "MEM", "EXF", "LAN", "VSP",
       "HIPPO_ICV", "VENT_ICV"]
NO_CDR_MMSE = [c for c in ALL if c not in ("MMSE", "CDR", "CDRSB")]  # CDR/MMSE help define the diagnosis
# Most common inner-CV choice in scripts/task2_nested_cv.py (940 MCI); fixed here, not re-tuned per run.
T2_PARAMS = dict(learning_rate=0.03, max_depth=3, max_iter=100, min_samples_leaf=40)


def lr(C=0.1):
    """Logistic regression with median imputation and scaling."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def cv_folds(y, seed=SEED):
    """The project's 5 stratified folds as [(train rows, test rows)]; rows are participants."""
    return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y))


def cv_proba(X, y, folds, model):
    """Out-of-fold class probabilities; model is refitted from scratch in every fold."""
    p = np.zeros((len(y), len(np.unique(y))))
    for tr, te in folds:
        p[te] = model.fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])
    return p


def hybrid_proba(d, cols, y, folds, model):
    """Out-of-fold P(class 1) of model on cols + the Task 2 rule flags (cut-offs from the training fold)."""
    p = np.zeros(len(y))
    for tr, te in folds:
        dtr, dte = d.iloc[tr], d.iloc[te]
        X = [pd.concat([x[cols], rule_flags(x, dtr).add_prefix("rule_")], axis=1) for x in (dtr, dte)]
        p[te] = model.fit(X[0], y[tr]).predict_proba(X[1])[:, 1]
    return p


def run_task2(t2, y2, seed):
    """One 5-fold CV pass -> out-of-fold (gbm prob, hybrid prob, rule score, rule flags)."""
    folds, model = cv_folds(y2, seed), GBM(random_state=seed, **T2_PARAMS)
    flags = oof_rule_flags(t2, folds)
    return (cv_proba(t2[ALL], y2, folds, model)[:, 1], hybrid_proba(t2, ALL, y2, folds, model),
            flags.sum(axis=1).values, flags)


def importance(t2, y2):
    """Permutation importance (AUC drop) on training data; dict sorted high to low."""
    m = GBM(random_state=SEED, **T2_PARAMS).fit(t2[ALL], y2)
    pi = permutation_importance(m, t2[ALL], y2, scoring="roc_auc", n_repeats=10, random_state=SEED)
    return dict(sorted(zip(ALL, pi.importances_mean.round(4).tolist()), key=lambda kv: -kv[1]))
