"""Task 2 model choice on the 940 MCI: logistic regression vs default GBM vs tuned GBM, nested CV.
Inner 5-fold grid search runs on the outer training fold only; outer AUC is untouched by tuning.
Usage: python scripts/task2_nested_cv.py  -> outputs/metrics/task2_nested_cv.json"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from neurosymbolic.load import load_mci  # noqa: E402
from neurosymbolic.models import ALL, GBM, cv_folds, lr  # noqa: E402

N_SEEDS = 5
MODELS = {
    "lr_tuned": (lr(), {"logisticregression__C": [0.01, 0.03, 0.1, 0.3, 1, 3]}),
    "gbm_default": (GBM(random_state=0), None),
    "gbm_tuned": (GBM(random_state=0, early_stopping=False),
                  {"min_samples_leaf": [5, 10, 20, 40], "max_depth": [2, 3, None],
                   "learning_rate": [0.03, 0.1], "max_iter": [100, 200]}),
}

df = load_mci()
X, y = df[ALL], df.CONV24.astype(int).values
print(f"n={len(y)} converters={y.sum()}")

auc = {m: [] for m in MODELS}
chosen = {m: [] for m in MODELS}
for seed in range(N_SEEDS):
    oof = {m: np.zeros(len(y)) for m in MODELS}
    for tr, te in cv_folds(y, seed):
        for m, (est, grid) in MODELS.items():
            if grid:
                est = GridSearchCV(est, grid, scoring="roc_auc", n_jobs=-1, cv=cv_folds(y[tr], 100 + seed)).fit(X.iloc[tr], y[tr])
                chosen[m].append({k: (None if v is None else float(v)) for k, v in est.best_params_.items()})
            else:
                est = est.fit(X.iloc[tr], y[tr])
            oof[m][te] = est.predict_proba(X.iloc[te])[:, 1]
    for m in MODELS:
        auc[m].append(roc_auc_score(y, oof[m]))
    print(seed, {m: round(auc[m][-1], 3) for m in MODELS})

res = {"n": len(y), "seeds": N_SEEDS,
       "auc_mean": {m: float(np.mean(a)) for m, a in auc.items()},
       "auc_per_seed": auc,
       "paired_per_seed": {f"{a}-{b}": [float(x - z) for x, z in zip(auc[a], auc[b])]
                           for a, b in [("lr_tuned", "gbm_default"), ("gbm_tuned", "gbm_default"),
                                        ("lr_tuned", "gbm_tuned")]},
       "chosen_params": chosen}
out = ROOT / "outputs" / "metrics" / "task2_nested_cv.json"
out.write_text(json.dumps(res, indent=2))
print(json.dumps({k: res[k] for k in ("auc_mean", "paired_per_seed")}, indent=2))
