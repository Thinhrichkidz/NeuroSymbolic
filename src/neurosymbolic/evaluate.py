"""Metrics, bootstrap CIs, repeated CV and the calibration figure."""
import matplotlib
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score

from .models import ALL, NO_CDR_MMSE, SEED, cv_proba, run_task2

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

N_REP, N_BOOT = 5, 1000
macro_auc = lambda y, p: roc_auc_score(y, p, multi_class="ovr", average="macro")
bacc = lambda y, p: balanced_accuracy_score(y, p.argmax(1))


def ci(x):
    return {"mean": float(np.mean(x)), "ci95": [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]}


def boot(rng, y, p, metric):
    """Percentile bootstrap over participants of the out-of-fold predictions (CI reflects test-set sampling only)."""
    out = []
    while len(out) < N_BOOT:
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == len(np.unique(y)):
            out.append(metric(y[i], p[i]))
    return ci(out)


def boot_diff(rng, y, pa, pb, metric):
    """Paired bootstrap of metric(a) - metric(b): boot hands the metric resampled row indices."""
    return boot(rng, y, np.arange(len(y)), lambda yy, i: metric(yy, pa[i]) - metric(yy, pb[i]))


def uncertainty(t1, y1, t2, y2, p1_all, p1_no, rule_final, score, p_gbm, p_hyb, fig_path):
    rng = np.random.default_rng(SEED)
    unc = {"bootstrap_seed42": {}, "repeated_cv_5x5": {}}
    for nm, p in [("all_features", p1_all), ("without_CDR_MMSE", p1_no)]:
        unc["bootstrap_seed42"]["task1_" + nm] = {"balanced_acc": boot(rng, y1, p, bacc),
                                                  "macro_auc": boot(rng, y1, p, macro_auc)}
    oh = np.eye(3)[rule_final.values]  # one-hot so the same bootstrap helper works for hard rule predictions
    unc["bootstrap_seed42"]["task1_rule_layer"] = {"balanced_acc": boot(rng, y1, oh, bacc)}
    for nm, p in [("rules_only", score), ("gbm", p_gbm), ("hybrid", p_hyb)]:
        unc["bootstrap_seed42"]["task2_" + nm] = {"auc": boot(rng, y2, p, roc_auc_score)}

    reps = {k: [] for k in ["t1_all", "t1_no", "t2_gbm", "t2_hybrid", "t2_rules"]}
    for r in range(N_REP):
        s_ = SEED + 100 + r
        for k, c in [("t1_all", ALL), ("t1_no", NO_CDR_MMSE)]:
            p = cv_proba(t1[c], y1, 3, seed=s_)
            reps[k].append((bacc(y1, p), macro_auc(y1, p)))
        g, h, sc, _ = run_task2(t2, y2, s_)
        reps["t2_gbm"].append(roc_auc_score(y2, g)); reps["t2_hybrid"].append(roc_auc_score(y2, h))
        reps["t2_rules"].append(roc_auc_score(y2, sc))
    for k in ("t1_all", "t1_no"):
        a = np.array(reps[k]); unc["repeated_cv_5x5"][k] = {"balanced_acc": ci(a[:, 0]), "macro_auc": ci(a[:, 1])}
    for k in ("t2_gbm", "t2_hybrid", "t2_rules"):
        unc["repeated_cv_5x5"][k] = {"auc": ci(reps[k])}
    unc["repeated_cv_5x5"]["note"] = ("mean and min/max-ish spread over 5 reseeded 5-fold CVs; ci95 is the "
                                      "2.5-97.5 percentile of 5 runs, so treat as a rough range")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    for a_, (title, y, p) in zip(ax, [("Task 2: MCI->dementia 24m (GBM)", y2, p_gbm),
                                      ("Task 1: dementia vs rest (ML w/o CDR+MMSE)", (y1 == 2).astype(int),
                                       p1_no[:, 2])]):
        fr, mp = calibration_curve(y, p, n_bins=8, strategy="quantile")
        a_.plot([0, 1], [0, 1], "k--", lw=1); a_.plot(mp, fr, "o-")
        a_.set(title=title, xlabel="predicted probability", ylabel="observed fraction"); a_.title.set_fontsize(10)
        unc.setdefault("brier", {})[title] = float(brier_score_loss(y, p))
    fig.tight_layout(); fig.savefig(fig_path, dpi=150); plt.close(fig)
    return unc
