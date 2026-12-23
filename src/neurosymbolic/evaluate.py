"""Metrics, bootstrap CIs, repeated CV and the calibration figure."""
import matplotlib
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score

from .models import ALL, GBM, NO_CDR_MMSE, SEED, cv_folds, cv_proba, run_task2

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

N_REP, N_BOOT = 5, 1000


def macro_auc(y, p):
    return roc_auc_score(y, p, multi_class="ovr")


def bacc(y, p):
    return balanced_accuracy_score(y, p.argmax(1))


def sens_at_spec80(y, p):
    """Share of converters caught at the threshold keeping 80% of non-converters at or below it. The threshold is set on
    the same out-of-fold predictions (mildly optimistic); ties in discrete scores push specificity above 0.80."""
    return float((p[y == 1] > np.quantile(p[y == 0], 0.8)).mean())


def one_hot(pred):
    """Hard 0/1/2 predictions as rows of probabilities, so bacc and boot accept them."""
    return np.eye(3)[np.asarray(pred, dtype=int)]


def ci(x):
    return {"mean": float(np.mean(x)), "ci95": [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]}


def boot_samples(rng, y, p, metric):
    """metric on N_BOOT participant resamples that contain every class (reflects test-set sampling only)."""
    out = []
    while len(out) < N_BOOT:
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == len(np.unique(y)):
            out.append(metric(y[i], p[i]))
    return np.array(out)


def diff_samples(rng, y, pa, pb, metric):
    """Paired metric(a) - metric(b): the metric receives resampled row indices."""
    return boot_samples(rng, y, np.arange(len(y)), lambda yy, i: metric(yy, pa[i]) - metric(yy, pb[i]))


def boot(rng, y, p, metric):
    """Percentile bootstrap CI of the out-of-fold predictions."""
    return ci(boot_samples(rng, y, p, metric))


def boot_diff(rng, y, pa, pb, metric):
    return ci(diff_samples(rng, y, pa, pb, metric))


def rule_vs_ml(rule, ml, y):
    """Consistency check of a Task 1 rule layer (0/1/2, NaN = no rule applies) against the ML prediction.
    Returns (rule prediction with ML fallback, disagreement mask, statistics)."""
    has = ~np.isnan(rule)
    flag = has & (rule != ml)
    return np.where(has, rule, ml).astype(int), flag, {
        "disagreements": int(flag.sum()), "disagreement_rate": float(flag.sum() / has.sum()),
        "rule_correct_when_flagged": float((rule[flag] == y[flag]).mean()),
        "ml_correct_when_flagged": float((ml[flag] == y[flag]).mean())}


def uncertainty(t1, y1, t2, y2, p1_all, p1_no, rule_final, score, p_gbm, p_hyb, fig_path):
    rng = np.random.default_rng(SEED)
    bs = {f"task1_{nm}": {"balanced_acc": boot(rng, y1, p, bacc), "macro_auc": boot(rng, y1, p, macro_auc)}
          for nm, p in [("all_features", p1_all), ("without_CDR_MMSE", p1_no)]}
    bs["task1_rule_layer"] = {"balanced_acc": boot(rng, y1, one_hot(rule_final), bacc)}
    for nm, p in [("rules_only", score), ("gbm", p_gbm), ("hybrid", p_hyb)]:
        bs[f"task2_{nm}"] = {"auc": boot(rng, y2, p, roc_auc_score)}

    reps = {k: [] for k in ["t1_all", "t1_no", "t2_gbm", "t2_hybrid", "t2_rules"]}
    for seed in range(SEED + 100, SEED + 100 + N_REP):
        for k, cols in [("t1_all", ALL), ("t1_no", NO_CDR_MMSE)]:
            p = cv_proba(t1[cols], y1, cv_folds(y1, seed), GBM(random_state=seed))
            reps[k].append((bacc(y1, p), macro_auc(y1, p)))
        for k, p in zip(("t2_gbm", "t2_hybrid", "t2_rules"), run_task2(t2, y2, seed)):
            reps[k].append(roc_auc_score(y2, p))
    rcv = {k: {"auc": ci(v)} if k.startswith("t2") else
           {"balanced_acc": ci(np.array(v)[:, 0]), "macro_auc": ci(np.array(v)[:, 1])} for k, v in reps.items()}
    rcv["note"] = ("mean and min/max-ish spread over 5 reseeded 5-fold CVs; ci95 is the "
                   "2.5-97.5 percentile of 5 runs, so treat as a rough range")

    brier = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, (title, y, p) in zip(axes, [("Task 2: MCI->dementia 24m (GBM)", y2, p_gbm),
                                        ("Task 1: dementia vs rest (ML w/o CDR+MMSE)", (y1 == 2).astype(int),
                                         p1_no[:, 2])]):
        fr, mp = calibration_curve(y, p, n_bins=8, strategy="quantile")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.plot(mp, fr, "o-")
        ax.set(title=title, xlabel="predicted probability", ylabel="observed fraction")
        ax.title.set_fontsize(10)
        brier[title] = float(brier_score_loss(y, p))
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    return {"bootstrap_seed42": bs, "repeated_cv_5x5": rcv, "brier": brier}
