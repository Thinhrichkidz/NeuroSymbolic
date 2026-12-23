"""End-to-end run: merge -> task 1 -> task 2 -> uncertainty -> write outputs."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score

from .config import load_config
from .evaluate import bacc, boot, boot_diff, macro_auc, one_hot, rule_vs_ml, uncertainty
from .merge import build_baseline, label_name
from .models import ALL, GBM, NO_CDR_MMSE, SEED, cv_folds, cv_proba, importance, run_task2
from .rules import NC_VARIANTS, cn_norms, conversion_by_score, rule_dx, rule_dx_nc


def fair_rule_layer(t1, y1, ml_pred, rng):
    """Task 1 rules without CDR/MMSE/CDRSB vs the ML model that also lacks them, on the same participant folds.
    Returns (results, {variant: (pred, rule id)})."""
    res = {"note": "CI = bootstrap mean + 95% percentile interval; "
                   "diff = paired bootstrap rule minus ML (ML = GBM w/o CDR+MMSE)"}
    preds = {}
    for v in NC_VARIANTS:
        pred, rid = np.full(len(t1), np.nan), np.empty(len(t1), dtype=object)
        for tr, te in cv_folds(y1):
            pred[te], rid[te] = rule_dx_nc(t1.iloc[te], cn_norms(t1.iloc[tr]), v)
        h = ~np.isnan(pred)
        final, _, consistency = rule_vs_ml(pred, ml_pred, y1)
        res[v] = {
            "rule_applicable": int(h.sum()), "rules_fired": pd.Series(rid).value_counts().to_dict(),
            "with_ML_fallback": {"balanced_acc": balanced_accuracy_score(y1, final),
                                 "ci": boot(rng, y1, one_hot(final), bacc),
                                 "diff_vs_ML": boot_diff(rng, y1, one_hot(final), one_hot(ml_pred), bacc)},
            "applicable_only": {"n": int(h.sum()), "rule_balanced_acc": balanced_accuracy_score(y1[h], pred[h]),
                                "ml_balanced_acc": balanced_accuracy_score(y1[h], ml_pred[h]),
                                "diff_vs_ML": boot_diff(rng, y1[h], one_hot(pred[h]), one_hot(ml_pred[h]), bacc)},
            "confusion_rule_applicable": confusion_matrix(y1[h], pred[h].astype(int)).tolist(),
            "consistency": consistency}
        preds[v] = pred, rid
    return res, preds


def run(config_path=None):
    cfg = load_config(config_path)
    d = cfg["dirs"]
    for k in ("processed", "predictions", "metrics", "figures"):
        d[k].mkdir(parents=True, exist_ok=True)

    df = build_baseline(cfg["raw"])
    df.to_csv(d["processed"] / "adni_baseline_merged.csv", index=False)
    rng = np.random.default_rng(SEED)

    # ---- Task 1: baseline diagnosis (ML vs rules)
    y1 = df.DIAGNOSIS.values - 1
    p1 = {name: cv_proba(df[cols], y1, cv_folds(y1), GBM(random_state=SEED))
          for name, cols in [("all_features", ALL), ("without_CDR_MMSE", NO_CDR_MMSE)]}
    p1_no = p1["without_CDR_MMSE"]
    ml_pred = p1_no.argmax(1)
    rule_pred, rule_fired = rule_dx(df)
    rule_final, flag, consistency = rule_vs_ml(rule_pred, ml_pred, y1)
    fair, fair_preds = fair_rule_layer(df, y1, ml_pred, rng)
    task1 = {**{k: {"balanced_acc": bacc(y1, p), "macro_auc": macro_auc(y1, p)} for k, p in p1.items()},
             "rule_layer": {"balanced_acc": balanced_accuracy_score(y1, rule_final),
                            "rule_applicable": int((~np.isnan(rule_pred)).sum()),
                            "dementia_with_CDR_0.5": int(((df.DIAGNOSIS == 3) & (df.CDR == 0.5)).sum())},
             "consistency": consistency,
             "confusion_ml_without_CDR_MMSE": confusion_matrix(y1, ml_pred).tolist(),
             "rule_layer_no_CDR_MMSE": fair}
    nc_pred, nc_fired = fair_preds["petersen"]
    df[["RID", "PHASE", "DX", "CDR", "MMSE"]].assign(
        ml_pred=label_name(ml_pred), ml_conf=p1_no.max(1), rule_pred=label_name(rule_pred), rule_fired=rule_fired,
        flag_disagree=flag, rule_nc_pred=label_name(nc_pred), rule_nc_fired=nc_fired
    ).to_csv(d["predictions"] / "task1_predictions_with_rules.csv", index=False)

    # ---- Task 2: MCI -> dementia within 24 months
    t2 = df[df.CONV24.notna()].reset_index(drop=True)
    y2 = t2.CONV24.astype(int).values
    p_gbm, p_hyb, score, flags = run_task2(t2, y2, SEED)
    score_no_mmse = score - flags["MMSE<=26"].values  # MMSE also feeds the follow-up dementia diagnosis
    task2 = {"n": len(t2), "converters": int(y2.sum()), "stable": int((1 - y2).sum()),
             "auc_rules_only": roc_auc_score(y2, score), "auc_gbm": roc_auc_score(y2, p_gbm),
             "auc_hybrid": roc_auc_score(y2, p_hyb),
             "auc_rules_only_no_MMSE": roc_auc_score(y2, score_no_mmse),
             "auc_rules_only_no_MMSE_ci": boot(rng, y2, score_no_mmse, roc_auc_score),
             "conversion_rate_by_rule_score": conversion_by_score(score, y2),
             "permutation_importance_train_auc_drop": importance(t2, y2)}
    t2[["RID", "PHASE", "CONV24"]].assign(
        p_gbm=p_gbm, p_hybrid=p_hyb, rule_score=score,
        rules_fired=flags.apply(lambda r: "; ".join(r.index[r == 1]), axis=1),
        missing_features=t2[ALL].isna().apply(lambda r: ",".join(r.index[r]), axis=1)
    ).to_csv(d["predictions"] / "task2_mci_conversion_predictions.csv", index=False)

    res = {"n_participants": len(df), "dx_counts": df.DX.value_counts().to_dict(),
           "phase_counts": df.PHASE.value_counts().to_dict(), "task1": task1, "task2": task2,
           "uncertainty": uncertainty(df, y1, t2, y2, p1["all_features"], p1_no, rule_final, score, p_gbm, p_hyb,
                                      d["figures"] / "calibration.png"),
           "missing_rate_baseline": df[ALL].isna().mean().round(3).to_dict()}
    (d["metrics"] / "results.json").write_text(json.dumps(res, indent=2, default=float))
    return res
