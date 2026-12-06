"""End-to-end run: merge -> task 1 -> task 2 -> uncertainty -> write outputs."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .config import load_config
from .evaluate import bacc, boot, boot_diff, macro_auc, uncertainty
from .merge import LABELS, build_baseline
from .models import ALL, NO_CDR_MMSE, SEED, cv_proba, importance, run_task2
from .rules import NC_VARIANTS, cn_norms, rule_dx, rule_dx_nc


def run(config_path=None):
    cfg = load_config(config_path)
    d = cfg["dirs"]
    for k in ("interim", "processed", "predictions", "metrics", "figures"):
        d[k].mkdir(parents=True, exist_ok=True)

    df = build_baseline(cfg["raw"])
    df.to_csv(d["processed"] / "adni_baseline_merged.csv", index=False)

    # ---- Task 1: baseline diagnosis (ML vs rules)
    t1 = df.copy()
    y1 = t1.DIAGNOSIS.values - 1
    res = {"n_participants": len(t1), "dx_counts": t1.DX.value_counts().to_dict(),
           "phase_counts": t1.PHASE.value_counts().to_dict(), "task1": {}}
    p1 = {}
    for name, cols in [("all_features", ALL), ("without_CDR_MMSE", NO_CDR_MMSE)]:
        p1[name] = cv_proba(t1[cols], y1, 3)
        res["task1"][name] = {"balanced_acc": balanced_accuracy_score(y1, p1[name].argmax(1)),
                              "macro_auc": macro_auc(y1, p1[name])}
    p1_no = p1["without_CDR_MMSE"]
    ml_pred, ml_conf = p1_no.argmax(1), p1_no.max(1)

    rr = t1.apply(rule_dx, axis=1, result_type="expand")
    t1["rule_pred"] = rr[0]; t1["rule_fired"] = rr[1]
    t1["ml_pred"] = ml_pred; t1["ml_conf"] = ml_conf
    has = t1.rule_pred.notna()
    rule_final = t1.rule_pred.where(has, t1.ml_pred).astype(int)  # no rule applicable -> fall back to ML
    t1["flag_disagree"] = has & (t1.rule_pred != t1.ml_pred)
    res["task1"]["rule_layer"] = {"balanced_acc": balanced_accuracy_score(y1, rule_final),
                                  "rule_applicable": int(has.sum()),
                                  "dementia_with_CDR_0.5": int(((t1.DIAGNOSIS == 3) & (t1.CDR == 0.5)).sum())}
    fl = t1[t1.flag_disagree]
    res["task1"]["consistency"] = {
        "disagreements": int(len(fl)), "disagreement_rate": len(fl) / has.sum(),
        "rule_correct_when_flagged": float((fl.rule_pred == fl.DIAGNOSIS - 1).mean()),
        "ml_correct_when_flagged": float((fl.ml_pred == fl.DIAGNOSIS - 1).mean())}
    res["task1"]["confusion_ml_without_CDR_MMSE"] = confusion_matrix(y1, ml_pred).tolist()

    # ---- Task 1 non-circular rule layer (no CDR/MMSE/CDRSB) vs the ML model that also lacks them.
    # CN norms come from the training fold only; same participant folds as cv_proba.
    rng = np.random.default_rng(SEED)
    oh = lambda v: np.eye(3)[np.asarray(v, dtype=int)]  # one-hot so boot/bacc work on hard predictions
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(t1, y1))
    res["task1"]["rule_layer_no_CDR_MMSE"] = {"note": "CI = bootstrap mean + 95% percentile interval; "
                                              "diff = paired bootstrap rule minus ML (ML = GBM w/o CDR+MMSE)"}
    for v in NC_VARIANTS:
        pred, rid = np.full(len(t1), np.nan), np.empty(len(t1), dtype=object)
        for tr, te in folds:
            pred[te], rid[te] = rule_dx_nc(t1.iloc[te], cn_norms(t1.iloc[tr]), v)
        h = ~np.isnan(pred)
        final = np.where(h, pred, ml_pred).astype(int)  # no rule applicable -> fall back to ML
        dis = h & (pred != ml_pred)
        res["task1"]["rule_layer_no_CDR_MMSE"][v] = {
            "rule_applicable": int(h.sum()), "rules_fired": pd.Series(rid).value_counts().to_dict(),
            "with_ML_fallback": {"balanced_acc": balanced_accuracy_score(y1, final),
                                 "ci": boot(rng, y1, oh(final), bacc),
                                 "diff_vs_ML": boot_diff(rng, y1, oh(final), oh(ml_pred), bacc)},
            "applicable_only": {"n": int(h.sum()), "rule_balanced_acc": balanced_accuracy_score(y1[h], pred[h]),
                                "ml_balanced_acc": balanced_accuracy_score(y1[h], ml_pred[h]),
                                "diff_vs_ML": boot_diff(rng, y1[h], oh(pred[h]), oh(ml_pred[h]), bacc)},
            "confusion_rule_applicable": confusion_matrix(y1[h], pred[h].astype(int)).tolist(),
            "consistency": {"disagreements": int(dis.sum()), "disagreement_rate": float(dis.sum() / h.sum()),
                            "rule_correct_when_flagged": float((pred[dis] == y1[dis]).mean()),
                            "ml_correct_when_flagged": float((ml_pred[dis] == y1[dis]).mean())}}
        if v == "petersen":
            t1["rule_nc_pred"], t1["rule_nc_fired"] = pred, rid

    for c in ("rule_pred", "ml_pred", "rule_nc_pred"):
        t1[c] = t1[c].map(lambda v: LABELS.get(v + 1) if pd.notna(v) else None)
    t1[["RID", "PHASE", "DX", "CDR", "MMSE", "ml_pred", "ml_conf", "rule_pred", "rule_fired", "flag_disagree",
        "rule_nc_pred", "rule_nc_fired"]] \
        .to_csv(d["predictions"] / "task1_predictions_with_rules.csv", index=False)

    # ---- Task 2: MCI -> dementia within 24 months
    t2 = df[df.CONV24.notna()].reset_index(drop=True)
    y2 = t2.CONV24.astype(int).values
    p_gbm, p_hyb, score, flags = run_task2(t2, y2, SEED)
    by_score = pd.DataFrame({"s": score, "y": y2}).groupby("s").y.agg(["mean", "size"])
    res["task2"] = {"n": len(t2), "converters": int(y2.sum()), "stable": int((1 - y2).sum()),
                    "auc_rules_only": roc_auc_score(y2, score), "auc_gbm": roc_auc_score(y2, p_gbm),
                    "auc_hybrid": roc_auc_score(y2, p_hyb),
                    # MMSE also feeds the follow-up dementia diagnosis: rule score without the MMSE<=26 rule
                    "auc_rules_only_no_MMSE": roc_auc_score(y2, score - flags["MMSE<=26"].values),
                    "auc_rules_only_no_MMSE_ci": boot(rng, y2, score - flags["MMSE<=26"].values, roc_auc_score),
                    "conversion_rate_by_rule_score": {str(int(k)): {"rate": r["mean"], "n": int(r["size"])}
                                                      for k, r in by_score.iterrows()},
                    "permutation_importance_train_auc_drop": importance(t2, y2)}
    miss = t2[ALL].isna().apply(lambda r: ",".join(r.index[r]), axis=1)
    t2[["RID", "PHASE", "CONV24"]].assign(
        p_gbm=p_gbm, p_hybrid=p_hyb, rule_score=score,
        rules_fired=flags.apply(lambda r: "; ".join(r.index[r == 1]), axis=1),
        missing_features=miss).to_csv(d["predictions"] / "task2_mci_conversion_predictions.csv", index=False)

    # ---- uncertainty + calibration figure
    res["uncertainty"] = uncertainty(t1, y1, t2, y2, p1["all_features"], p1_no, rule_final, score, p_gbm, p_hyb,
                                     d["figures"] / "calibration.png")
    res["missing_rate_baseline"] = df[ALL].isna().mean().round(3).to_dict()
    (d["metrics"] / "results.json").write_text(json.dumps(res, indent=2, default=float))
    return res
