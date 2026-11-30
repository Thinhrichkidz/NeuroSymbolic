"""End-to-end run: merge -> task 1 -> task 2 -> uncertainty -> write outputs."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score

from .config import load_config
from .evaluate import macro_auc, uncertainty
from .merge import LABELS, build_baseline
from .models import ALL, NO_CDR_MMSE, SEED, cv_proba, importance, run_task2
from .rules import rule_dx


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
    for c in ("rule_pred", "ml_pred"):
        t1[c] = t1[c].map(lambda v: LABELS.get(v + 1) if pd.notna(v) else None)
    t1[["RID", "PHASE", "DX", "CDR", "MMSE", "ml_pred", "ml_conf", "rule_pred", "rule_fired", "flag_disagree"]] \
        .to_csv(d["predictions"] / "task1_predictions_with_rules.csv", index=False)

    # ---- Task 2: MCI -> dementia within 24 months
    t2 = df[df.CONV24.notna()].reset_index(drop=True)
    y2 = t2.CONV24.astype(int).values
    p_gbm, p_hyb, score, flags = run_task2(t2, y2, SEED)
    by_score = pd.DataFrame({"s": score, "y": y2}).groupby("s").y.agg(["mean", "size"])
    res["task2"] = {"n": len(t2), "converters": int(y2.sum()), "stable": int((1 - y2).sum()),
                    "auc_rules_only": roc_auc_score(y2, score), "auc_gbm": roc_auc_score(y2, p_gbm),
                    "auc_hybrid": roc_auc_score(y2, p_hyb),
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
