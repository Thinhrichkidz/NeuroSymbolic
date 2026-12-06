"""MRI pilot evaluation (n=402, a PILOT): every arm uses the same participants and the same participant-level folds.

Task 1 (CN/MCI/Dementia, 402): tabular only | FreeSurfer volumes only | MRI only (frozen SFCN, plus a from-scratch 3D CNN
fallback) | MRI + tabular, then the existing rule layer (rules.rule_dx) on top of the fused model.
Task 2 (MCI -> dementia in 24 m, the 134 MCI of the pilot): same arms + the existing Task 2 risk rules.
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as GBM
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import mri
from .evaluate import N_BOOT, bacc, boot, ci, macro_auc, plt  # evaluate sets the Agg backend
from .merge import LABELS, build_baseline, fs_regions
from .models import ALL, NO_CDR_MMSE, SEED
from .rules import rule_dx, rule_flags

FS = ["HIPPO_ICV", "VENT_ICV"]
DX_DEFINING = {"CDR", "CDRSB", "MMSE"}            # define the ADNI diagnosis -> never Task 1 model inputs
TAB = [c for c in NO_CDR_MMSE if c not in FS]     # prototype's honest Task 1 set without the FreeSurfer volumes
DEM = ["AGE", "MALE", "EDUC", "APOE4"]            # sensitivity: no cognitive tests at all
T2_TAB = [c for c in ALL if c not in FS]          # Task 2 label is future conversion, so CDR/MMSE allowed (as prototype)
N_REP = 5


def _sens_at_spec(y, p, spec=0.8):
    """Share of positives caught at the threshold that keeps `spec` of negatives below it (threshold set on the same
    out-of-fold predictions, so mildly optimistic)."""
    return float((p[y == 1] > np.quantile(p[y == 0], spec)).mean())


def _lr():
    """Task 2 model: at n=134 GBM was starved (tabular AUC 0.698 vs 0.785 with this; scripts/mri_pilot_checks.py 3)."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))


def _oof(X, y, folds, n_class, seed=SEED, make=None):
    p = np.zeros((len(y), n_class))
    for tr, te in folds:
        p[te] = (make() if make else GBM(random_state=seed)).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])
    return p


def _boot(y, p, metric):
    return boot(np.random.default_rng(SEED), y, p, metric)  # fresh rng: every arm gets the same resamples


def _paired(y, pa, pb, metric):
    """Bootstrap CI of metric(a) - metric(b) on the same resampled participants."""
    rng, out = np.random.default_rng(SEED), []
    while len(out) < N_BOOT:
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == len(np.unique(y)):
            out.append(metric(y[i], pa[i]) - metric(y[i], pb[i]))
    r = ci(out); r["p_boot_le_0"] = float(np.mean(np.array(out) <= 0)); return r


def _consistency(d, ml_pred):
    """Same statistics as pipeline.py: rule layer vs ML, flags where they disagree."""
    rr = d.apply(rule_dx, axis=1, result_type="expand")
    rule_pred, fired = rr[0], rr[1]
    has = rule_pred.notna()
    y = d.DIAGNOSIS.values - 1
    final = rule_pred.where(has, pd.Series(ml_pred, index=d.index)).astype(int)
    flag = has & (rule_pred != ml_pred)
    fl = flag.values
    stats = {"rule_layer_balanced_acc": balanced_accuracy_score(y, final), "rule_applicable": int(has.sum()),
             "dementia_with_CDR_0.5": int(((d.DIAGNOSIS == 3) & (d.CDR == 0.5)).sum()),
             "disagreements": int(fl.sum()), "disagreement_rate": float(fl.sum() / has.sum()),
             "rule_correct_when_flagged": float((rule_pred[flag] == y[fl]).mean()),
             "ml_correct_when_flagged": float((ml_pred[fl] == y[fl]).mean())}
    return stats, rule_pred, fired, flag


def run(cfg, tab, qc, emb):
    d_ = cfg["dirs"]
    df = build_baseline(cfg["raw"])
    d = tab[["RID", "PTID", "image_id", "DX_BL", "CONV24"]].merge(df, on="RID", how="left", suffixes=("_pl", ""))
    d = d.merge(emb, on="image_id", how="left").merge(qc, on="image_id", how="left")
    mri_cols = [c for c in emb.columns if c.startswith("SFCN_")] + ["BRAIN_AGE"]
    d = d.merge(fs_regions(cfg["raw"], df[df.RID.isin(d.RID)]), on="RID", how="left")
    fsr = [c for c in d.columns if c.startswith("FSR_")]  # 192 harmonised FreeSurfer regional measures

    # ---- link + leakage checks (fail loudly)
    assert len(d) == 402 and d.RID.is_unique, "one row per participant expected"
    assert (d.DIAGNOSIS == d.DX_BL).all(), "pilot DX_BL disagrees with DXSUM baseline diagnosis"
    assert ((d.CONV24_pl == d.CONV24) | (d.CONV24_pl.isna() & d.CONV24.isna())).all()
    assert d[mri_cols].notna().all().all(), "missing MRI embedding"
    arms = {"tabular_only": TAB, "fs_volumes_only": FS, "mri_only_sfcn": mri_cols, "mri_tabular": TAB + mri_cols,
            "ref_tabular_fs_prototype_set": TAB + FS, "sens_demog_apoe": DEM, "sens_demog_apoe_mri": DEM + mri_cols,
            "fs_regional_only": fsr, "fs_regional_tabular": TAB + fsr, "sens_demog_apoe_fs_regional": DEM + fsr}
    for k, cols in arms.items():
        assert not DX_DEFINING & set(cols), f"{k} uses diagnosis-defining features"
    y1 = d.DIAGNOSIS.values - 1
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(d, y1))  # rows = participants

    res = {"NOTE": "PILOT, n=402 (134 CN / 134 MCI / 134 Dementia, ADNI1-era T1). Class-balanced by design, so "
                   "balanced accuracy/AUC are not comparable to the 2,946-participant prototype and not population "
                   "estimates. CIs: percentile bootstrap (1000) over participants of out-of-fold predictions.",
           "n": len(d), "dx_counts": d.DX.value_counts().to_dict(), "phase_counts": d.PHASE.value_counts().to_dict(),
           "missing_rate": d[TAB + FS].isna().mean().round(3).to_dict(),
           "features": {"tabular": TAB, "fs_volumes": FS, "mri": f"{len(mri_cols) - 1} frozen SFCN embedding dims + "
                        "SFCN brain age", "sens_demog_apoe": DEM,
                        "fs_regional": f"{len(fsr)} ComBat FreeSurfer regional measures (ADSP_PHC_T1_FS, nearest scan "
                                       f"<=180 d; {int(d[fsr].isna().all(axis=1).sum())} participants without)"},
           "leakage_checks": {"one_row_per_participant": True, "folds_split_by": "participant (RID)",
                              "excluded_from_task1_models": sorted(DX_DEFINING),
                              "caveat": "ADNI1 entry criteria also used Logical Memory II, which feeds the MEM "
                                        "composite, and FAQ/ADAS13 track severity: tabular arms remain partly "
                                        "circular. The sens_demog_apoe arms avoid all cognitive tests."}}

    # ---- MRI preprocessing QC + encoder sanity
    gap = d.BRAIN_AGE - d.AGE
    res["mri_qc"] = {"registration_corr_to_template": {"min": float(d.reg_corr.min()),
                                                       "p05": float(d.reg_corr.quantile(.05)),
                                                       "median": float(d.reg_corr.median())},
                     "lowest_5_registration_corr": d.reg_corr.nsmallest(5).round(3).tolist(),  # no IDs: JSON is committed
                     "sfcn_brain_age_vs_age_r": float(np.corrcoef(d.BRAIN_AGE, d.AGE)[0, 1]),
                     "sfcn_brain_age_gap_mean_by_dx": gap.groupby(d.DX).mean().round(2).to_dict(),
                     "sfcn_note": "SFCN age bins are 42-82 y (UK Biobank); ADNI participants up to ~90 y saturate."}

    # ---- Task 1: one model per arm, same folds
    p1, t1 = {}, {}
    for k, cols in arms.items():
        p1[k] = _oof(d[cols], y1, folds, 3)
    cache = cfg["mri"]["work"] / "cnn_oof_task1.npy"  # shortcut: stale if folds/scans/CNN change -> delete the file
    if not cache.exists():
        np.save(cache, mri.cnn_oof(mri.load_2mm(tab.set_index("image_id").loc[d.image_id].reset_index(),
                                                cfg["mri"]["work"]), y1, folds, 3))
    p1["mri_only_cnn_scratch"] = np.load(cache)
    for k, p in p1.items():
        t1[k] = {"balanced_acc": _boot(y1, p, bacc), "macro_auc": _boot(y1, p, macro_auc),
                 "point": {"balanced_acc": bacc(y1, p), "macro_auc": macro_auc(y1, p)}}
    t1["mri_only_cnn_scratch"]["label"] = ("FALLBACK: small 3D CNN trained from scratch per fold on 2 mm volumes, "
                                           "fixed 40 epochs, single seed")
    res["task1"] = t1
    res["task1_paired_differences"] = {
        f"{a} minus {b}": {"balanced_acc": _paired(y1, p1[a], p1[b], bacc),
                           "macro_auc": _paired(y1, p1[a], p1[b], macro_auc)}
        for a, b in [("mri_tabular", "tabular_only"), ("mri_only_sfcn", "fs_volumes_only"),
                     ("sens_demog_apoe_mri", "sens_demog_apoe"), ("mri_only_sfcn", "mri_only_cnn_scratch"),
                     ("fs_regional_tabular", "tabular_only"), ("fs_regional_only", "mri_only_sfcn"),
                     ("sens_demog_apoe_fs_regional", "sens_demog_apoe")]}
    reps = {k: [] for k in arms}
    for r in range(N_REP):  # reseeded folds for the GBM arms: how much do the numbers move with the split?
        f = list(StratifiedKFold(5, shuffle=True, random_state=SEED + 100 + r).split(d, y1))
        for k, cols in arms.items():
            p = _oof(d[cols], y1, f, 3, seed=SEED + 100 + r); reps[k].append((bacc(y1, p), macro_auc(y1, p)))
    res["task1_repeated_cv_5x5"] = {k: {"balanced_acc": ci(np.array(v)[:, 0]), "macro_auc": ci(np.array(v)[:, 1])}
                                    for k, v in reps.items()}
    res["task1_confusion_mri_tabular"] = confusion_matrix(y1, p1["mri_tabular"].argmax(1)).tolist()

    # ---- rule layer on top of the fused model (and tabular-only for comparison)
    ml = p1["mri_tabular"].argmax(1)
    res["task1_rule_layer"] = {}
    for k in ("tabular_only", "mri_tabular"):  # mri_tabular last: its rule outputs go to the predictions file
        res["task1_rule_layer"][k], rule_pred, fired, flag = _consistency(d, p1[k].argmax(1))
    lab = lambda v: LABELS.get(int(v) + 1) if pd.notna(v) else None
    d[["RID", "PTID", "image_id", "DX", "CDR", "MMSE"]].assign(
        ml_pred=[lab(v) for v in ml], ml_conf=p1["mri_tabular"].max(1), rule_pred=rule_pred.map(lab),
        rule_fired=fired, flag_disagree=flag, brain_age=d.BRAIN_AGE.round(1),
        p_dementia_tabular=p1["tabular_only"][:, 2], p_dementia_mri_tabular=p1["mri_tabular"][:, 2]
    ).to_csv(d_["predictions"] / "mri_pilot_task1_predictions.csv", index=False)

    # ---- Task 2: the 134 MCI, MCI -> dementia within 24 months
    m = d[d.CONV24.notna()].reset_index(drop=True)
    y2 = m.CONV24.astype(int).values
    f2 = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(m, y2))
    arms2 = {"tabular_only": T2_TAB, "fs_volumes_only": FS, "mri_only_sfcn": mri_cols, "mri_tabular": T2_TAB + mri_cols,
             "fs_regional_only": fsr, "fs_regional_tabular": T2_TAB + fsr}
    p2 = {k: _oof(m[c], y2, f2, 2, make=_lr)[:, 1] for k, c in arms2.items()}
    score = np.zeros(len(m)); fl = pd.DataFrame(index=m.index, columns=list(rule_flags(m.iloc[:1], m).columns),
                                                dtype=float)
    p2["mri_tabular_hybrid_rules"] = np.zeros(len(m))
    for tr, te in f2:  # tertile cut-offs from the training fold only, as in the prototype
        ftr, fte = rule_flags(m.iloc[tr], m.iloc[tr]), rule_flags(m.iloc[te], m.iloc[tr])
        fl.iloc[te] = fte.values; score[te] = fte.sum(axis=1)
        cols = arms2["mri_tabular"]
        p2["mri_tabular_hybrid_rules"][te] = _lr().fit(
            pd.concat([m.iloc[tr][cols], ftr.add_prefix("rule_")], axis=1), y2[tr]).predict_proba(
            pd.concat([m.iloc[te][cols], fte.add_prefix("rule_")], axis=1))[:, 1]
    p2["rules_only_score"] = score
    by = pd.DataFrame({"s": score, "y": y2}).groupby("s").y.agg(["mean", "size"])
    res["task2"] = {"n": len(m), "converters": int(y2.sum()), "stable": int((1 - y2).sum()),
                    "note": "134 MCI only: CIs are wide; treat as a feasibility check.",
                    "model": "logistic regression (median impute, standardise, L2 C=0.1); Task 1 stays GBM",
                    "features_tabular": T2_TAB,
                    "auc": {k: {**_boot(y2, p, roc_auc_score), "point": roc_auc_score(y2, p)} for k, p in p2.items()},
                    "mri_tabular_minus_tabular_auc": _paired(y2, p2["mri_tabular"], p2["tabular_only"], roc_auc_score),
                    "fs_regional_tabular_minus_tabular_auc": _paired(y2, p2["fs_regional_tabular"], p2["tabular_only"],
                                                                     roc_auc_score),
                    "conversion_rate_by_rule_score": {str(int(k)): {"rate": r["mean"], "n": int(r["size"])}
                                                      for k, r in by.iterrows()}}
    probs = {k: p for k, p in p2.items() if k != "rules_only_score"}  # rule score is a count, not a probability
    res["task2"]["sensitivity_at_80pct_specificity"] = {k: {**_boot(y2, p, _sens_at_spec), "point": _sens_at_spec(y2, p)}
                                                        for k, p in p2.items()}
    res["task2"]["calibration"] = {k: {"brier": brier_score_loss(y2, p), "mean_predicted": float(p.mean()),
                                       "observed_rate": float(y2.mean())} for k, p in probs.items()}
    reps2 = {k: [] for k in arms2}
    for r in range(N_REP):  # reseeded folds: does the Task 2 ranking survive a different split?
        f = list(StratifiedKFold(5, shuffle=True, random_state=SEED + 100 + r).split(m, y2))
        for k, cols in arms2.items():
            reps2[k].append(roc_auc_score(y2, _oof(m[cols], y2, f, 2, make=_lr)[:, 1]))
    res["task2_repeated_cv_5x5"] = {k: {"auc": ci(v), "per_seed": np.round(v, 3).tolist()} for k, v in reps2.items()}
    res["task2_repeated_cv_5x5"]["mri_tabular_minus_tabular_per_seed"] = np.round(
        np.array(reps2["mri_tabular"]) - np.array(reps2["tabular_only"]), 3).tolist()
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for k in ("tabular_only", "mri_tabular"):
        fr, mp = calibration_curve(y2, p2[k], n_bins=5, strategy="quantile")
        ax.plot(mp, fr, "o-", label=k)
    ax.set(title="Pilot Task 2 (134 MCI), out-of-fold", xlabel="predicted probability", ylabel="observed fraction")
    ax.legend(); fig.tight_layout(); fig.savefig(d_["figures"] / "mri_pilot_task2_calibration.png", dpi=150); plt.close(fig)
    m[["RID", "PTID", "image_id", "CONV24"]].assign(
        p_tabular=p2["tabular_only"], p_mri_tabular=p2["mri_tabular"], rule_score=score,
        rules_fired=fl.apply(lambda r: "; ".join(r.index[r == 1]), axis=1)
    ).to_csv(d_["predictions"] / "mri_pilot_task2_predictions.csv", index=False)

    (d_["metrics"] / "mri_pilot_results.json").write_text(json.dumps(res, indent=2, default=float))
    return res
