"""MRI pilot evaluation (n=402, a PILOT): every arm uses the same participants and the same participant-level folds.

Task 1 (CN/MCI/Dementia, 402): tabular only | FreeSurfer volumes only | MRI only (frozen SFCN, plus a from-scratch 3D CNN
fallback) | MRI + tabular, then the existing rule layer (rules.rule_dx) on top of the fused model.
Task 2 (MCI -> dementia in 24 m, the 134 MCI of the pilot): same arms + the existing Task 2 risk rules.
"""
import json

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, confusion_matrix, roc_auc_score

from . import mri
from .evaluate import (N_REP, bacc, boot, ci, diff_samples, macro_auc, plt, rule_vs_ml,  # evaluate sets the Agg backend
                       sens_at_spec80)
from .merge import build_baseline, fs_regions, label_name
from .models import ALL, GBM, NO_CDR_MMSE, SEED, cv_folds, cv_proba, hybrid_proba, lr
from .rules import conversion_by_score, oof_rule_flags, rule_dx

FS = ["HIPPO_ICV", "VENT_ICV"]
DX_DEFINING = {"CDR", "CDRSB", "MMSE"}            # define the ADNI diagnosis -> never Task 1 model inputs
TAB = [c for c in NO_CDR_MMSE if c not in FS]     # prototype's honest Task 1 set without the FreeSurfer volumes
DEM = ["AGE", "MALE", "EDUC", "APOE4"]            # sensitivity: no cognitive tests at all
T2_TAB = [c for c in ALL if c not in FS]          # Task 2 label is future conversion, so CDR/MMSE allowed (as prototype)


def boot42(y, p, metric):
    return boot(np.random.default_rng(SEED), y, p, metric)  # fresh rng: every arm gets the same resamples


def _paired(y, pa, pb, metric):
    """Bootstrap CI of metric(a) - metric(b) on the same resampled participants."""
    s = diff_samples(np.random.default_rng(SEED), y, pa, pb, metric)
    return {**ci(s), "p_boot_le_0": float(np.mean(s <= 0))}


def load_pilot(cfg, tab, emb):
    """Baseline table + SFCN embedding + regional FreeSurfer measures for the scans in tab.
    Returns (table, SFCN columns, regional columns)."""
    df = build_baseline(cfg["raw"])
    d = tab[["RID", "PTID", "image_id", "DX_BL", "CONV24"]].merge(df, on="RID", how="left", suffixes=("_pl", ""))
    d = d.merge(emb, on="image_id", how="left").merge(fs_regions(cfg["raw"], df[df.RID.isin(d.RID)]), on="RID", how="left")
    sfcn = [c for c in emb.columns if c.startswith("SFCN_")] + ["BRAIN_AGE"]
    fsr = [c for c in d.columns if c.startswith("FSR_")]  # 192 harmonised FreeSurfer regional measures

    # link checks (fail loudly)
    assert len(d) == 402 and d.RID.is_unique, "one row per participant expected"
    assert (d.DIAGNOSIS == d.DX_BL).all(), "pilot DX_BL disagrees with DXSUM baseline diagnosis"
    assert ((d.CONV24_pl == d.CONV24) | (d.CONV24_pl.isna() & d.CONV24.isna())).all()
    assert d[sfcn].notna().all().all(), "missing MRI embedding"
    return d, sfcn, fsr


def _cnn_proba(cfg, d, y, folds):
    """Out-of-fold probabilities of the from-scratch CNN (cached: training takes long)."""
    cache = cfg["mri"]["work"] / "cnn_oof_task1.npy"  # shortcut: stale if folds/scans/CNN change -> delete the file
    if not cache.exists():
        np.save(cache, mri.cnn_oof(mri.load_2mm(d, cfg["mri"]["work"]), y, folds, 3))
    return np.load(cache)


def task1(cfg, d, sfcn, fsr):
    """CN/MCI/Dementia: one GBM per arm on the same folds, then the rule layer. Writes the predictions CSV."""
    arms = {"tabular_only": TAB, "fs_volumes_only": FS, "mri_only_sfcn": sfcn, "mri_tabular": TAB + sfcn,
            "ref_tabular_fs_prototype_set": TAB + FS, "sens_demog_apoe": DEM, "sens_demog_apoe_mri": DEM + sfcn,
            "fs_regional_only": fsr, "fs_regional_tabular": TAB + fsr, "sens_demog_apoe_fs_regional": DEM + fsr}
    for k, cols in arms.items():
        assert not DX_DEFINING & set(cols), f"{k} uses diagnosis-defining features"
    y = d.DIAGNOSIS.values - 1
    folds = cv_folds(y)
    p = {k: cv_proba(d[cols], y, folds, GBM(random_state=SEED)) for k, cols in arms.items()}
    p["mri_only_cnn_scratch"] = _cnn_proba(cfg, d, y, folds)
    res = {k: {"balanced_acc": boot42(y, v, bacc), "macro_auc": boot42(y, v, macro_auc),
               "point": {"balanced_acc": bacc(y, v), "macro_auc": macro_auc(y, v)}} for k, v in p.items()}
    res["mri_only_cnn_scratch"]["label"] = ("FALLBACK: small 3D CNN trained from scratch per fold on 2 mm volumes, "
                                            "fixed 40 epochs, single seed")
    paired = {f"{a} minus {b}": {"balanced_acc": _paired(y, p[a], p[b], bacc),
                                 "macro_auc": _paired(y, p[a], p[b], macro_auc)}
              for a, b in [("mri_tabular", "tabular_only"), ("mri_only_sfcn", "fs_volumes_only"),
                           ("sens_demog_apoe_mri", "sens_demog_apoe"), ("mri_only_sfcn", "mri_only_cnn_scratch"),
                           ("fs_regional_tabular", "tabular_only"), ("fs_regional_only", "mri_only_sfcn"),
                           ("sens_demog_apoe_fs_regional", "sens_demog_apoe")]}

    reps = {k: [] for k in arms}
    for seed in range(SEED + 100, SEED + 100 + N_REP):  # how much do the numbers move with the split?
        for k, cols in arms.items():
            v = cv_proba(d[cols], y, cv_folds(y, seed), GBM(random_state=seed))
            reps[k].append((bacc(y, v), macro_auc(y, v)))

    rule_pred, rule_fired = rule_dx(d)
    rule_layer = {}
    for k in ("tabular_only", "mri_tabular"):  # mri_tabular last: its flags go to the predictions file
        final, flag, stats = rule_vs_ml(rule_pred, p[k].argmax(1), y)
        rule_layer[k] = {"rule_layer_balanced_acc": balanced_accuracy_score(y, final),
                         "rule_applicable": int((~np.isnan(rule_pred)).sum()),
                         "dementia_with_CDR_0.5": int(((d.DIAGNOSIS == 3) & (d.CDR == 0.5)).sum()), **stats}
    fused = p["mri_tabular"]
    d[["RID", "PTID", "image_id", "DX", "CDR", "MMSE"]].assign(
        ml_pred=label_name(fused.argmax(1)), ml_conf=fused.max(1), rule_pred=label_name(rule_pred),
        rule_fired=rule_fired, flag_disagree=flag, brain_age=d.BRAIN_AGE.round(1),
        p_dementia_tabular=p["tabular_only"][:, 2], p_dementia_mri_tabular=fused[:, 2]
    ).to_csv(cfg["dirs"]["predictions"] / "mri_pilot_task1_predictions.csv", index=False)
    return {"task1": res, "task1_paired_differences": paired,
            "task1_repeated_cv_5x5": {k: {"balanced_acc": ci(np.array(v)[:, 0]), "macro_auc": ci(np.array(v)[:, 1])}
                                      for k, v in reps.items()},
            "task1_confusion_mri_tabular": confusion_matrix(y, fused.argmax(1)).tolist(),
            "task1_rule_layer": rule_layer}


def task2(cfg, m, sfcn, fsr):
    """MCI -> dementia within 24 months on the pilot MCI. Writes the predictions CSV and the calibration figure.
    Logistic regression: GBM was starved at n=134 (tabular AUC 0.698 vs 0.785; scripts/mri_pilot_checks.py 3)."""
    arms = {"tabular_only": T2_TAB, "fs_volumes_only": FS, "mri_only_sfcn": sfcn, "mri_tabular": T2_TAB + sfcn,
            "fs_regional_only": fsr, "fs_regional_tabular": T2_TAB + fsr}
    y = m.CONV24.astype(int).values
    folds = cv_folds(y)
    p = {k: cv_proba(m[c], y, folds, lr())[:, 1] for k, c in arms.items()}
    p["mri_tabular_hybrid_rules"] = hybrid_proba(m, arms["mri_tabular"], y, folds, lr())
    calibration = {k: {"brier": brier_score_loss(y, v), "mean_predicted": float(v.mean()), "observed_rate": float(y.mean())}
                   for k, v in p.items()}  # before the rule score joins: it is a count, not a probability
    flags = oof_rule_flags(m, folds)
    p["rules_only_score"] = score = flags.sum(axis=1).values
    res = {"n": len(m), "converters": int(y.sum()), "stable": int((1 - y).sum()),
           "note": "134 MCI only: CIs are wide; treat as a feasibility check.",
           "model": "logistic regression (median impute, standardise, L2 C=0.1); Task 1 stays GBM",
           "features_tabular": T2_TAB,
           "auc": {k: {**boot42(y, v, roc_auc_score), "point": roc_auc_score(y, v)} for k, v in p.items()},
           "mri_tabular_minus_tabular_auc": _paired(y, p["mri_tabular"], p["tabular_only"], roc_auc_score),
           "fs_regional_tabular_minus_tabular_auc": _paired(y, p["fs_regional_tabular"], p["tabular_only"], roc_auc_score),
           "conversion_rate_by_rule_score": conversion_by_score(score, y),
           "sensitivity_at_80pct_specificity": {k: {**boot42(y, v, sens_at_spec80), "point": sens_at_spec80(y, v)}
                                                for k, v in p.items()},
           "calibration": calibration}

    reps = {k: [] for k in arms}
    for seed in range(SEED + 100, SEED + 100 + N_REP):  # does the ranking survive a different split?
        for k, cols in arms.items():
            reps[k].append(roc_auc_score(y, cv_proba(m[cols], y, cv_folds(y, seed), lr())[:, 1]))
    rcv = {k: {"auc": ci(v), "per_seed": np.round(v, 3).tolist()} for k, v in reps.items()}
    rcv["mri_tabular_minus_tabular_per_seed"] = np.round(
        np.array(reps["mri_tabular"]) - np.array(reps["tabular_only"]), 3).tolist()

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for k in ("tabular_only", "mri_tabular"):
        fr, mp = calibration_curve(y, p[k], n_bins=5, strategy="quantile")
        ax.plot(mp, fr, "o-", label=k)
    ax.set(title="Pilot Task 2 (134 MCI), out-of-fold", xlabel="predicted probability", ylabel="observed fraction")
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg["dirs"]["figures"] / "mri_pilot_task2_calibration.png", dpi=150)
    plt.close(fig)
    m[["RID", "PTID", "image_id", "CONV24"]].assign(
        p_tabular=p["tabular_only"], p_mri_tabular=p["mri_tabular"], rule_score=score,
        rules_fired=flags.apply(lambda r: "; ".join(r.index[r == 1]), axis=1)
    ).to_csv(cfg["dirs"]["predictions"] / "mri_pilot_task2_predictions.csv", index=False)
    return {"task2": res, "task2_repeated_cv_5x5": rcv}


def run(cfg, tab, qc, emb):
    d, sfcn, fsr = load_pilot(cfg, tab, emb)
    reg_corr = d[["image_id"]].merge(qc, on="image_id", how="left").reg_corr
    res = {"NOTE": "PILOT, n=402 (134 CN / 134 MCI / 134 Dementia, ADNI1-era T1). Class-balanced by design, so "
                   "balanced accuracy/AUC are not comparable to the 2,946-participant prototype and not population "
                   "estimates. CIs: percentile bootstrap (1000) over participants of out-of-fold predictions.",
           "n": len(d), "dx_counts": d.DX.value_counts().to_dict(), "phase_counts": d.PHASE.value_counts().to_dict(),
           "missing_rate": d[TAB + FS].isna().mean().round(3).to_dict(),
           "features": {"tabular": TAB, "fs_volumes": FS, "mri": f"{len(sfcn) - 1} frozen SFCN embedding dims + "
                        "SFCN brain age", "sens_demog_apoe": DEM,
                        "fs_regional": f"{len(fsr)} ComBat FreeSurfer regional measures (ADSP_PHC_T1_FS, nearest scan "
                                       f"<=180 d; {int(d[fsr].isna().all(axis=1).sum())} participants without)"},
           "leakage_checks": {"one_row_per_participant": True, "folds_split_by": "participant (RID)",
                              "excluded_from_task1_models": sorted(DX_DEFINING),
                              "caveat": "ADNI1 entry criteria also used Logical Memory II, which feeds the MEM "
                                        "composite, and FAQ/ADAS13 track severity: tabular arms remain partly "
                                        "circular. The sens_demog_apoe arms avoid all cognitive tests."},
           "mri_qc": {"registration_corr_to_template": {"min": float(reg_corr.min()), "p05": float(reg_corr.quantile(.05)),
                                                        "median": float(reg_corr.median())},
                      "lowest_5_registration_corr": reg_corr.nsmallest(5).round(3).tolist(),  # no IDs: JSON is committed
                      "sfcn_brain_age_vs_age_r": float(np.corrcoef(d.BRAIN_AGE, d.AGE)[0, 1]),
                      "sfcn_brain_age_gap_mean_by_dx": (d.BRAIN_AGE - d.AGE).groupby(d.DX).mean().round(2).to_dict(),
                      "sfcn_note": "SFCN age bins are 42-82 y (UK Biobank); ADNI participants up to ~90 y saturate."},
           **task1(cfg, d, sfcn, fsr),
           **task2(cfg, d[d.CONV24.notna()].reset_index(drop=True), sfcn, fsr)}
    (cfg["dirs"]["metrics"] / "mri_pilot_results.json").write_text(json.dumps(res, indent=2, default=float))
    return res
