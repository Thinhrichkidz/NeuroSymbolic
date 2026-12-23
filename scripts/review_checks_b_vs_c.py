"""Follow-up checks for review_log.md rounds 1 and 2 (R1-01 to R1-08, R2-01 to R2-03). Exploratory: added after the main results were known.
Aggregates only, no participant IDs. Same folds, models and bootstrap as compare_b_vs_c.py.
Usage: python scripts/review_checks_b_vs_c.py -> outputs/metrics/review_checks_b_vs_c.json"""
import json

import amyloid_b_vs_c as amy
import numpy as np
import pandas as pd
import pyreadr
from compare_b_vs_c import C_ADJUST, CONCEPTS, ROOT, adjust, cv_arms, paired_stats, repeated_auc  # also puts src/ on the path
from neurosymbolic.config import load_config
from neurosymbolic.evaluate import boot, boot_diff, ci, diff_samples
from neurosymbolic.load import load_mci, pilot_subset, rd
from neurosymbolic.merge import _nearest_scan, build_baseline
from neurosymbolic.models import ALL, SEED, cv_folds, lr
from neurosymbolic.rules import rule_flags
from joblib import Parallel, delayed
from scipy import special  # not "import logit": a ufunc in __main__ cannot be sent to the parallel workers
from sklearn.metrics import roc_auc_score

B, LR15, LR5, STAGE2 = "B rules, 5 (score)", "Neural LR", "LR, 5 raw concepts", "Second stage without rules"
PAIRS = [(C_ADJUST, B), (C_ADJUST, LR15), (LR5, B), (LR15, LR5), (C_ADJUST, STAGE2), (STAGE2, LR15)]
C6, C5, N, NA = "C + amyloid rule only", "C base (neural + base rules)", "Neural", "Neural+A (amyloid feature)"
B6, B5 = "B + amyloid rule", "B base rules"
RAW = load_config()["raw"]


def stage2(d, y, seed=SEED):
    """C-adjust refitted with no rules (intercept + slope), out of fold."""
    p = np.zeros(len(y))
    for tr, te in cv_folds(y, seed):
        none = np.zeros((len(tr), 0)), np.zeros((len(te), 0))
        p[te] = adjust(ALL, d.iloc[tr], d.iloc[te], y[tr], *none, seed)[0]
    return p


def arms(d, y, seed=SEED):
    """cv_arms plus two extra arms: LR on the 5 raw concepts, and C-adjust refitted with no rules."""
    oof, _ = cv_arms(d, y, seed)
    oof[LR5], oof[STAGE2] = np.zeros(len(y)), stage2(d, y, seed)
    for tr, te in cv_folds(y, seed):
        dtr, dte = d.iloc[tr], d.iloc[te]
        oof[LR5][te] = lr().fit(dtr[CONCEPTS], y[tr]).predict_proba(dte[CONCEPTS])[:, 1]
    return oof


def summary(d, y=None):
    y = d.CONV24.astype(int).values if y is None else y
    rng, oof = np.random.default_rng(SEED), arms(d, y)
    keep = [C_ADJUST, STAGE2, LR15, "Neural GBM", LR5, B]
    return {"n": len(y), "converters": int(y.sum()), "hippo_available": int(d.HIPPO_ICV.notna().sum()),
            "auc": {k: {"point": float(roc_auc_score(y, oof[k])), **boot(rng, y, oof[k], roc_auc_score)} for k in keep},
            "brier": {k: float(np.mean((oof[k] - y) ** 2)) for k in keep if k != B},
            "paired": paired_stats(rng, y, oof, PAIRS)}


def gaps(gap, before_event):
    """gap = scan date - baseline in days; before_event = scan made before the first dementia record (True if none)."""
    return {"n": len(gap), "after_baseline": int((gap > 0).sum()), "more_than_30_days_after": int((gap > 30).sum()),
            "max_days_after": int(gap.max()), "on_or_after_first_dementia_record": int((~before_event).sum())}


def adjust_parts(d, y, seed):
    """C-adjust logit = slope part (b0 + w0*first logit) + rule sum. Out of fold: first logit, slope part, rule sum, flag count."""
    n = len(y)
    first, slope, rules, flags = (np.zeros(n) for _ in range(4))
    for tr, te in cv_folds(y, seed):
        dtr, dte = d.iloc[tr], d.iloc[te]
        ftr, fte = rule_flags(dtr, dtr), rule_flags(dte, dtr)
        pc, w = adjust(ALL, dtr, dte, y[tr], ftr, fte, seed)
        first[te] = lr().fit(dtr[ALL], y[tr]).decision_function(dte[ALL])
        rules[te], flags[te] = fte.values @ w[1:], fte.sum(axis=1)
        slope[te] = special.logit(pc) - rules[te]  # b0 + w0 * first logit: the score with the rule terms switched off
    return first, slope, rules, flags


def fold_mean_auc(y, p, seed):
    """Mean of the AUCs inside each test fold: scores from different folds are never compared."""
    return float(np.mean([roc_auc_score(y[te], p[te]) for _, te in cv_folds(y, seed)]))


def rules_on_off(d, y):
    """R2-01. Same fitted C-adjust models with and without their rule terms, plus the AUC inside each fold.
    Inside a fold b0 + w0*first logit (w0 > 0) keeps the order of the first logit, so only rule terms can change that AUC."""
    first, slope, rules, _ = adjust_parts(d, y, SEED)
    p = {"first_score": first, "rule_terms_off": slope, "c_adjust": slope + rules,
         "second_stage_refitted_without_rules": stage2(d, y)}
    within = {k: fold_mean_auc(y, v, SEED) for k, v in p.items()}
    assert abs(within["first_score"] - within["rule_terms_off"]) < 1e-9
    seeds = []
    for s in range(SEED, SEED + 5):
        f, sl, r, _ = adjust_parts(d, y, s)
        seeds.append(fold_mean_auc(y, sl + r, s) - fold_mean_auc(y, f, s))
    return {"auc_pooled": {k: float(roc_auc_score(y, v)) for k, v in p.items()}, "auc_mean_within_folds": within,
            "rule_terms_on_minus_off": boot_diff(np.random.default_rng(SEED), y, slope + rules, slope, roc_auc_score),
            "within_fold_change_seeds_42_46": seeds}


def pet_matched(d, y):
    """R2-02, without cognitive tests. LR on the exact values of B's three concepts, and C with PET as an input
    instead of a rule while the base rules and the adjustment stage stay the same."""
    three, a_cols = ["APOE4", "HIPPO_ICV", "AMY"], amy.NOCOG + ["AMY"]
    keep = ["APOE4>=1", "Hippocampus/ICV low (bottom tertile)"]
    lr3, lr7, b3, c_rule, c_input = "LR, 3 concepts", "LR, 6 inputs + PET", "B, 3 rules", "C, PET as rule", "C, PET as input"
    pairs = [(b3, lr3), (b3, lr7), (lr7, lr3), (c_rule, c_input)]

    def oof(seed):
        o = {k: np.zeros(len(y)) for k in (lr3, lr7, b3, c_rule, c_input)}
        for tr, te in cv_folds(y, seed):
            dtr, dte = d.iloc[tr], d.iloc[te]
            ftr, fte = rule_flags(dtr, dtr)[keep], rule_flags(dte, dtr)[keep]
            f3tr, f3te = ftr.assign(A=dtr.AMY), fte.assign(A=dte.AMY)
            o[b3][te] = f3te.sum(axis=1)
            for k, cols in ((lr3, three), (lr7, a_cols)):
                o[k][te] = lr().fit(dtr[cols], y[tr]).predict_proba(dte[cols])[:, 1]
            o[c_rule][te] = adjust(amy.NOCOG, dtr, dte, y[tr], f3tr, f3te, seed)[0]
            o[c_input][te] = adjust(a_cols, dtr, dte, y[tr], ftr, fte, seed)[0]
        return o
    o = oof(SEED)
    return {"n": len(y), "converters": int(y.sum()), "auc": {k: float(roc_auc_score(y, v)) for k, v in o.items()},
            # a fresh generator per pair: every difference uses the same participant draws
            "paired": {f"{a} - {b}": boot_diff(np.random.default_rng(SEED), y, o[a], o[b], roc_auc_score) for a, b in pairs},
            "repeated_cv_mean_auc": repeated_auc(y, oof)}


def pet_mode(d, y, mode):
    """Paired PET differences and out-of-fold scores for one input set (mode as in amyloid_b_vs_c.py)."""
    amy.FEATS = ALL if mode == "all" else amy.NOCOG
    amy.KEEP_RULES = None if mode == "all" else ["APOE4>=1", "Hippocampus/ICV low (bottom tertile)"]
    oof = amy.cv(d, y, SEED)
    return paired_stats(np.random.default_rng(SEED), y, oof, [(B6, B5), (C6, C5), (C6, NA), (NA, N)]), oof


def gain(y, oof, a, b):
    return diff_samples(np.random.default_rng(SEED), y, oof[a], oof[b], roc_auc_score)


def decompose(d, y, seed):
    """Shares and turnover for the whole adjustment and for the rule sum alone."""
    n = len(y)
    first, slope, rules, flags = adjust_parts(d, y, seed)
    final = slope + rules

    def turnover(a):
        k = int(0.2 * n)
        return 1 - len(set(np.argsort(-a)[:k]) & set(np.argsort(-final)[:k])) / k
    zero = flags == 0
    return {"var_ratio_adjustment": np.var(final - first) / np.var(final), "var_ratio_rule_sum": np.var(rules) / np.var(final),
            "corr_rule_sum_first_logit": np.corrcoef(rules, first)[0, 1], "mean_rule_sum_logit": rules.mean(),
            "max_abs_rule_sum_logit": np.abs(rules).max(), "top20_turnover_adjustment": turnover(first),
            "top20_turnover_rule_sum": turnover(slope), "zero_flags_n": int(zero.sum()),
            "zero_flags_moved_up": int((final[zero] > first[zero]).sum()),
            "jaccard_n": int(((flags >= 1) & (flags <= 4)).sum()), "five_flags_n": int((flags == 5).sum())}


if __name__ == "__main__":
    mci = load_mci()
    mci["BL_DATE"] = pd.to_datetime(mci.BL_DATE)
    y = mci.CONV24.astype(int).values
    pilot = pilot_subset(mci)
    out = {}

    # ---- R1-01: scan dates relative to baseline
    dx = rd(RAW["dxsum"])
    dx["EXAMDATE"] = pd.to_datetime(dx.EXAMDATE, errors="coerce")
    fu = dx[dx.DIAGNOSIS.isin([1, 2, 3]) & dx.EXAMDATE.notna()].merge(mci[["RID", "BL_DATE"]], on="RID")
    fu["days"] = (fu.EXAMDATE - fu.BL_DATE).dt.days
    first_dem = fu[(fu.DIAGNOSIS == 3) & (fu.days > 0)].groupby("RID").days.min()
    fs = rd(RAW["freesurfer"], usecols=["RID", "PHC_SCANDATE"]).dropna()
    fs = pd.DataFrame({"RID": fs.RID.astype("int64"), "SCAN": pd.to_datetime(fs.PHC_SCANDATE)})
    scan = _nearest_scan(mci[["RID", "BL_DATE"]], fs.assign(SCAN_DATE=fs.SCAN)).dropna(subset="SCAN_DATE")
    gap = (scan.SCAN_DATE - scan.BL_DATE).dt.days
    pet = amy.load()
    pet = pet[pet.AMY.notna()].reset_index(drop=True)
    out["scan_timing"] = {"mri": gaps(gap, gap < scan.RID.map(first_dem).fillna(np.inf)),
                          "pet": gaps(pet.gap, pet.gap < pet.RID.map(first_dem).fillna(np.inf))}
    # days from the baseline diagnosis to the test visit used by load.attach
    out["test_visit_days_after_baseline"] = {}
    for name, path in [(k, RAW[k]) for k in ("cdr", "mmse", "faq", "adas", "cognitive_composites")]:
        t = rd(path).rename(columns={"COLPROT": "PHASE", "EXAMDATE": "VISDATE"})
        t = t[t.VISCODE2.isin(["bl", "sc"]) & t.RID.notna()].astype({"RID": "int64"})
        t = t.sort_values(["RID", "PHASE", "VISCODE2"]).drop_duplicates(["RID", "PHASE"])
        g = mci.merge(t[["RID", "PHASE", "VISDATE"]], on=["RID", "PHASE"])
        g["gap"] = (pd.to_datetime(g.VISDATE, errors="coerce") - g.BL_DATE).dt.days
        event, g = g.gap >= g.RID.map(first_dem), g.gap.dropna()
        out["test_visit_days_after_baseline"][name] = {"n": len(g), "after": int((g > 0).sum()),
                                                       "more_than_30": int((g > 30).sum()), "max": int(g.max()),
                                                       "on_or_after_first_dementia_record": int(event.sum())}
    strict = build_baseline(RAW, "backward")
    strict = strict[strict.CONV24.notna()].reset_index(drop=True)
    assert (strict.RID == mci.RID).all() and (strict.CONV24.values == y).all()

    # ---- R1-06: outcome definition
    last = fu.groupby("RID").days.max()
    follow = mci.RID.map(last).values
    late = mci.RID.map(first_dem).between(731, 790).values
    full = mci[(y == 1) | (follow >= 730)].reset_index(drop=True)
    petb = amy.load(max_gap=0)
    petb = petb[petb.AMY.notna()].reset_index(drop=True)
    petb = petb.drop(columns=["HIPPO_ICV", "VENT_ICV"]).merge(strict[["RID", "HIPPO_ICV", "VENT_ICV"]], on="RID")
    yl, yp, ypb = (d.CONV24.astype(int).values for d in (pilot, pet, petb))
    pets = {"pet_main": (pet, yp), "pet_and_mri_on_or_before_baseline": (petb, ypb)}
    jobs = {("sum", i): (summary, *j) for i, j in enumerate(
        [(mci, None), (pilot, None), (strict, None), (full, None), (mci, np.where(late, 1, y))])}
    jobs |= {("dec", name, s): (decompose, d, yy, SEED + s) for name, d, yy in
             [("940_MCI", mci, y), ("134_pilot_MCI", pilot, yl)] for s in range(5)}
    jobs |= {("pet", name, mode): (pet_mode, *dy, mode) for name, dy in pets.items() for mode in ("all", "nocog")}
    jobs |= {("r2", "rules_on_off_940"): (rules_on_off, mci, y), ("r2", "rules_on_off_pilot"): (rules_on_off, pilot, yl),
             ("r2", "pet_matched"): (pet_matched, pet, yp), ("r2", "pet_matched_on_or_before_baseline"): (pet_matched, petb, ypb)}
    done = dict(zip(jobs, Parallel(12)(delayed(f)(*args) for f, *args in jobs.values())))  # every job seeds its own draws
    out["main"], out["pilot"], out["mri_on_or_before_baseline"], full_fu, to_790 = (done["sum", i] for i in range(5))
    out["outcome"] = {"stable_last_follow_up_670_to_729": int(((y == 0) & (follow < 730)).sum()),
                      "stable_with_dementia_day_731_to_790": int(((y == 0) & late).sum()),
                      "stable_followed_730_days_or_more": full_fu,
                      "dementia_counted_to_day_790": to_790,
                      # R2-03: negatives of the day-790 row whose last diagnosis visit is earlier than day 790
                      "day_790_negatives": int(((y == 0) & ~late).sum()),
                      "day_790_negatives_last_follow_up_before_790": int(((y == 0) & ~late & (follow < 790)).sum()),
                      "day_790_negatives_last_follow_up_before_730": int(((y == 0) & ~late & (follow < 730)).sum())}

    # ---- R1-03, R1-04, R1-07: what the adjustment does (seeds 42-46, as explain_b_vs_c.py)
    out["adjustment"] = {}
    for name in ("940_MCI", "134_pilot_MCI"):
        runs = [done["dec", name, s] for s in range(5)]
        out["adjustment"][name] = {k: {"mean": float(np.mean([r[k] for r in runs])), "per_seed": [float(r[k]) for r in runs]}
                                   for k in runs[0]}
    tr, _ = cv_folds(y)[0]
    s = rule_flags(mci.iloc[tr], mci.iloc[tr]).sum(axis=1).values
    n3, k3, prior = int((s == 3).sum()), int(y[tr][s == 3].sum()), float(y[tr].mean())
    out["b_risk_example_first_training_fold"] = {"n_3_rules": n3, "converters": k3, "prior": prior, "observed": k3 / n3,
                                                 "smoothed": (k3 + 2 * prior) / (n3 + 2)}

    # ---- R1-05, R1-08 and PET timing
    raw = list(pyreadr.read_r(ROOT / "data/raw/adni/merged/ADNIMERGE2/data/ADSP_PHC_PET_Amyloid_Simple.rda").values())[0]
    raw = raw.assign(PHC_SCANDATE=pd.to_datetime(raw.PHC_SCANDATE, errors="coerce"))
    raw["gap"] = (raw.PHC_SCANDATE - raw.RID.map(mci.set_index("RID").BL_DATE)).dt.days
    used = pet[["RID", "gap", "AMY"]].merge(raw[["RID", "gap", "PHC_CENTILOIDS", "PHC_TRACER", "PHC_AMYLOID_STATUS"]],
                                            on=["RID", "gap"]).drop_duplicates("RID")
    has_cl = used.dropna(subset="PHC_CENTILOIDS")  # a missing centiloid value cannot confirm or contradict the status
    cl, pos = has_cl.PHC_CENTILOIDS, has_cl.AMY == 1
    out["pet_status_vs_25_centiloids"] = {
        "n": len(used), "missing_centiloid": len(used) - len(has_cl), "mismatch": int(((cl >= 25) != pos).sum()),
        "highest_negative": float(cl[~pos].max()), "lowest_positive": float(cl[pos].min()),
        "tracers": used.PHC_TRACER.value_counts().to_dict()}
    for name, (d, yy) in pets.items():
        out[name] = {"n": len(d), "converters": int(yy.sum()), "all": done["pet", name, "all"][0], "nocog": done["pet", name, "nocog"][0]}
        # difference of changes: (gain without cognitive tests) - (gain with them), same participants, folds and draws
        g = Parallel(4)(delayed(gain)(yy, done["pet", name, m][1], *ab) for ab in ((B6, B5), (C6, C5)) for m in ("nocog", "all"))
        out[name]["gain_nocog_minus_gain_all"] = {"B": ci(g[0] - g[1]), "C": ci(g[2] - g[3])}
    out["round2"] = {k: done["r2", k] for t, *rest in jobs if t == "r2" for k in rest}

    main_saved = json.loads((ROOT / "outputs/metrics/b_vs_c_task2.json").read_text())["940_MCI"]
    assert abs(out["main"]["auc"][C_ADJUST]["mean"] - main_saved["arms"][C_ADJUST]["auc"]["mean"]) < 0.001, "main result moved"
    (ROOT / "outputs/metrics/review_checks_b_vs_c.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=1, default=float))
