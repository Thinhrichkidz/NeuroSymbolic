"""Symbolic layer: hand-written clinical rules and the rule scores/rationales they produce."""
import numpy as np
import pandas as pd


def rule_dx(d):
    """Task 1 rules, cohort definitions from ADNI (CDR + MMSE) -> (pred 0/1/2 or NaN, rule id). First match wins."""
    conds = [d.CDR.isna(), d.CDR == 0, d.CDR >= 1, d.MMSE.isna(), d.MMSE <= 23]
    pred = np.select(conds, [np.nan, 0, 2, np.nan, 2], 1)
    rid = np.select(conds, ["no_CDR", "R1 CDR=0 -> CN", "R2 CDR>=1 -> Dementia", "no_MMSE",
                            "R3 CDR=0.5 & MMSE<=23 -> Dementia"], "R4 CDR=0.5 & MMSE>=24 -> MCI")
    return pred, rid


# Task 1 WITHOUT CDR/MMSE/CDRSB (the diagnosis-defining scores). Logic of the NIA-AA clinical criteria
# (Albert 2011 MCI, McKhann 2011 dementia): no cognitive impairment -> CN; impairment with preserved function -> MCI;
# impairment + functional impairment -> Dementia. Functional impairment = FAQ >= 9 (Pfeffer 1982; verify).
# Cognitive impairment = domain composite z <= cut-off vs CN norms of the TRAINING fold, in >= k domains.
# Variants fixed in advance (not tuned on the outcome): (domains, z cut-off, k).
DOMAINS = ["MEM", "EXF", "LAN", "VSP"]
NC_VARIANTS = {
    "petersen": (DOMAINS, -1.5, 1),             # primary: any domain >= 1.5 SD below norms (Petersen 2004)
    "jak_bondi": (DOMAINS, -1.0, 2),            # > 1 SD in >= 2 domains, adapted from Jak 2009 / Bondi 2014
    "petersen_no_MEM": (DOMAINS[1:], -1.5, 1),  # MEM contains Logical Memory, itself an ADNI entry criterion
}


def cn_norms(tr):
    """Mean/SD of the domain composites in the CN participants of the training rows."""
    cn = tr.loc[tr.DIAGNOSIS == 1, DOMAINS]
    return cn.mean(), cn.std()


def rule_dx_nc(d, norms, variant):
    """Non-circular Task 1 rules -> (pred 0/1/2 or NaN, rule id). NaN = no rule applies (ML fallback).
    Missing domain counts as not impaired; needs FAQ and all but one domain."""
    doms, zc, k = NC_VARIANTS[variant]
    mu, sd = norms
    z = (d[doms] - mu[doms]) / sd[doms]
    enough = (z.notna().sum(axis=1) >= len(doms) - 1) & d.FAQ.notna()
    cog, fun = (z <= zc).sum(axis=1) >= k, d.FAQ >= 9
    conds = [~enough, cog & fun, cog, ~fun]  # left over: normal cognition + FAQ>=9 -> conflict, no rule
    pred = np.select(conds, [np.nan, 2, 1, 0], np.nan)
    rid = np.select(conds, ["N0 missing data", "N2 cognitive impairment & FAQ>=9 -> Dementia",
                            "N3 cognitive impairment & FAQ<9 -> MCI", "N1 no cognitive impairment & FAQ<9 -> CN"],
                    "N4 no cognitive impairment but FAQ>=9 -> conflict, defer")
    return pred, rid


# Task 2 risk rules. Tertile cut-offs are learned inside each training fold (see rule_flags).
RULES = {
    "APOE4>=1": lambda d, c: d.APOE4 >= 1,
    "Hippocampus/ICV low (bottom tertile)": lambda d, c: d.HIPPO_ICV <= c["hippo"],
    "FAQ>=9": lambda d, c: d.FAQ >= 9,
    "Memory composite low (bottom tertile)": lambda d, c: d.MEM <= c["mem"],
    "MMSE<=26": lambda d, c: d.MMSE <= 26,
}


def rule_flags(d, tr):
    """0/1 flag per rule for rows d, with tertile cut-offs computed on the training rows tr."""
    c = {"hippo": tr.HIPPO_ICV.quantile(1 / 3), "mem": tr.MEM.quantile(1 / 3)}
    return pd.DataFrame({k: f(d, c).astype(float) for k, f in RULES.items()}, index=d.index)


def oof_rule_flags(d, folds):
    """rule_flags for every row, cut-offs from the training fold only. A missing feature counts as rule not fired."""
    return pd.concat([rule_flags(d.iloc[te], d.iloc[tr]) for tr, te in folds]).loc[d.index]


def conversion_by_score(score, y):
    """Observed conversion rate at each number of fired rules."""
    return {str(int(s)): {"rate": float(y[score == s].mean()), "n": int((score == s).sum())} for s in np.unique(score)}
