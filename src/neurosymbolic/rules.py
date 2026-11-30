"""Symbolic layer: hand-written clinical rules and the rule scores/rationales they produce."""
import pandas as pd


def rule_dx(r):
    """Task 1. Return (label 0/1/2 or None, rule id). Cohort definitions from ADNI (CDR + MMSE)."""
    c, m = r.CDR, r.MMSE
    if pd.isna(c): return None, "no_CDR"
    if c == 0: return 0, "R1 CDR=0 -> CN"
    if c >= 1: return 2, "R2 CDR>=1 -> Dementia"
    if pd.isna(m): return None, "no_MMSE"
    if m <= 23: return 2, "R3 CDR=0.5 & MMSE<=23 -> Dementia"
    return 1, "R4 CDR=0.5 & MMSE>=24 -> MCI"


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
