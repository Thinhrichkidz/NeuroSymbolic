import pandas as pd

from .config import load_config


def rd(path, **kw):
    return pd.read_csv(path, low_memory=False, **kw)


def load_baseline():
    """The merged one-row-per-participant table written by pipeline.run."""
    return rd(load_config()["dirs"]["processed"] / "adni_baseline_merged.csv")


def load_mci():
    """The 940 MCI with a known 24-month outcome (Task 2)."""
    df = load_baseline()
    mci = df[df.CONV24.notna()].reset_index(drop=True)
    assert len(mci) == 940, len(mci)
    return mci


def pilot_subset(mci):
    """The 134 of them that are in the MRI pilot."""
    pilot = mci[mci.RID.isin(rd(load_config()["mri"]["pilot_list"]).RID)].reset_index(drop=True)
    assert len(pilot) == 134, len(pilot)
    return pilot


def clean(s):  # ADNI missing codes are negative numbers
    s = pd.to_numeric(s, errors="coerce")
    return s.where(s >= 0)


def attach(df, path, cols, phase_col="PHASE", numeric=True):
    """Join feature columns on RID + PHASE, taking the 'bl' row, else the 'sc' row (most tests are done at screening)."""
    t = rd(path)
    t = t.rename(columns={phase_col: "PHASE"})[["RID", "PHASE", "VISCODE2"] + cols]
    t = t[t.VISCODE2.isin(["bl", "sc"]) & t.RID.notna()].copy()
    t["RID"] = t.RID.astype(int)
    t = t.sort_values(["RID", "PHASE", "VISCODE2"]).drop_duplicates(["RID", "PHASE"])  # 'bl' sorts before 'sc'
    t = t.drop(columns="VISCODE2")
    if numeric:
        for c in cols:
            t[c] = clean(t[c])
    return df.merge(t, on=["RID", "PHASE"], how="left")
