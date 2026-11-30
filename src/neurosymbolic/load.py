import pandas as pd


def rd(path, **kw):
    return pd.read_csv(path, low_memory=False, **kw)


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
