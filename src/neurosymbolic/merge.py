"""Build the one-row-per-participant baseline table and the 24-month conversion label."""
import numpy as np
import pandas as pd

from .load import attach, clean, rd

LABELS = {1: "CN", 2: "MCI", 3: "Dementia"}


def label_name(pred):
    """Class index 0/1/2 (NaN = no prediction) -> CN/MCI/Dementia."""
    return pd.Series(pred).add(1).map(LABELS).values


def _nearest_scan(df, fs, direction="nearest"):
    """Attach the columns of the FreeSurfer scan (RID, SCAN date, ...) nearest BL_DATE, at most 180 days away.
    direction="backward" keeps only scans made on or before BL_DATE."""
    return pd.merge_asof(df.astype({"RID": "int64"}).sort_values("BL_DATE"), fs.sort_values("SCAN"), left_on="BL_DATE",
                         right_on="SCAN", by="RID", direction=direction, tolerance=pd.Timedelta(days=180)).drop(columns="SCAN")


def build_baseline(raw, scan_direction="nearest"):
    """raw: dict of file paths from config. Returns the merged baseline DataFrame."""
    dx = rd(raw["dxsum"])
    dx["EXAMDATE"] = pd.to_datetime(dx["EXAMDATE"], errors="coerce")
    dx = dx[dx.DIAGNOSIS.isin([1, 2, 3]) & dx.EXAMDATE.notna()].copy()
    dx["DIAGNOSIS"] = dx.DIAGNOSIS.astype(int)

    # One baseline row per participant: the diagnosis recorded at 'bl' (earliest if repeated across phases).
    base = dx[dx.VISCODE2 == "bl"].copy()
    df = (base.sort_values(["RID", "EXAMDATE"]).drop_duplicates("RID")
          [["RID", "PTID", "PHASE", "VISCODE2", "EXAMDATE", "DIAGNOSIS"]]
          .rename(columns={"EXAMDATE": "BL_DATE"}))

    df = attach(df, raw["cdr"], ["CDGLOBAL", "CDRSB"])
    df = attach(df, raw["mmse"], ["MMSCORE"])
    df = attach(df, raw["faq"], ["FAQTOTAL"])
    df = attach(df, raw["adas"], ["TOTAL13"])
    df = attach(df, raw["cognitive_composites"], ["PHC_MEM", "PHC_EXF", "PHC_LAN", "PHC_VSP"], phase_col="COLPROT",
                numeric=False)  # composites are z-scores: negatives are real values

    # demographics: first record per participant
    dem = rd(raw["ptdemog"])
    dem = dem.dropna(subset=["RID"]).assign(RID=lambda d: d.RID.astype(int))
    dem["BIRTH"] = pd.to_datetime(dem.PTDOBYY, errors="coerce").dt.year
    dem = (dem.sort_values("VISDATE").groupby("RID")
           .agg(BIRTH=("BIRTH", "first"), SEX_RAW=("PTGENDER", "first"), EDUC=("PTEDUCAT", "first")).reset_index())
    dem["EDUC"] = clean(dem.EDUC)
    df = df.merge(dem, on="RID", how="left")
    df["AGE"] = (df.BL_DATE - pd.to_datetime(df.BIRTH.astype("Int64").astype(str) + "-07-01",
                                             errors="coerce")).dt.days / 365.25
    df["MALE"] = (df.SEX_RAW == 1).astype(float).where(df.SEX_RAW.notna())

    # APOE4 allele count from genotype like '3/4'
    apoe = rd(raw["apoe"]).dropna(subset=["RID", "GENOTYPE"]).drop_duplicates("RID")
    apoe["APOE4"] = apoe.GENOTYPE.astype(str).str.count("4")
    df = df.merge(apoe.assign(RID=apoe.RID.astype(int))[["RID", "APOE4"]], on="RID", how="left")

    # FreeSurfer (ComBat-harmonised) scan nearest to baseline within 180 days
    fs = rd(raw["freesurfer"], usecols=[
        "RID", "PHC_SCANDATE", "EstimatedTotalIntraCranialVol_combat", "Left_Hippocampus_combat",
        "Right_Hippocampus_combat", "Left_Lateral_Ventricle_combat", "Right_Lateral_Ventricle_combat"])
    fs = fs.dropna(subset=["RID", "PHC_SCANDATE"]).assign(RID=lambda d: d.RID.astype(int),
                                                          SCAN=lambda d: pd.to_datetime(d.PHC_SCANDATE))
    icv = fs.EstimatedTotalIntraCranialVol_combat
    fs["HIPPO_ICV"] = (fs.Left_Hippocampus_combat + fs.Right_Hippocampus_combat) / icv * 1000
    fs["VENT_ICV"] = (fs.Left_Lateral_Ventricle_combat + fs.Right_Lateral_Ventricle_combat) / icv * 1000
    fs = fs[["RID", "SCAN", "HIPPO_ICV", "VENT_ICV"]].astype({"RID": "int64"})
    df = _nearest_scan(df, fs, scan_direction).sort_values("RID").reset_index(drop=True)

    df = df.rename(columns={"CDGLOBAL": "CDR", "MMSCORE": "MMSE", "FAQTOTAL": "FAQ", "TOTAL13": "ADAS13",
                            "PHC_MEM": "MEM", "PHC_EXF": "EXF", "PHC_LAN": "LAN", "PHC_VSP": "VSP"})
    df["DX"] = df.DIAGNOSIS.map(LABELS)

    # MCI -> dementia within 24 months label
    fu = dx.merge(df[["RID", "BL_DATE"]], on="RID")
    fu["days"] = (fu.EXAMDATE - fu.BL_DATE).dt.days
    fu = fu[fu.days > 0]
    conv = fu[(fu.DIAGNOSIS == 3) & (fu.days <= 730)].groupby("RID").size().rename("n_dem")
    last = fu.groupby("RID").days.max().rename("last_fu")
    df = df.merge(last, on="RID", how="left").merge(conv, on="RID", how="left")
    df["CONV24"] = np.nan
    mci = df.DX == "MCI"
    df.loc[mci & (df.n_dem > 0), "CONV24"] = 1
    df.loc[mci & df.n_dem.isna() & (df.last_fu >= 22 * 30.44), "CONV24"] = 0
    return df.drop(columns=["n_dem", "BIRTH", "SEX_RAW"])


def fs_regions(raw, base):
    """All ComBat-harmonised FreeSurfer regional measures as FSR_* columns, from the scan nearest the baseline visit.
    Volumes are divided by ICV (x1000); thickness (mm) and the
    *_to_eTIV ratios are kept as they are. One row per base RID."""
    fs = rd(raw["freesurfer"]).dropna(subset=["RID", "PHC_SCANDATE"])
    icv = fs.EstimatedTotalIntraCranialVol_combat
    cols = [c for c in fs.columns if c.endswith("_combat") and c != "EstimatedTotalIntraCranialVol_combat"]
    out = pd.DataFrame({"FSR_" + c.removesuffix("_combat"):
                        fs[c] if ("thickness" in c or "_to_eTIV" in c) else fs[c] / icv * 1000 for c in cols})
    out["RID"], out["SCAN"] = fs.RID.astype("int64"), pd.to_datetime(fs.PHC_SCANDATE)
    return _nearest_scan(base[["RID", "BL_DATE"]], out).drop(columns="BL_DATE")
