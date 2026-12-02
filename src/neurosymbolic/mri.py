"""MRI modality (pilot): link scans -> HD-BET skull-strip -> ANTs affine to MNI152 -> 1 mm and 2 mm volumes -> embeddings.

Needs the MRI environment (requirements-mri.txt: torch, antspyx, hd-bet, nilearn). Every step caches to cfg['mri']['work'],
so a rerun only processes scans that are missing.
"""
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

# FSL MNI152 grids. SFCN was trained on UK Biobank T1s linearly registered to the 1 mm grid, centre-cropped to 160x192x160.
GRID_1MM = ((182, 218, 182), np.array([[-1, 0, 0, 90], [0, 1, 0, -126], [0, 0, 1, -72], [0, 0, 0, 1]], float))
SFCN_CROP = (160, 192, 160)
SFCN_AGE_BINS = np.arange(42, 82) + 0.5  # 40 one-year bins, 42-82 y (Peng et al. 2021)


# ---------------------------------------------------------------- linking
def scan_table(scan_dir, pilot_list):
    """One row per scan: image_id, PTID, RID, DX_BL, CONV24, path. Fails loudly if the 1:1 link is broken."""
    files = sorted(Path(scan_dir).glob("ADNI/*/*/*/*/*.nii"))
    s = pd.DataFrame({"path": [str(f) for f in files],
                      "image_id": [re.search(r"_I(\d+)\.nii$", f.name).group(1) for f in files],
                      "PTID_dir": [f.relative_to(scan_dir).parts[1] for f in files]})
    pl = pd.read_csv(pilot_list, dtype={"Image ID": str}).rename(columns={"Subject ID": "PTID", "Image ID": "image_id"})
    t = s.merge(pl, on="image_id", how="outer", indicator=True)
    bad = t[t._merge != "both"]
    assert bad.empty, f"scans/pilot list do not match 1:1:\n{bad[['image_id', 'PTID', '_merge']]}"
    assert (t.PTID == t.PTID_dir).all() and t.RID.is_unique and t.image_id.is_unique
    return t.drop(columns=["_merge", "PTID_dir"]).sort_values("RID").reset_index(drop=True)


# ---------------------------------------------------------------- skull strip (HD-BET, GPU)
def _to_gz(a):
    src, dst = a
    nib.save(nib.load(src), dst)


def skull_strip(tab, work):
    """HD-BET v2 (no test-time augmentation) on every scan not yet done. Output: bet/<id>.nii.gz brain, <id>_bet mask."""
    native, bet = Path(work) / "native", Path(work) / "bet"
    native.mkdir(parents=True, exist_ok=True); bet.mkdir(parents=True, exist_ok=True)
    todo = [i for i in tab.image_id if not (bet / f"{i}.nii.gz").exists()]
    if not todo:
        return
    jobs = [(p, str(native / f"{i}.nii.gz")) for p, i in zip(tab.path, tab.image_id)
            if i in todo and not (native / f"{i}.nii.gz").exists()]
    with ProcessPoolExecutor(12) as ex:
        list(ex.map(_to_gz, jobs))
    batch = Path(work) / "bet_todo"  # HD-BET takes a folder; give it only the missing scans
    shutil.rmtree(batch, ignore_errors=True); batch.mkdir()
    for i in todo:
        os.link(native / f"{i}.nii.gz", batch / f"{i}.nii.gz")
    exe = Path(sys.executable).with_name("hd-bet")
    subprocess.run([str(exe), "-i", str(batch), "-o", str(bet), "-device", "cuda", "--disable_tta", "--save_bet_mask"],
                   check=True, stdout=subprocess.DEVNULL)
    shutil.rmtree(batch)
    missing = [i for i in todo if not (bet / f"{i}.nii.gz").exists()]
    assert not missing, f"HD-BET produced no output for {missing}"


# ---------------------------------------------------------------- registration (ANTs affine, CPU)
def template(work):
    """MNI152 (nilearn's bundled 2009 template x brain mask) resampled onto the FSL 1 mm grid."""
    out = Path(work) / "mni152_brain_1mm.nii.gz"
    if not out.exists():
        from nilearn import datasets, image
        t, m = datasets.load_mni152_template(resolution=1), datasets.load_mni152_brain_mask(resolution=1)
        brain = image.math_img("t * (m > 0)", t=t, m=m)
        image.resample_img(brain, target_affine=GRID_1MM[1], target_shape=GRID_1MM[0],
                           interpolation="continuous").to_filename(out)
    return out


def _register(a):
    iid, bet_path, tmpl_path, out1, out2 = a
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "2"
    import ants
    fixed, moving = ants.image_read(str(tmpl_path)), ants.image_read(str(bet_path))
    reg = ants.registration(fixed=fixed, moving=moving, type_of_transform="Affine")
    w = reg["warpedmovout"]
    v = w.numpy(); v[v < 0] = 0
    f = fixed.numpy(); m = f > 0
    qc = float(np.corrcoef(v[m], f[m])[0, 1])  # similarity to template inside the MNI brain mask
    np.save(out1, v.astype(np.float16))
    v2 = ants.resample_image(w, (2, 2, 2), use_voxels=False, interp_type=0).numpy()
    np.save(out2, np.clip(v2, 0, None).astype(np.float16))
    return {"image_id": iid, "reg_corr": qc, "shape_2mm": "x".join(map(str, v2.shape))}


def register_all(tab, work, workers=16):
    """Affine-register each skull-stripped brain to MNI152. Saves reg1mm/<id>.npy (182x218x182) and reg2mm/<id>.npy."""
    work = Path(work); tmpl = template(work)
    (work / "reg1mm").mkdir(exist_ok=True); (work / "reg2mm").mkdir(exist_ok=True)
    qc_path = work / "registration_qc.csv"
    old = pd.read_csv(qc_path, dtype={"image_id": str}) if qc_path.exists() else pd.DataFrame(columns=["image_id"])
    jobs = [(i, work / "bet" / f"{i}.nii.gz", tmpl, work / "reg1mm" / f"{i}.npy", work / "reg2mm" / f"{i}.npy")
            for i in tab.image_id if i not in set(old.image_id) or not (work / "reg2mm" / f"{i}.npy").exists()]
    if jobs:
        with ProcessPoolExecutor(workers) as ex:
            new = pd.DataFrame(list(ex.map(_register, jobs)))
        old = pd.concat([old[~old.image_id.isin(new.image_id)], new])
        old.to_csv(qc_path, index=False)
    return old


# ---------------------------------------------------------------- pretrained encoder: SFCN (UK Biobank brain age)
def _sfcn():
    import torch.nn as nn

    def block(i, o, pool):
        k, p = (3, 1) if pool else (1, 0)
        layers = [nn.Conv3d(i, o, kernel_size=k, padding=p), nn.BatchNorm3d(o)]
        return nn.Sequential(*(layers + ([nn.MaxPool3d(2, stride=2)] if pool else []) + [nn.ReLU()]))

    class SFCN(nn.Module):  # same layer names as github.com/ha-ha-ha-han/UKBiobank_deep_pretrain dp_model/sfcn.py
        def __init__(self, ch=(32, 64, 128, 256, 256, 64), out=40):
            super().__init__()
            self.feature_extractor = nn.Sequential()
            for n, (i, o) in enumerate(zip((1,) + ch[:-1], ch)):
                self.feature_extractor.add_module(f"conv_{n}", block(i, o, pool=n < len(ch) - 1))
            self.classifier = nn.Sequential()
            self.classifier.add_module("average_pool", nn.AvgPool3d([5, 6, 5]))
            self.classifier.add_module("dropout", nn.Dropout(0.5))
            self.classifier.add_module(f"conv_{len(ch)}", nn.Conv3d(ch[-1], out, kernel_size=1))
    return SFCN()


def _crop(v, shape):
    s = [(a - b) // 2 for a, b in zip(v.shape, shape)]
    return v[s[0]:s[0] + shape[0], s[1]:s[1] + shape[1], s[2]:s[2] + shape[2]]


def sfcn_embed(tab, work, weights):
    """Frozen SFCN: 64-d embedding (global mean of the last conv layer) + predicted brain age. No training on our labels."""
    import torch
    out = Path(work) / "sfcn_embeddings.csv"
    if out.exists():
        e = pd.read_csv(out, dtype={"image_id": str})
        if set(tab.image_id) <= set(e.image_id):
            return e
    sd = torch.load(weights, map_location="cpu", weights_only=True)  # weights_only: refuses pickled code
    sd = {k.removeprefix("module."): v for k, v in sd.items()}
    net = _sfcn(); net.load_state_dict(sd); net.eval().cuda()
    rows = []
    with torch.no_grad():
        for iid in tab.image_id:
            v = np.load(Path(work) / "reg1mm" / f"{iid}.npy").astype(np.float32)
            v = _crop(v / v.mean(), SFCN_CROP)  # UKB example: image / mean, centre crop
            x = torch.from_numpy(np.ascontiguousarray(v))[None, None].cuda()
            f = net.feature_extractor(x)
            p = torch.softmax(net.classifier(f).flatten(1), 1).cpu().numpy()[0]
            emb = f.mean(dim=(2, 3, 4)).cpu().numpy()[0]
            rows.append({"image_id": iid, "BRAIN_AGE": float(p @ SFCN_AGE_BINS),
                         **{f"SFCN_{k:02d}": float(z) for k, z in enumerate(emb)}})
    e = pd.DataFrame(rows); e.to_csv(out, index=False)
    return e


# ---------------------------------------------------------------- fallback: small 3D CNN trained from scratch
def load_2mm(tab, work):
    """(n, 1, D, H, W) float16, z-scored inside the brain."""
    vs = []
    for iid in tab.image_id:
        v = np.load(Path(work) / "reg2mm" / f"{iid}.npy").astype(np.float32)
        m = v > 0
        vs.append(np.where(m, (v - v[m].mean()) / v[m].std(), 0).astype(np.float16))
    return np.stack(vs)[:, None]


def cnn_oof(X, y, folds, n_class, seed=42, epochs=40, batch=8):
    """FALLBACK small 3D CNN (4 conv blocks, ~0.1M params), trained per fold from scratch with a fixed epoch count
    (no early stopping, so the test fold is never used for tuning). Returns out-of-fold class probabilities."""
    import torch
    import torch.nn as nn

    def net():
        b = lambda i, o: [nn.Conv3d(i, o, 3, padding=1), nn.BatchNorm3d(o), nn.ReLU(), nn.MaxPool3d(2)]
        return nn.Sequential(*b(1, 8), *b(8, 16), *b(16, 32), *b(32, 64), nn.AdaptiveAvgPool3d(1), nn.Flatten(),
                             nn.Dropout(0.5), nn.Linear(64, n_class))

    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    Xg = torch.from_numpy(X).cuda(); yg = torch.from_numpy(y).long().cuda()
    p = np.zeros((len(y), n_class))
    for tr, te in folds:
        m = net().cuda(); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-3)
        w = torch.tensor(len(tr) / (n_class * np.bincount(y[tr], minlength=n_class)), dtype=torch.float32).cuda()
        for _ in range(epochs):
            m.train()
            for b in np.array_split(rng.permutation(tr), max(1, len(tr) // batch)):
                xb = Xg[b].float()
                if rng.random() < 0.5:
                    xb = xb.flip(2)  # left-right flip (axis 0 of the volume)
                loss = nn.functional.cross_entropy(m(xb), yg[b], weight=w)
                opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            p[te] = torch.cat([torch.softmax(m(Xg[c].float()), 1) for c in np.array_split(te, 8)]).cpu().numpy()
    return p
