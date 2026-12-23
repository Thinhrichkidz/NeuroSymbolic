from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]  # project root, independent of the working directory


def load_config(path=None):
    """Read config/paths.yaml -> {'dirs': {name: Path}, 'raw': {name: Path}, 'mri': {name: Path}} (all absolute)."""
    c = yaml.safe_load(open(path or ROOT / "config" / "paths.yaml", encoding="utf-8"))
    dirs = {k: ROOT / v for k, v in c["dirs"].items()}
    return {"dirs": dirs, "raw": {k: dirs["raw_adni"] / v for k, v in c["raw_files"].items()},
            "mri": {k: ROOT / v for k, v in c["mri"].items()}}
