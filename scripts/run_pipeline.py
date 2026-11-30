"""Single entry point: python scripts/run_pipeline.py [path/to/paths.yaml]"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neurosymbolic.pipeline import run  # noqa: E402

if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1] if len(sys.argv) > 1 else None), indent=2, default=float))
