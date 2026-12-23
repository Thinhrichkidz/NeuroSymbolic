"""Cross-phase check of Framework B vs C on Task 2: train on earlier ADNI phases, test on later ones.
Same train/test groups as run_cross_phase.py task2, same arms as compare_b_vs_c.py (rule cut-offs from training phases only).
Not external validation: same study, different enrolment phases. Writes outputs/metrics/cross_phase_b_vs_c.json."""
import json

import numpy as np
from compare_b_vs_c import C_ADJUST, ROOT, arm_stats, arms_for_fold, paired_stats, print_stats  # also puts src/ on the path
from neurosymbolic.load import load_mci
from neurosymbolic.models import SEED

PAIRS = [(C_ADJUST, "B rules, 5 (score)"), (C_ADJUST, "Neural LR"), ("B rules, 5 (score)", "Neural LR"),
         ("C feature (LR + flags)", "Neural LR")]
SETUPS = {"train ADNI1": (["ADNI1"], {"ADNI2": ["ADNI2"], "GO_3_4_pooled": ["ADNIGO", "ADNI3", "ADNI4"]}),
          "train ADNI1+GO+2": (["ADNI1", "ADNIGO", "ADNI2"], {"ADNI3_4_pooled": ["ADNI3", "ADNI4"]})}

t2 = load_mci()
rng, res = np.random.default_rng(SEED), {}
for sname, (train_phases, tests) in SETUPS.items():
    tr = t2[t2.PHASE.isin(train_phases)].reset_index(drop=True)
    ytr = tr.CONV24.astype(int).values
    for tname, test_phases in tests.items():
        te = t2[t2.PHASE.isin(test_phases)].reset_index(drop=True)
        y = te.CONV24.astype(int).values
        assert len(np.unique(y)) == 2, f"{tname}: one class only"
        scores, _ = arms_for_fold(tr, te, ytr, SEED, len(tr))
        r = {"n_train": len(tr), "converters_train": int(ytr.sum()), "n_test": len(te), "converters_test": int(y.sum()),
             "arms": arm_stats(rng, y, scores), "paired": paired_stats(rng, y, scores, PAIRS)}
        res[f"{sname} -> {tname}"] = r
        print_stats(f"{sname} -> {tname}: train n={len(tr)} ({ytr.sum()} conv), test n={len(te)} ({y.sum()} conv)", r)
(ROOT / "outputs" / "metrics" / "cross_phase_b_vs_c.json").write_text(json.dumps(res, indent=2))
