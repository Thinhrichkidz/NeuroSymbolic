"""Build one Markdown results report for the write-up from the saved outputs (no model fitting here).

Reads outputs/metrics/*.json and outputs/logs/05_checks_*.log (printed by scripts/mri_pilot_checks.py),
writes outputs/report/results_report.md. Contains only aggregate numbers: no participant IDs or rows.
Run after the pipelines: python scripts/make_report.py
"""
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M, LOGS, OUT = ROOT / "outputs/metrics", ROOT / "outputs/logs", ROOT / "outputs/report/results_report.md"
R = json.loads((M / "results.json").read_text())
P = json.loads((M / "mri_pilot_results.json").read_text())
CP = json.loads((M / "cross_phase_results.json").read_text())
CR = json.loads((M / "cross_phase_reg_results.json").read_text())


def f(x, d=3):
    return "n/a" if x is None else f"{x:.{d}f}"


def ci(m, d=3):  # {"mean"/"point", "ci95"} -> "0.759 [0.720, 0.796]"
    v = m.get("point", m.get("mean")) if isinstance(m, dict) else m
    lo, hi = m["ci95"] if isinstance(m, dict) else (None, None)
    return f"{f(v, d)} [{f(lo, d)}, {f(hi, d)}]" if lo is not None else f(v, d)


def pci(v):  # [point, lo, hi] -> text
    return f"{f(v[0])} [{f(v[1])}, {f(v[2])}]"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def conv(cr):
    return table(["rules fired", "n", "converted (%)"], [[k, v["n"], f(100 * v["rate"], 0)] for k, v in cr.items()])


U = R["uncertainty"]
bs, rcv = U["bootstrap_seed42"], U["repeated_cv_5x5"]
t1, t2 = R["task1"], R["task2"]
s = []
w = s.append

w(f"# Results report: explainable neuro-symbolic models for dementia prediction (ADNI)\n\n"
  f"Generated {date.today().isoformat()} by `scripts/make_report.py` from `outputs/metrics/*.json`. "
  "All numbers come from code that was run; run `bash scripts/rerun_all.sh` to refresh. "
  "Aggregate results only: ADNI data use agreement forbids sharing participant-level data.\n")

w("## 1. Framework and what each part shows\n\n"
  "| framework part | implemented as | evidence in this report |\n|---|---|---|\n"
  "| Neural component | gradient-boosted trees (GBM, `HistGradientBoostingClassifier`); logistic regression for small-n Task 2 | sections 3, 5 |\n"
  "| Symbolic component | hand-written clinical rules (CDR/MMSE cohort rules; FAQ >= 9, APOE4, hippocampal atrophy, memory composite, MMSE <= 26 risk rules) | 3.2, 3.4 |\n"
  "| Neuro-symbolic link | rules check each ML prediction, flag disagreements; rule score added as model input (hybrid) | 3.3, 3.4, 5.3 |\n"
  "| Explainability | permutation importance vs rule features | 3.5 |\n"
  "| Clinical decision support | risk + rules fired + flags (per-participant CSVs, kept private) | 3.4 |\n")

w("## 2. Data and methods (short)\n\n"
  f"- ADNI (LONI IDA download 24 Nov 2026). One row per participant at baseline (`bl`, else `sc`). "
  f"n = {R['n_participants']:,}: CN {R['dx_counts']['CN']:,} / MCI {R['dx_counts']['MCI']:,} / Dementia {R['dx_counts']['Dementia']:,}. "
  "Phases: " + ", ".join(f"{k} {v}" for k, v in R["phase_counts"].items()) + ".\n"
  "- Features: age, sex, education, APOE4 count, MMSE, CDR global, CDR-SB, FAQ, ADAS-13, memory/executive/language/"
  "visuospatial composites (ADSP-PHC), hippocampus/ICV and ventricles/ICV (FreeSurfer, scan within 180 days of baseline).\n"
  "- Task 1: baseline diagnosis CN / MCI / Dementia. Task 2: MCI to dementia within 24 months "
  f"(converter = dementia at any visit <= 24 m; stable = no dementia with follow-up >= 22 m; n = {t2['n']}, {t2['converters']} converters / {t2['stable']} stable).\n"
  "- Validation: 5-fold stratified CV split by participant (seed 42); 1000x percentile bootstrap 95% CIs over out-of-fold "
  "predictions; 5x reseeded CV; Brier score; train-on-early-phase / test-on-later-phase checks.\n"
  "- Missing data rate at baseline: " + ", ".join(f"{k} {f(100*v,1)}%" for k, v in R["missing_rate_baseline"].items() if v) + ".\n")

w("## 3. Main prototype (2,946 participants)\n\n### 3.1 Task 1, baseline diagnosis (GBM)\n\n" + table(
    ["model", "balanced acc [95% CI]", "macro AUC [95% CI]", "5x reseeded CV bacc / AUC"],
    [["ML, all features (circular: CDR/MMSE define diagnosis)", ci(bs["task1_all_features"]["balanced_acc"]), ci(bs["task1_all_features"]["macro_auc"]),
      f"{f(rcv['t1_all']['balanced_acc']['mean'])} / {f(rcv['t1_all']['macro_auc']['mean'])}"],
     ["ML without CDR + MMSE (honest ML number)", ci(bs["task1_without_CDR_MMSE"]["balanced_acc"]), ci(bs["task1_without_CDR_MMSE"]["macro_auc"]),
      f"{f(rcv['t1_no']['balanced_acc']['mean'])} / {f(rcv['t1_no']['macro_auc']['mean'])}"],
     ["Rule layer R1-R4 (CDR/MMSE)", ci(bs["task1_rule_layer"]["balanced_acc"]), "-", "-"]]) +
  "\n\nPoint estimates (single CV): all features bacc " + f(t1["all_features"]["balanced_acc"]) + ", AUC " + f(t1["all_features"]["macro_auc"]) +
  "; without CDR+MMSE bacc " + f(t1["without_CDR_MMSE"]["balanced_acc"]) + ", AUC " + f(t1["without_CDR_MMSE"]["macro_auc"]) +
  "; rules bacc " + f(t1["rule_layer"]["balanced_acc"]) + ".\n\n"
  "Confusion matrix, ML without CDR+MMSE (rows true, columns predicted; CN, MCI, Dementia):\n\n" +
  table(["true \\ pred", "CN", "MCI", "Dementia"], [[n, *r] for n, r in zip(["CN", "MCI", "Dementia"], t1["confusion_ml_without_CDR_MMSE"])]) + "\n")

c = t1["consistency"]
w("### 3.2 Rule layer (symbolic)\n\nR1 CDR = 0 -> CN; R2 CDR >= 1 -> Dementia; R3 CDR = 0.5 & MMSE <= 23 -> Dementia; R4 CDR = 0.5 & MMSE >= 24 -> MCI. "
  f"Applicable to {t1['rule_layer']['rule_applicable']:,} / {R['n_participants']:,}. Known weakness: "
  f"{t1['rule_layer']['dementia_with_CDR_0.5']} dementia participants have CDR 0.5.\n\n"
  f"### 3.3 Neuro-symbolic consistency check\n\nML (without CDR/MMSE) disagrees with the rules for {c['disagreements']} participants "
  f"({f(100*c['disagreement_rate'],1)}%). Among flagged cases the rule is right {f(100*c['rule_correct_when_flagged'],1)}% and ML "
  f"{f(100*c['ml_correct_when_flagged'],1)}%. This is circular: R1-R4 use CDR/MMSE, which define the ADNI diagnosis, "
  "while the ML model is denied them. The fair comparison follows.\n\n"
  "**Non-circular rule layer (no CDR/MMSE/CDR-SB).** NIA-AA logic: cognitive impairment = domain composite z <= cut-off vs "
  "CN norms of the training fold; functional impairment = FAQ >= 9. No impairment -> CN; impairment -> MCI; impairment + "
  "FAQ >= 9 -> Dementia; otherwise defer to ML. Variants fixed in advance; same participant folds as ML.\n")
nc = {k: v for k, v in t1["rule_layer_no_CDR_MMSE"].items() if k != "note"}
w(table(["variant", "applicable", "bacc with ML fallback [95% CI]", "rule minus ML [95% CI]", "flags", "rule / ML right when flagged"],
        [[k, v["rule_applicable"], pci([v["with_ML_fallback"]["balanced_acc"], *v["with_ML_fallback"]["ci"]["ci95"]]),
          ci(v["with_ML_fallback"]["diff_vs_ML"]), v["consistency"]["disagreements"],
          f"{f(100*v['consistency']['rule_correct_when_flagged'],1)}% / {f(100*v['consistency']['ml_correct_when_flagged'],1)}%"]
         for k, v in nc.items()]) +
  "\n\nWith a fair rule layer, rules are about 5 points worse than ML and, when they disagree, ML is right about twice as often. "
  "The rule layer's defensible value is explanation and the Task 2 risk score, not accuracy.\n")

w("### 3.4 Task 2, MCI to dementia within 24 months\n\n" + table(
    ["model", "AUC [95% CI]", "5x reseeded CV AUC"],
    [["Rules only (rule score)", ci(bs["task2_rules_only"]["auc"]), f(rcv["t2_rules"]["auc"]["mean"])],
     ["GBM", ci(bs["task2_gbm"]["auc"]), f(rcv["t2_gbm"]["auc"]["mean"])],
     ["Hybrid (GBM + rule flags)", ci(bs["task2_hybrid"]["auc"]), f(rcv["t2_hybrid"]["auc"]["mean"])]]) +
  f"\n\nPoint AUC: rules {f(t2['auc_rules_only'])}, GBM {f(t2['auc_gbm'])}, hybrid {f(t2['auc_hybrid'])}. "
  f"Brier: Task 2 GBM {f(U['brier']['Task 2: MCI->dementia 24m (GBM)'])}; Task 1 dementia-vs-rest {f(U['brier']['Task 1: dementia vs rest (ML w/o CDR+MMSE)'])}.\n\n"
  "Conversion rate by number of risk rules fired (monotone dose-response; supports the rules as an explanation):\n\n" + conv(t2["conversion_rate_by_rule_score"]) + "\n")

w("### 3.5 Explainability: model importance vs rule features (Task 2 GBM)\n\nPermutation importance, AUC drop on training data "
  "(rule features in bold):\n\n" + table(["feature", "AUC drop"], [[f"**{k}**" if k in {"FAQ", "MEM", "HIPPO_ICV", "APOE4", "MMSE"} else k, f(v, 4)]
                                          for k, v in t2["permutation_importance_train_auc_drop"].items()]) + "\n")

w("## 4. Generalisation across ADNI phases (train early, test later; Task 1 without CDR/MMSE)\n\n")
rows = []
for sc, v in CP.items():
    if not sc.startswith("task1_"):
        continue
    for ph, r in v.items():
        if isinstance(r, dict) and "n" in r and "ml_balanced_acc" in r:
            rows.append([" + ".join(v["train_phases"]), ph, r["n"], pci(r["ml_balanced_acc"]), pci(r["ml_macro_auc"]), pci(r["rule_balanced_acc"]),
                         f"{r['flagged']} ({f(100*r['rule_correct_when_flagged'],0)}% / {f(100*r['ml_correct_when_flagged'],0)}%)"])
w(table(["train", "test", "n", "ML bacc", "ML macro AUC", "rule bacc", "flags (rule / ML right)"], rows) + "\n\n")
rows = [[" + ".join(v["train_phases"]), "Task 2", r["n"], f"{r['converters']} conv.", pci(r["auc_rules_only"]), pci(r["auc_gbm"])]
        for k, v in CP.items() if k.startswith("task2_") for ph, r in v.items() if isinstance(r, dict) and "auc_gbm" in r]
w("Task 2 across phases (AUC):\n\n" + table(["train", "task", "n test", "converters", "rules AUC", "GBM AUC"], rows) + "\n\n")
w("Overfitting vs phase shift: same splits with regularised GBMs (configs fixed in advance). Train bacc / test bacc on ADNI4 "
  "(trained on ADNI1+GO+2+3), and 5-fold CV inside pooled data and inside ADNI4:\n\n" + table(
    ["GBM config", "train bacc", "ADNI4 test bacc", "CV pooled bacc / AUC", "CV within ADNI4 bacc / AUC"],
    [[k, f(v["train_ADNI1_GO_2_3"]["train_balanced_acc"]), pci(v["train_ADNI1_GO_2_3"]["ADNI4"]["ml_balanced_acc"]),
      " / ".join(map(f, v["cv_pooled_all_phases"])), " / ".join(map(f, v["cv_within_ADNI4"]))] for k, v in CR.items() if k != "note"]) +
  "\n\nThe CDR/MMSE rule layer stays at about 0.89-0.92 balanced accuracy in every later phase, while the ML model drops "
  "(the rules use the diagnosis-defining scores, so their stability is partly circular); "
  "regularisation removes the perfect training fit but barely moves test accuracy, so the drop is mostly phase shift, not overfitting.\n")

T1, PD, T2 = P["task1"], P["task1_paired_differences"], P["task2"]
names1 = {"tabular_only": "Tabular only (age, sex, educ, APOE4, FAQ, ADAS13, 4 composites)", "fs_volumes_only": "FreeSurfer 2 volumes only",
          "fs_regional_only": "FreeSurfer 192 regional measures only", "mri_only_sfcn": "MRI only: frozen SFCN embedding + brain age",
          "mri_only_cnn_scratch": "MRI only: 3D CNN from scratch (fallback)", "mri_tabular": "SFCN + tabular (fused)",
          "fs_regional_tabular": "FS regional + tabular", "ref_tabular_fs_prototype_set": "Tabular + 2 FS volumes (prototype set)",
          "sens_demog_apoe": "Demographics + APOE4", "sens_demog_apoe_mri": "Demographics + APOE4 + SFCN",
          "sens_demog_apoe_fs_regional": "Demographics + APOE4 + FS regional"}
rc1 = P["task1_repeated_cv_5x5"]
w(f"## 5. MRI pilot (n = {P['n']}, ADNI1 T1, class-balanced 134/134/134; NOT comparable to section 3)\n\n{P['NOTE']}\n\n"
  "Pipeline: HD-BET skull strip, ANTs affine to MNI152, frozen SFCN (UK Biobank brain age, Peng et al. 2021) 64-d embedding. "
  f"Registration correlation to template: min {f(P['mri_qc']['registration_corr_to_template']['min'],2)}, median "
  f"{f(P['mri_qc']['registration_corr_to_template']['median'],2)}. SFCN brain age vs age r = {f(P['mri_qc']['sfcn_brain_age_vs_age_r'],2)}; "
  "brain-age gap by group " + ", ".join(f"{k} {v}" for k, v in P["mri_qc"]["sfcn_brain_age_gap_mean_by_dx"].items()) +
  " y (no disease signal; likely domain shift).\n\n"
  f"Leakage control: CDR, CDR-SB, MMSE excluded from every Task 1 arm. Caveat: {P['leakage_checks']['caveat']}\n\n"
  "### 5.1 Task 1 arms (GBM)\n\n" + table(["arm", "balanced acc [95% CI]", "macro AUC [95% CI]", "5x CV bacc"],
    [[n, ci(T1[k]["balanced_acc"]), ci(T1[k]["macro_auc"]), f(rc1[k]["balanced_acc"]["mean"]) if k in rc1 else "-"] for k, n in names1.items() if k in T1]) + "\n\n")
w("Paired bootstrap differences (balanced acc; p = share of bootstrap samples <= 0):\n\n" + table(
    ["comparison", "bacc diff [95% CI]", "p", "AUC diff [95% CI]"],
    [[k, ci(v["balanced_acc"]), f(v["balanced_acc"]["p_boot_le_0"]), ci(v["macro_auc"])] for k, v in PD.items()]) + "\n\n")
rl = P["task1_rule_layer"]
w("Rule layer on the pilot: " + "; ".join(
    f"{k}: {v['disagreements']} flags ({f(100*v['disagreement_rate'],1)}%), rule right {f(100*v['rule_correct_when_flagged'],1)}% vs ML {f(100*v['ml_correct_when_flagged'],1)}%"
    for k, v in rl.items()) + f". Rule layer balanced acc {f(rl['mri_tabular']['rule_layer_balanced_acc'])} (circular, uses CDR/MMSE).\n\n")
names2 = {"tabular_only": "Tabular (incl. CDR/MMSE)", "fs_volumes_only": "FS 2 volumes", "fs_regional_only": "FS regional", "mri_only_sfcn": "SFCN only",
          "mri_tabular": "Tabular + SFCN", "fs_regional_tabular": "Tabular + FS regional", "mri_tabular_hybrid_rules": "Tabular + SFCN + rule flags",
          "rules_only_score": "Rules only"}
rc2, sens, cal = P["task2_repeated_cv_5x5"], T2["sensitivity_at_80pct_specificity"], T2["calibration"]
w(f"### 5.2 Task 2 on {T2['n']} MCI ({T2['converters']} converters / {T2['stable']} stable), {T2['model']}\n\n" + table(
    ["arm", "AUC [95% CI]", "5x CV AUC", "sensitivity at 80% spec. [95% CI]", "Brier"],
    [[n, ci(T2["auc"][k]), f(rc2[k]["auc"]["mean"]) if k in rc2 else "-", ci(sens[k], 2), f(cal[k]["brier"]) if k in cal else "-"]
     for k, n in names2.items() if k in T2["auc"]]) +
  f"\n\nPaired vs tabular: + SFCN {ci(T2['mri_tabular_minus_tabular_auc'])}; + FS regional {ci(T2['fs_regional_tabular_minus_tabular_auc'])}. "
  f"Per-seed SFCN gain: {rc2['mri_tabular_minus_tabular_per_seed']}. Sensitivity threshold set on the same out-of-fold predictions (mildly optimistic).\n\n"
  "Conversion rate by rules fired (pilot MCI):\n\n" + conv(T2["conversion_rate_by_rule_score"]) + "\n")

w("### 5.3 Follow-up checks (`scripts/mri_pilot_checks.py`, raw printed output)\n\n")
for k, t in [(1, "CN vs Dementia only"), (2, "A-priori AD-signature regions (9 features)"), (3, "Logistic regression vs GBM")]:
    p = LOGS / f"05_checks_{k}.log"
    body = "\n".join(l for l in p.read_text(errors="replace").splitlines() if "warn" not in l.lower() and "cores" not in l) if p.exists() else "(log missing: rerun)"
    w(f"**Check {k}: {t}**\n\n```\n{body.strip()}\n```\n\n")

w("## 6. Key findings (for discussion)\n\n"
  "1. Cognitive and functional tests dominate diagnosis; removing CDR+MMSE drops balanced accuracy from about 0.91 to 0.73-0.74 (2,946 participants).\n"
  "2. CDR/MMSE rules look strong and stable (about 0.89-0.92 balanced accuracy in every later ADNI phase, while ML trained on earlier phases degrades), "
  "but they use the scores that define the ADNI diagnosis, so this is largely circular.\n"
  "3. A fair rule layer without CDR/MMSE (NIA-AA logic, section 3.3) is about 5 points worse than ML, and when they disagree ML is right about twice as often. "
  "The earlier 'rule right when flagged' result was due to circularity; the rule layer's value is explanation and the Task 2 risk score, not accuracy.\n"
  "4. For conversion, GBM beats rules alone by a moderate AUC margin; the hybrid adds no AUC, its value is the human-readable rationale. Conversion rate rises monotonically with rules fired.\n"
  "5. Top model features for conversion (FAQ, ADAS-13, memory composite, hippocampus) overlap with the rule features.\n"
  "6. MRI pilot: a generic pretrained brain-age CNN (SFCN) carries little disease signal on ADNI1; interpretable FreeSurfer regional measures are better. "
  "MRI adds signal only when no cognitive tests are used; with them, MRI adds nothing measurable at n = 402 / 134.\n\n")
w("## 7. Limitations (state in any write-up)\n\n"
  "- Internal cross-validation only on one research cohort (ADNI, US); no external or Australian clinical validation.\n"
  "- CDR/MMSE define the ADNI diagnosis, so 'all features' and rule-layer Task 1 numbers are circular; composites and FAQ/ADAS also track severity.\n"
  "- Hippocampus and memory-composite rule cut-offs are tertiles of the same sample (mild optimism); FAQ >= 9 and MMSE <= 26 are conventional cut-offs.\n"
  "- MRI pilot is small and class-balanced by design; Task 2 there has only 134 MCI, so CIs are wide.\n"
  "- SFCN was trained on UK Biobank (3T, ages 42-82); ADNI1 is mostly 1.5T and older, so its weakness is likely domain shift.\n"
  "- CSF amyloid/tau is about 58% missing and not used; ATN framework not yet implemented.\n"
  "- Permutation importance computed on training data; SHAP and per-patient rule traces not yet done.\n\n")
w("## 8. Figures (in `outputs/figures/`)\n\n" + "\n".join(f"- `{p.name}`" for p in sorted((ROOT / "outputs/figures").glob("*.png"))) +
  "\n\npilot_fig1: Task 1 arms with 95% CI; pilot_fig2: Task 2 arms (AUC + CI); pilot_fig3: Task 2 ROC; pilot_fig4: conversion rate by rules fired; "
  "proto_fig_rule_score: conversion rate by rules fired (prototype MCI); calibration.png: prototype calibration; mri_pilot_task2_calibration.png: pilot Task 2 calibration.\n")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(s), encoding="utf-8")
assert "RID" not in OUT.read_text(encoding="utf-8").replace("(RID)", "")  # no participant identifiers in the report
print(f"wrote {OUT}")
