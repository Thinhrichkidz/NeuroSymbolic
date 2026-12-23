# Results report: explainable neuro-symbolic models for dementia prediction (ADNI)

Generated 2026-12-23 by `scripts/make_report.py` from `outputs/metrics/*.json`. All numbers come from code that was run; run `bash scripts/rerun_all.sh` to refresh. Aggregate results only: ADNI data use agreement forbids sharing participant-level data.

## 1. Framework and what each part shows

| framework part | implemented as | evidence in this report |
|---|---|---|
| Neural component | gradient-boosted trees (GBM, `HistGradientBoostingClassifier`); logistic regression for small-n Task 2 | sections 3, 5 |
| Symbolic component | hand-written clinical rules (CDR/MMSE cohort rules; FAQ >= 9, APOE4, hippocampal atrophy, memory composite, MMSE <= 26 risk rules) | 3.2, 3.4 |
| Neuro-symbolic link | rules check each ML prediction, flag disagreements; rule score added as model input (hybrid) | 3.3, 3.4, 5.3 |
| Explainability | permutation importance vs rule features | 3.5 |
| Clinical decision support | risk + rules fired + flags (per-participant CSVs, kept private) | 3.4 |

## 2. Data and methods (short)

- ADNI (LONI IDA download 24 Nov 2026). One row per participant at baseline (`bl`, else `sc`). n = 2,946: CN 1,196 / MCI 1,287 / Dementia 463. Phases: ADNI1 819, ADNI2 782, ADNI3 684, ADNI4 532, ADNIGO 129.
- Features: age, sex, education, APOE4 count, MMSE, CDR global, CDR-SB, FAQ, ADAS-13, memory/executive/language/visuospatial composites (ADSP-PHC), hippocampus/ICV and ventricles/ICV (FreeSurfer, scan within 180 days of baseline).
- Task 1: baseline diagnosis CN / MCI / Dementia. Task 2: MCI to dementia within 24 months (converter = dementia at any visit <= 24 m; stable = no dementia with follow-up >= 22 m; n = 940, 203 converters / 737 stable).
- Validation: 5-fold stratified CV split by participant (seed 42); 1000x percentile bootstrap 95% CIs over out-of-fold predictions; 5x reseeded CV; Brier score; train-on-early-phase / test-on-later-phase checks.
- Missing data rate at baseline: APOE4 3.2%, MMSE 0.1%, FAQ 0.9%, ADAS13 1.0%, MEM 2.2%, EXF 2.2%, LAN 2.1%, VSP 2.2%, HIPPO_ICV 12.1%, VENT_ICV 12.1%.

## 3. Main prototype (2,946 participants)

### 3.1 Task 1, baseline diagnosis (GBM)

| model | balanced acc [95% CI] | macro AUC [95% CI] | 5x reseeded CV bacc / AUC |
|---|---|---|---|
| ML, all features (circular: CDR/MMSE define diagnosis) | 0.911 [0.898, 0.924] | 0.985 [0.981, 0.988] | 0.913 / 0.986 |
| ML without CDR + MMSE (honest ML number) | 0.736 [0.717, 0.754] | 0.893 [0.883, 0.901] | 0.732 / 0.893 |
| Rule layer R1-R4 (CDR/MMSE) | 0.899 [0.885, 0.913] | - | - |

Point estimates (single CV): all features bacc 0.911, AUC 0.985; without CDR+MMSE bacc 0.736, AUC 0.892; rules bacc 0.899.

Confusion matrix, ML without CDR+MMSE (rows true, columns predicted; CN, MCI, Dementia):

| true \ pred | CN | MCI | Dementia |
|---|---|---|---|
| CN | 963 | 233 | 0 |
| MCI | 266 | 923 | 98 |
| Dementia | 1 | 145 | 317 |

### 3.2 Rule layer (symbolic)

R1 CDR = 0 -> CN; R2 CDR >= 1 -> Dementia; R3 CDR = 0.5 & MMSE <= 23 -> Dementia; R4 CDR = 0.5 & MMSE >= 24 -> MCI. Applicable to 2,945 / 2,946. Known weakness: 227 dementia participants have CDR 0.5.

### 3.3 Neuro-symbolic consistency check

ML (without CDR/MMSE) disagrees with the rules for 721 participants (24.5%). Among flagged cases the rule is right 89.3% and ML 10.3%. This is circular: R1-R4 use CDR/MMSE, which define the ADNI diagnosis, while the ML model is denied them. The fair comparison follows.

**Non-circular rule layer (no CDR/MMSE/CDR-SB).** NIA-AA logic: cognitive impairment = domain composite z <= cut-off vs CN norms of the training fold; functional impairment = FAQ >= 9. No impairment -> CN; impairment -> MCI; impairment + FAQ >= 9 -> Dementia; otherwise defer to ML. Variants fixed in advance; same participant folds as ML.

| variant | applicable | bacc with ML fallback [95% CI] | rule minus ML [95% CI] | flags | rule / ML right when flagged |
|---|---|---|---|---|---|
| petersen | 2828 | 0.683 [0.666, 0.700] | -0.053 [-0.070, -0.035] | 787 | 34.6% / 64.3% |
| jak_bondi | 2790 | 0.684 [0.667, 0.701] | -0.051 [-0.067, -0.033] | 781 | 34.4% / 62.7% |
| petersen_no_MEM | 2758 | 0.642 [0.622, 0.660] | -0.094 [-0.111, -0.076] | 959 | 28.8% / 68.0% |

With a fair rule layer, rules are about 5 points worse than ML and, when they disagree, ML is right about twice as often. The rule layer's defensible value is explanation and the Task 2 risk score, not accuracy.

### 3.4 Task 2, MCI to dementia within 24 months

| model | AUC [95% CI] | 5x reseeded CV AUC |
|---|---|---|
| Rules only (rule score) | 0.798 [0.764, 0.829] | 0.800 |
| GBM | 0.875 [0.849, 0.897] | 0.870 |
| Hybrid (GBM + rule flags) | 0.876 [0.851, 0.900] | 0.870 |

Point AUC: rules 0.797, GBM 0.875, hybrid 0.875. Brier: Task 2 GBM 0.110; Task 1 dementia-vs-rest 0.065.

Conversion rate by number of risk rules fired (monotone dose-response; supports the rules as an explanation):

| rules fired | n | converted (%) |
|---|---|---|
| 0 | 215 | 2 |
| 1 | 298 | 11 |
| 2 | 214 | 24 |
| 3 | 137 | 47 |
| 4 | 63 | 59 |
| 5 | 13 | 85 |

### 3.5 Explainability: model importance vs rule features (Task 2 GBM)

Permutation importance, AUC drop on training data (rule features in bold):

| feature | AUC drop |
|---|---|
| **FAQ** | 0.1111 |
| ADAS13 | 0.0504 |
| **MEM** | 0.0171 |
| EXF | 0.0109 |
| **APOE4** | 0.0097 |
| **HIPPO_ICV** | 0.0089 |
| AGE | 0.0041 |
| VENT_ICV | 0.0031 |
| CDRSB | 0.0028 |
| EDUC | 0.0027 |
| VSP | 0.0025 |
| **MMSE** | 0.0024 |
| LAN | 0.0008 |
| MALE | 0.0001 |
| CDR | 0.0000 |

## 4. Generalisation across ADNI phases (train early, test later; Task 1 without CDR/MMSE)


| train | test | n | ML bacc | ML macro AUC | rule bacc | flags (rule / ML right) |
|---|---|---|---|---|---|---|
| ADNI1 | ADNI2 | 782 | 0.723 [0.690, 0.754] | 0.878 [0.857, 0.896] | 0.919 [0.897, 0.943] | 217 (92% / 8%) |
| ADNI1 | ADNI3 | 684 | 0.694 [0.648, 0.740] | 0.869 [0.846, 0.893] | 0.892 [0.855, 0.926] | 204 (91% / 9%) |
| ADNI1 | ADNI4 | 532 | 0.631 [0.576, 0.683] | 0.807 [0.776, 0.836] | 0.893 [0.848, 0.934] | 212 (91% / 8%) |
| ADNI1 + ADNIGO + ADNI2 | ADNI3 | 684 | 0.700 [0.652, 0.743] | 0.874 [0.851, 0.895] | 0.892 [0.858, 0.925] | 213 (90% / 10%) |
| ADNI1 + ADNIGO + ADNI2 | ADNI4 | 532 | 0.601 [0.546, 0.657] | 0.778 [0.746, 0.805] | 0.893 [0.851, 0.933] | 228 (93% / 6%) |
| ADNI1 + ADNIGO + ADNI2 + ADNI3 | ADNI4 | 532 | 0.690 [0.639, 0.737] | 0.847 [0.819, 0.874] | 0.891 [0.848, 0.931] | 169 (88% / 11%) |


Task 2 across phases (AUC):

| train | task | n test | converters | rules AUC | GBM AUC |
|---|---|---|---|---|---|
| ADNI1 | Task 2 | 285 | 53 conv. | 0.796 [0.728, 0.854] | 0.874 [0.822, 0.922] |
| ADNI1 | Task 2 | 315 | 32 conv. | 0.851 [0.771, 0.916] | 0.853 [0.765, 0.922] |


Overfitting vs phase shift: same splits with regularised GBMs (configs fixed in advance). Train bacc / test bacc on ADNI4 (trained on ADNI1+GO+2+3), and 5-fold CV inside pooled data and inside ADNI4:

| GBM config | train bacc | ADNI4 test bacc | CV pooled bacc / AUC | CV within ADNI4 bacc / AUC |
|---|---|---|---|---|
| default | 1.000 | 0.690 [0.635, 0.737] | 0.736 / 0.892 | 0.669 / 0.877 |
| moderate | 0.866 | 0.690 [0.639, 0.738] | 0.754 / 0.905 | 0.683 / 0.888 |
| strong | 0.812 | 0.736 [0.684, 0.783] | 0.766 / 0.908 | 0.651 / 0.884 |

The CDR/MMSE rule layer stays at about 0.89-0.92 balanced accuracy in every later phase, while the ML model drops (the rules use the diagnosis-defining scores, so their stability is partly circular); regularisation removes the perfect training fit but barely moves test accuracy, so the drop is mostly phase shift, not overfitting.

## 5. MRI pilot (n = 402, ADNI1 T1, class-balanced 134/134/134; NOT comparable to section 3)

PILOT, n=402 (134 CN / 134 MCI / 134 Dementia, ADNI1-era T1). Class-balanced by design, so balanced accuracy/AUC are not comparable to the 2,946-participant prototype and not population estimates. CIs: percentile bootstrap (1000) over participants of out-of-fold predictions.

Pipeline: HD-BET skull strip, ANTs affine to MNI152, frozen SFCN (UK Biobank brain age, Peng et al. 2021) 64-d embedding. Registration correlation to template: min 0.82, median 0.89. SFCN brain age vs age r = 0.60; brain-age gap by group CN -5.37, Dementia -4.99, MCI -4.65 y (no disease signal; likely domain shift).

Leakage control: CDR, CDR-SB, MMSE excluded from every Task 1 arm. Caveat: ADNI1 entry criteria also used Logical Memory II, which feeds the MEM composite, and FAQ/ADAS13 track severity: tabular arms remain partly circular. The sens_demog_apoe arms avoid all cognitive tests.

### 5.1 Task 1 arms (GBM)

| arm | balanced acc [95% CI] | macro AUC [95% CI] | 5x CV bacc |
|---|---|---|---|
| Tabular only (age, sex, educ, APOE4, FAQ, ADAS13, 4 composites) | 0.760 [0.720, 0.796] | 0.913 [0.890, 0.932] | 0.756 |
| FreeSurfer 2 volumes only | 0.531 [0.481, 0.578] | 0.686 [0.644, 0.728] | 0.503 |
| FreeSurfer 192 regional measures only | 0.541 [0.496, 0.582] | 0.733 [0.695, 0.768] | 0.574 |
| MRI only: frozen SFCN embedding + brain age | 0.428 [0.381, 0.474] | 0.597 [0.556, 0.637] | 0.413 |
| MRI only: 3D CNN from scratch (fallback) | 0.381 [0.347, 0.415] | 0.556 [0.516, 0.596] | - |
| SFCN + tabular (fused) | 0.762 [0.722, 0.800] | 0.905 [0.882, 0.926] | 0.763 |
| FS regional + tabular | 0.751 [0.713, 0.789] | 0.894 [0.868, 0.919] | 0.733 |
| Tabular + 2 FS volumes (prototype set) | 0.734 [0.691, 0.775] | 0.900 [0.877, 0.922] | 0.748 |
| Demographics + APOE4 | 0.410 [0.361, 0.458] | 0.608 [0.566, 0.646] | 0.434 |
| Demographics + APOE4 + SFCN | 0.485 [0.436, 0.531] | 0.653 [0.614, 0.691] | 0.482 |
| Demographics + APOE4 + FS regional | 0.548 [0.505, 0.595] | 0.735 [0.700, 0.769] | 0.575 |


Paired bootstrap differences (balanced acc; p = share of bootstrap samples <= 0):

| comparison | bacc diff [95% CI] | p | AUC diff [95% CI] |
|---|---|---|---|
| mri_tabular minus tabular_only | 0.003 [-0.034, 0.040] | 0.433 | -0.008 [-0.021, 0.006] |
| mri_only_sfcn minus fs_volumes_only | -0.102 [-0.160, -0.037] | 0.998 | -0.089 [-0.140, -0.036] |
| sens_demog_apoe_mri minus sens_demog_apoe | 0.076 [0.018, 0.130] | 0.007 | 0.045 [-0.000, 0.089] |
| mri_only_sfcn minus mri_only_cnn_scratch | 0.048 [-0.010, 0.104] | 0.048 | 0.041 [-0.011, 0.095] |
| fs_regional_tabular minus tabular_only | -0.008 [-0.045, 0.029] | 0.668 | -0.018 [-0.037, -0.001] |
| fs_regional_only minus mri_only_sfcn | 0.112 [0.049, 0.175] | 0.000 | 0.136 [0.087, 0.184] |
| sens_demog_apoe_fs_regional minus sens_demog_apoe | 0.138 [0.071, 0.200] | 0.000 | 0.127 [0.077, 0.177] |


Rule layer on the pilot: tabular_only: 103 flags (25.6%), rule right 79.6% vs ML 20.4%; mri_tabular: 98 flags (24.4%), rule right 80.6% vs ML 19.4%. Rule layer balanced acc 0.910 (circular, uses CDR/MMSE).


### 5.2 Task 2 on 134 MCI (50 converters / 84 stable), logistic regression (median impute, standardise, L2 C=0.1); Task 1 stays GBM

| arm | AUC [95% CI] | 5x CV AUC | sensitivity at 80% spec. [95% CI] | Brier |
|---|---|---|---|---|
| Tabular (incl. CDR/MMSE) | 0.785 [0.705, 0.861] | 0.773 | 0.58 [0.38, 0.78] | 0.181 |
| FS 2 volumes | 0.728 [0.636, 0.814] | 0.722 | 0.54 [0.37, 0.71] | 0.203 |
| FS regional | 0.685 [0.582, 0.780] | 0.676 | 0.48 [0.31, 0.64] | 0.223 |
| SFCN only | 0.677 [0.576, 0.772] | 0.662 | 0.46 [0.25, 0.64] | 0.213 |
| Tabular + SFCN | 0.784 [0.696, 0.863] | 0.778 | 0.58 [0.45, 0.80] | 0.178 |
| Tabular + FS regional | 0.775 [0.684, 0.857] | 0.755 | 0.68 [0.42, 0.82] | 0.187 |
| Tabular + SFCN + rule flags | 0.771 [0.680, 0.850] | - | 0.54 [0.39, 0.72] | 0.183 |
| Rules only | 0.715 [0.632, 0.799] | - | 0.50 [0.13, 0.62] | - |

Paired vs tabular: + SFCN -0.002 [-0.045, 0.039]; + FS regional -0.008 [-0.088, 0.070]. Per-seed SFCN gain: [0.008, 0.0, 0.01, 0.019, -0.014]. Sensitivity threshold set on the same out-of-fold predictions (mildly optimistic).

Conversion rate by rules fired (pilot MCI):

| rules fired | n | converted (%) |
|---|---|---|
| 0 | 24 | 8 |
| 1 | 45 | 33 |
| 2 | 25 | 32 |
| 3 | 26 | 58 |
| 4 | 12 | 67 |
| 5 | 2 | 100 |

### 5.3 Follow-up checks (`scripts/mri_pilot_checks.py`, raw printed output)


**Check 1: CN vs Dementia only**

```
== CHECK 1: CN vs Dementia only (n=268, classes [134, 134])
  fs_regional_only                   GBM bacc 0.873 [0.831, 0.912]  AUC 0.931 [0.900, 0.959]
  fs_volumes_only (2)                GBM bacc 0.765 [0.710, 0.811]  AUC 0.815 [0.762, 0.863]
  mri_only_sfcn                      GBM bacc 0.694 [0.642, 0.748]  AUC 0.732 [0.674, 0.793]
  tabular_only                       GBM bacc 0.970 [0.949, 0.989]  AUC 0.998 [0.996, 1.000]
```


**Check 2: A-priori AD-signature regions (9 features)**

```
== CHECK 2a: 3-class, AD-signature vs all regions (n=402, classes [134, 134, 134])
  ad_signature_only (9)              GBM bacc 0.520 [0.476, 0.568]  AUC 0.704 [0.667, 0.740]
  fs_regional_only (192)             GBM bacc 0.540 [0.496, 0.582]  AUC 0.732 [0.695, 0.768]
  fs_volumes_only (2)                GBM bacc 0.530 [0.481, 0.578]  AUC 0.686 [0.644, 0.728]
  demog_apoe + ad_signature          GBM bacc 0.580 [0.536, 0.623]  AUC 0.745 [0.710, 0.781]
  tabular + ad_signature             GBM bacc 0.756 [0.715, 0.795]  AUC 0.900 [0.876, 0.922]
  tabular_only                       GBM bacc 0.759 [0.720, 0.796]  AUC 0.912 [0.890, 0.932]

== CHECK 2b: CN vs Dementia, AD-signature (n=268, classes [134, 134])
  ad_signature_only (9)              GBM bacc 0.836 [0.790, 0.879]  AUC 0.891 [0.854, 0.927]
  fs_regional_only (192)             GBM bacc 0.873 [0.831, 0.912]  AUC 0.931 [0.900, 0.959]
```


**Check 3: Logistic regression vs GBM**

```
== CHECK 3a: 3-class, GBM vs logistic regression (n=402, classes [134, 134, 134])
  ad_signature_only (9)              GBM bacc 0.520 [0.476, 0.568]  AUC 0.704 [0.667, 0.740]
  ad_signature_only (9)              LR  bacc 0.540 [0.495, 0.587]  AUC 0.743 [0.708, 0.777]
  fs_regional_only (192)             GBM bacc 0.540 [0.496, 0.582]  AUC 0.732 [0.695, 0.768]
  fs_regional_only (192)             LR  bacc 0.500 [0.453, 0.551]  AUC 0.708 [0.671, 0.744]
  tabular_only                       GBM bacc 0.759 [0.720, 0.796]  AUC 0.912 [0.890, 0.932]
  tabular_only                       LR  bacc 0.756 [0.714, 0.797]  AUC 0.904 [0.881, 0.926]
  tabular + ad_signature             GBM bacc 0.756 [0.715, 0.795]  AUC 0.900 [0.876, 0.922]
  tabular + ad_signature             LR  bacc 0.751 [0.711, 0.792]  AUC 0.901 [0.878, 0.923]
  demog_apoe + ad_signature          GBM bacc 0.580 [0.536, 0.623]  AUC 0.745 [0.710, 0.781]
  demog_apoe + ad_signature          LR  bacc 0.597 [0.551, 0.640]  AUC 0.770 [0.737, 0.801]

== CHECK 3b: Task 2 MCI->dementia, GBM vs logistic regression (n=134, classes [84, 50])
  tabular_only                       GBM bacc 0.563 [0.478, 0.653]  AUC 0.698 [0.599, 0.789]
  tabular_only                       LR  bacc 0.657 [0.573, 0.740]  AUC 0.785 [0.705, 0.861]
  ad_signature_only (9)              GBM bacc 0.625 [0.547, 0.705]  AUC 0.691 [0.599, 0.784]
  ad_signature_only (9)              LR  bacc 0.619 [0.536, 0.693]  AUC 0.708 [0.618, 0.795]
  tabular + ad_signature             GBM bacc 0.649 [0.565, 0.735]  AUC 0.736 [0.648, 0.814]
  tabular + ad_signature             LR  bacc 0.681 [0.599, 0.760]  AUC 0.811 [0.732, 0.877]
  tabular + fs_regional (192)        GBM bacc 0.645 [0.567, 0.726]  AUC 0.743 [0.651, 0.825]
  tabular + fs_regional (192)        LR  bacc 0.687 [0.598, 0.768]  AUC 0.775 [0.684, 0.857]
  tabular + sfcn                     GBM bacc 0.727 [0.646, 0.805]  AUC 0.774 [0.688, 0.854]
  tabular + sfcn                     LR  bacc 0.689 [0.599, 0.769]  AUC 0.784 [0.696, 0.863]
```


## 6. Key findings (for discussion)

1. Cognitive and functional tests dominate diagnosis; removing CDR+MMSE drops balanced accuracy from about 0.91 to 0.73-0.74 (2,946 participants).
2. CDR/MMSE rules look strong and stable (about 0.89-0.92 balanced accuracy in every later ADNI phase, while ML trained on earlier phases degrades), but they use the scores that define the ADNI diagnosis, so this is largely circular.
3. A fair rule layer without CDR/MMSE (NIA-AA logic, section 3.3) is about 5 points worse than ML, and when they disagree ML is right about twice as often. The earlier 'rule right when flagged' result was due to circularity; the rule layer's value is explanation and the Task 2 risk score, not accuracy.
4. For conversion, GBM beats rules alone by a moderate AUC margin; the hybrid adds no AUC, its value is the human-readable rationale. Conversion rate rises monotonically with rules fired.
5. The top five model features for conversion are FAQ, ADAS-13, memory composite, executive function and APOE4; three of them (FAQ, memory, APOE4) are also rule features.
6. MRI pilot: a generic pretrained brain-age CNN (SFCN) carries little disease signal on ADNI1; interpretable FreeSurfer regional measures are better. MRI adds signal only when no cognitive tests are used; with them, MRI adds nothing measurable at n = 402 / 134.


## 7. Limitations (state in any write-up)

- Internal cross-validation only on one research cohort (ADNI, US); no external or Australian clinical validation.
- CDR/MMSE define the ADNI diagnosis, so 'all features' and rule-layer Task 1 numbers are circular; composites and FAQ/ADAS also track severity.
- Hippocampus and memory-composite rule cut-offs are tertiles of the same sample (mild optimism); FAQ >= 9 and MMSE <= 26 are conventional cut-offs.
- MRI pilot is small and class-balanced by design; Task 2 there has only 134 MCI, so CIs are wide.
- SFCN was trained on UK Biobank (3T, ages 42-82); ADNI1 is mostly 1.5T and older, so its weakness is likely domain shift.
- CSF amyloid/tau is about 58% missing and not used; ATN framework not yet implemented.
- Permutation importance computed on training data; SHAP and per-patient rule traces not yet done.


## 8. Figures (in `outputs/figures/`)

- `calibration.png`
- `mri_pilot_task2_calibration.png`
- `pilot_fig1_task1_arms.png`
- `pilot_fig2_task2_arms.png`
- `pilot_fig3_task2_roc.png`
- `pilot_fig4_rule_score.png`
- `proto_fig_rule_score.png`

pilot_fig1: Task 1 arms with 95% CI; pilot_fig2: Task 2 arms (AUC + CI); pilot_fig3: Task 2 ROC; pilot_fig4: conversion rate by rules fired; proto_fig_rule_score: conversion rate by rules fired (prototype MCI); calibration.png: prototype calibration; mri_pilot_task2_calibration.png: pilot Task 2 calibration.
