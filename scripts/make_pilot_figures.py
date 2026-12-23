"""Paper figures for the MRI pilot, from outputs/metrics/mri_pilot_results.json and the Task 2 predictions CSV.
    python scripts/make_pilot_figures.py   -> outputs/figures/pilot_fig1..4.png (300 dpi)"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from neurosymbolic.config import load_config  # noqa: E402

# Validated categorical slots 1-3 (dataviz reference palette, light); text never takes a series colour.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

d = load_config()["dirs"]
R = json.loads((d["metrics"] / "mri_pilot_results.json").read_text())
FIG = d["figures"]
GROUPS = {"Uses cognitive tests": BLUE, "MRI only": ORANGE, "No cognitive tests": AQUA}


def forest(ax, rows, metric, chance, xlabel):
    """Dot + 95% CI per arm, grouped by colour; arm names on the axis carry identity, values printed at the right."""
    y = np.arange(len(rows))[::-1]
    groups = {g: c for g, c in GROUPS.items() if g in {r[1] for r in rows}}
    for yi, (label, grp, r) in zip(y, rows):
        lo, hi = r[metric]["ci95"] if metric else r["ci95"]
        pt = r["point"][metric] if metric else r["point"]
        ax.plot([lo, hi], [yi, yi], color=GROUPS[grp], lw=2, solid_capstyle="round")
        ax.plot(pt, yi, "o", ms=8, color=GROUPS[grp], mec="white", mew=2)  # 2px surface ring
        ax.text(1.01, yi, f"{pt:.2f} [{lo:.2f}, {hi:.2f}]", transform=ax.get_yaxis_transform(), va="center",
                color=INK2, fontsize=8)
    ax.axvline(chance, color=INK2, lw=1, ls="--")
    ax.text(chance, -0.9, "chance", color=INK2, fontsize=8, ha="center", va="top")
    ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", ms=7, color=c, label=g) for g, c in groups.items()],
              loc="lower left", bbox_to_anchor=(0, 1), ncol=len(groups), frameon=False, fontsize=8)
    ax.set_ylim(-1.3, len(rows) - 0.5)


# Fig 1: Task 1 arms
t1 = R["task1"]
rows1 = [("Tabular", "Uses cognitive tests", t1["tabular_only"]),
         ("Tabular + SFCN", "Uses cognitive tests", t1["mri_tabular"]),
         ("Tabular + 192 FS regions", "Uses cognitive tests", t1["fs_regional_tabular"]),
         ("Tabular + 2 FS volumes", "Uses cognitive tests", t1["ref_tabular_fs_prototype_set"]),
         ("192 FS regions", "MRI only", t1["fs_regional_only"]),
         ("2 FS volumes", "MRI only", t1["fs_volumes_only"]),
         ("SFCN embedding", "MRI only", t1["mri_only_sfcn"]),
         ("3D CNN from scratch", "MRI only", t1["mri_only_cnn_scratch"]),
         ("Demog + APOE4 + 192 regions", "No cognitive tests", t1["sens_demog_apoe_fs_regional"]),
         ("Demog + APOE4 + SFCN", "No cognitive tests", t1["sens_demog_apoe_mri"]),
         ("Demog + APOE4", "No cognitive tests", t1["sens_demog_apoe"])]
fig, ax = plt.subplots(figsize=(7.2, 4.6))
forest(ax, rows1, "balanced_acc", 1 / 3, "Balanced accuracy (95% bootstrap CI)")
ax.set_xlim(0.25, 0.85)
ax.set_title("Task 1: CN / MCI / Dementia\npilot n = 402; CDR, CDR-SB, MMSE excluded", loc="left", color=INK,
             pad=22)
fig.tight_layout(); fig.savefig(FIG / "pilot_fig1_task1_arms.png", dpi=300); plt.close(fig)

# Fig 2: Task 2 arms (logistic regression)
a2 = R["task2"]["auc"]
rows2 = [("Tabular", "Uses cognitive tests", a2["tabular_only"]),
         ("Tabular + SFCN", "Uses cognitive tests", a2["mri_tabular"]),
         ("Tabular + 192 FS regions", "Uses cognitive tests", a2["fs_regional_tabular"]),
         ("Tabular + SFCN + rule flags", "Uses cognitive tests", a2["mri_tabular_hybrid_rules"]),
         ("Rule score (0-5 rules)", "Uses cognitive tests", a2["rules_only_score"]),
         ("2 FS volumes", "MRI only", a2["fs_volumes_only"]),
         ("192 FS regions", "MRI only", a2["fs_regional_only"]),
         ("SFCN embedding", "MRI only", a2["mri_only_sfcn"])]
fig, ax = plt.subplots(figsize=(7.2, 4.0))
forest(ax, rows2, None, 0.5, "AUC (95% bootstrap CI)")
ax.set_xlim(0.45, 0.95)
ax.set_title("Task 2: MCI to dementia within 24 months\nn = 134 (50 converters); logistic regression",
             loc="left", color=INK, pad=22)
fig.tight_layout(); fig.savefig(FIG / "pilot_fig2_task2_arms.png", dpi=300); plt.close(fig)

# Fig 3: Task 2 ROC curves (out-of-fold)
p = pd.read_csv(d["predictions"] / "mri_pilot_task2_predictions.csv")
y = p.CONV24.astype(int).values
fig, ax = plt.subplots(figsize=(4.6, 4.4))
ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
for col, name, c in [("p_tabular", "Tabular", BLUE), ("p_mri_tabular", "Tabular + SFCN", ORANGE),
                     ("rule_score", "Rule score", AQUA)]:
    fpr, tpr, _ = roc_curve(y, p[col])
    ax.plot(fpr, tpr, color=c, lw=2, label=f"{name} (AUC {roc_auc_score(y, p[col]):.2f})")
ax.set(xlabel="1 - specificity (stable MCI flagged)", ylabel="Sensitivity (converters caught)", xlim=(0, 1),
       ylim=(0, 1.01), aspect="equal")
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.legend(loc="lower right", frameon=False, fontsize=8)
ax.set_title("Task 2 ROC, out-of-fold (n = 134)", loc="left", color=INK)
fig.tight_layout(); fig.savefig(FIG / "pilot_fig3_task2_roc.png", dpi=300); plt.close(fig)

# Fig 4: conversion rate by number of rules fired (pilot, and the 940-MCI prototype from results.json)
def rule_score_fig(t2, title, out):
    cr = t2["conversion_rate_by_rule_score"]
    k = sorted(cr, key=int); rate = [cr[i]["rate"] * 100 for i in k]; n = [cr[i]["n"] for i in k]
    base = t2["converters"] / t2["n"] * 100
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.bar(k, rate, width=0.6, color=BLUE)
    for xi, r in zip(k, rate):
        ax.text(xi, r + 2, f"{r:.0f}%", ha="center", va="bottom", color=INK, fontsize=8,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))  # stays readable over the overall line
    ax.set_xticks(range(len(k)), [f"{i}\nn={ni}" for i, ni in zip(k, n)])
    ax.axhline(base, color=INK2, lw=1, ls="--")
    ax.text(-0.45, base + 2, f"overall {base:.0f}%", color=INK2, fontsize=8)
    ax.set(xlabel="Number of risk rules fired (of 5)", ylabel="Converted within 24 months (%)", ylim=(0, 125))
    ax.set_yticks([0, 25, 50, 75, 100]); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title(title, loc="left", color=INK)
    fig.tight_layout(); fig.savefig(FIG / out, dpi=300); plt.close(fig)


rule_score_fig(R["task2"], "Rule score vs observed conversion (134 MCI)", "pilot_fig4_rule_score.png")
P = json.loads((d["metrics"] / "results.json").read_text())["task2"]
rule_score_fig(P, f"Rule score vs observed conversion ({P['n']} MCI)", "proto_fig_rule_score.png")
print("wrote", *sorted(f.name for f in FIG.glob("*fig*.png")))
