"""Figures for Study 3, part A, from results/study3/*.json (no model, no images).

    python scripts/28_plot_v3.py      # -> docs/assets/study3_scaling.png, study3_cost.png

Figure 1, scaling: FID and CLIP score of the selected images at N = 1 ... 16, one column per set.
Colour: the VLM; line style: the prompt variant. Dotted grey: the average single draw.

Figure 2, cost and gain: scoring time per image (stage A1, RTX 3060) against the change in FID and
CLIP at N = 16 relative to the average single draw on the largest available set, with 95 % CIs.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from eotts.study3.verifiers import MODEL_LABEL, PROMPTS

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=os.path.join(ROOT, "results", "study3"))
ap.add_argument("--out", default=os.path.join(ROOT, "docs", "assets"))
ap.add_argument("--sets", nargs="+", default=["S500", "R2000", "RFULL"])
args = ap.parse_args()

COLOR = {"v3_internvl3_2b": "#4C78A8", "internvl3_1b": "#54A24B", "smolvlm2_500m": "#F58518", "smolvlm2_256m": "#E45756"}
STYLE = {"P1": "-", "P2": "--", "P3": ":", "P4": "-."}
MARK = {"P1": "o", "P2": "s", "P3": "^", "P4": "D"}
TITLE = {"S500": "S500 (500 Git-Spatial tiles)", "R2000": "R2000 (2,000 Git-Rand tiles)", "RFULL": "RFULL (14,932 Git-Rand tiles)"}
NS = (1, 2, 4, 8, 16)

sets = {s: json.load(open(os.path.join(args.dir, f"{s}.json"), encoding="utf-8"))
        for s in args.sets if os.path.exists(os.path.join(args.dir, f"{s}.json"))}
if not sets:
    sys.exit(f"no results in {args.dir}")
os.makedirs(args.out, exist_ok=True)


def rules_of(r):
    return [x for x in r["rules"] if x != "V3"]           # the recomputed V3 (2B, P1) stands for V3


fig, ax = plt.subplots(2, len(sets), figsize=(5.2 * len(sets), 8), squeeze=False)
for c, (s, r) in enumerate(sets.items()):
    for row, (metric, lab) in enumerate((("fid", "FID ↓"), ("clip_cos", "CLIP score ↑"))):
        a = ax[row, c]
        key = "full_sample" if metric == "fid" else "mean"
        for x in rules_of(r):
            m, p = x.split(":")
            ys = [r["references"]["sample0"][metric]] + [r["rules"][x][str(n)][metric][key] for n in NS[1:]]
            a.plot(NS, ys, STYLE[p], color=COLOR[m], marker=MARK[p], ms=4, lw=1.4, label=f"{MODEL_LABEL[m]}, {p}")
        a.axhline(r["references"]["mean_draw"][metric], color="grey", ls=":", lw=1, label="average single draw")
        a.set_xscale("log", base=2)
        a.set_xticks(NS, [str(n) for n in NS])
        a.set_xlabel("N (samples per tile; NFE = 100 N)")
        a.set_ylabel(lab)
        if row == 0:
            a.set_title(TITLE.get(s, s))
        a.grid(alpha=0.3)
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.09, 1, 1))
p1 = os.path.join(args.out, "study3_scaling.png")
fig.savefig(p1, dpi=150)
print(f"-> {p1}")

val = os.path.join(args.dir, "validity.json")
if os.path.exists(val):
    v = json.load(open(val, encoding="utf-8"))
    s = list(sets)[-1]
    r = sets[s]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for x in rules_of(r):
        m, p = x.split(":")
        t = v["models"][m]["passes"][PROMPTS[p][0]]["seconds_per_pair"]
        for a, metric, f in ((ax[0], "fid", 1), (ax[1], "clip_cos", 1)):
            d = r["rules"][x]["16"][metric]["diff_vs_mean_draw"]
            a.errorbar(t, d["estimate"] * f, yerr=[[(d["estimate"] - d["ci_low"]) * f], [(d["ci_high"] - d["estimate"]) * f]],
                       fmt=MARK[p], color=COLOR[m], ms=6, capsize=3, label=f"{MODEL_LABEL[m]}, {p}")
    for a, lab in ((ax[0], "Δ FID vs average draw, N = 16 (lower is better)"),
                   (ax[1], "Δ CLIP vs average draw, N = 16 (higher is better)")):
        a.axhline(0, color="grey", lw=0.8)
        a.set_xlabel("scoring time per image (s, RTX 3060)")
        a.set_ylabel(lab)
        a.grid(alpha=0.3)
    ax[0].set_title(f"{TITLE.get(s, s)}: gain against scoring cost", loc="left")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    p2 = os.path.join(args.out, "study3_cost.png")
    fig.savefig(p2, dpi=150)
    print(f"-> {p2}")
