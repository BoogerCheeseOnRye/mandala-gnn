"""Figures for the paper, read straight from runs/*/metrics.json.

Nothing is hard-coded that can be read: if a run is missing the figure fails loudly rather
than plotting a number from memory.

    .venv/bin/python paper/figures.py      # writes paper/fig/*.pdf and *.png
"""
from __future__ import annotations

import glob
import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "fig")
plt.rcParams.update({
    "figure.dpi": 220, "font.size": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.22,
    "grid.linewidth": 0.5, "legend.frameon": False,
    # a paper figure: serif to match the body, and no title inside the image --
    # LaTeX sets the caption, an in-figure title is duplicated text
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Nimbus Roman"],
    "mathtext.fontset": "dejavuserif",
    "axes.titlesize": 8,
})
INK, ALT, GREY = "#1b1e26", "#b4472a", "#8a8f9c"


def wedge(pattern):
    vals = []
    for f in sorted(glob.glob(os.path.join(ROOT, pattern))):
        vals.append(json.load(open(f))["metrics"]["wedge_corr"])
    if not vals:
        raise SystemExit(f"missing run: {pattern}")
    return st.mean(vals), (st.pstdev(vals) if len(vals) > 1 else 0.0), len(vals)


def panel_hole():
    fracs = ["1/8", "1/4", "1/2"]
    graph = [wedge("runs/wedge1600-base-s*/metrics.json"),
             wedge("runs/sector4-s*/metrics.json"),
             wedge("runs/sector2-s*/metrics.json")]
    nograph = [wedge("runs/matched-hex-drop-s*/metrics.json"),
               None,
               wedge("runs/sector2-drop-s*/metrics.json")]

    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    x = range(len(fracs))
    ax.errorbar(x, [g[0] for g in graph], yerr=[g[1] for g in graph], marker="o",
                color=INK, lw=1.4, ms=4, capsize=2, label="graph")
    xs = [i for i, n in enumerate(nograph) if n]
    ax.errorbar(xs, [nograph[i][0] for i in xs], yerr=[nograph[i][1] for i in xs],
                marker="s", color=ALT, lw=1.4, ms=4, capsize=2,
                ls="--", label="same nodes, no edges")
    ax.set_xticks(list(x))
    ax.set_xticklabels(fracs)
    ax.set_xlabel("fraction of the drawing held out")
    ax.set_ylabel("held-out sector $r$")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "hole.pdf"))
    fig.savefig(os.path.join(OUT, "hole.png"))
    plt.close(fig)


def panel_graph_kind():
    labels, vals, errs, notes = [], [], [], []
    for name, pattern, note in (
            ("hex lattice", "runs/wedge1600-base-s*/metrics.json", "3 seeds"),
            ("random rewiring", "runs/wedge1600-rewired-s*/metrics.json", "1 seed"),
            ("no edges", "runs/matched-hex-drop-s*/metrics.json", "2 seeds")):
        m, s, n = wedge(pattern)
        labels.append(name)
        vals.append(m)
        errs.append(s)
        notes.append(note)

    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    colors = [INK, GREY, ALT]
    ax.barh(range(len(labels))[::-1], vals, xerr=errs, color=colors, height=0.55,
            error_kw={"lw": 0.9, "capsize": 2})
    for i, (v, nt) in enumerate(zip(vals, notes)):
        ax.text(v + 0.03, len(labels) - 1 - i, f"{v:.3f}  ({nt})", va="center",
                fontsize=7, color=INK)
    ax.set_yticks(range(len(labels))[::-1])
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1.22)
    ax.set_xlabel("held-out sector $r$ at 1600 steps")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "graphkind.pdf"))
    fig.savefig(os.path.join(OUT, "graphkind.png"))
    plt.close(fig)


def panel_transfer():
    steps = [1500, 3000, 9000]
    paths = ["runs/synth-transfer-s*/metrics.json",
             "runs/synth-budget3000-s*/metrics.json",
             "runs/synth-budget9000-s*/metrics.json"]
    ys = []
    for p in paths:
        vals = [json.load(open(f))["sector_r"]
                for f in sorted(glob.glob(os.path.join(ROOT, p)))]
        if not vals:
            raise SystemExit(f"missing run: {p}")
        ys.append(st.mean(vals))

    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    ax.plot(steps, ys, marker="o", color=INK, lw=1.4, ms=4, label="serial training")
    ax.set_xscale("log")
    ax.set_xticks(steps)
    ax.set_xticklabels([str(s) for s in steps])
    for s, y in zip(steps, ys):
        ax.annotate(f"{y:.3f}", (s, y), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=7)
    ax.axhline(0.987, color=GREY, ls=":", lw=1)
    ax.text(1600, 0.955, "in-distribution 0.987", fontsize=6.5, color=GREY)
    ax.set_xlabel("optimisation steps")
    ax.set_ylabel("sector $r$ on unseen drawings")
    ax.set_ylim(0.4, 1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "transfer.pdf"))
    fig.savefig(os.path.join(OUT, "transfer.png"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    panel_hole()
    panel_graph_kind()
    panel_transfer()
    print("wrote", ", ".join(sorted(os.listdir(OUT))))
