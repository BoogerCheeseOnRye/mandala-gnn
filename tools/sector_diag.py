"""Is the layout ordering an artefact of how much ink each sector holds?

Every synthetic run reports chart > rings > hex on the held-out sector, in all four training
regimes. A sector that is mostly blank inflates a correlation, because predicting "the mean"
scores well on blank paper. This measures, per layout, on the same frozen eval seeds the
trainer uses:

  * how many nodes the layout has, and how many fall in the held-out sector;
  * how much ink the sector holds, against the rest of the drawing;
  * the do-nothing floor's error inside the sector.

No training, no model: a few seconds.

    python tools/sector_diag.py
"""
from __future__ import annotations

import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mandalanet.lattices import build_mesh            # noqa: E402
from mandalanet.synth import LAYOUTS, sample          # noqa: E402

VAL_SEED = 300000
VAL_PER_LAYOUT = 6
SECTOR = 0.25          # same as tools/synth_gnn.py --sector
INK = 0.05             # a patch whose mean intensity clears this counts as ink


def main() -> None:
    rows = []
    for layout in LAYOUTS:
        mesh = build_mesh(layout, size=128)
        n = mesh.pos.shape[0]
        sector_nodes, ink_in, ink_out, empties, floor = [], [], [], 0.0, []
        for i in range(VAL_PER_LAYOUT):
            patches, coords, _img = sample(
                layout, torch.Generator().manual_seed(VAL_SEED + 100 * i + len(layout)))
            ang = torch.atan2(coords[:, 1], coords[:, 0])
            inside = ang.abs() <= SECTOR * math.pi
            if inside.sum() < 3:
                continue
            ink = patches.mean(1)                      # per-node mean intensity
            sector_nodes.append(int(inside.sum()))
            ink_in.append(float(ink[inside].mean()))
            ink_out.append(float(ink[~inside].mean()))
            empties += int((ink[inside] < INK).sum())
            # the do-nothing predictor: the mean visible patch, everywhere hidden
            pred = patches[~inside].mean(0).expand(int(inside.sum()), -1)
            floor.append(float(((pred - patches[inside]) ** 2).mean()))
        rows.append({
            "layout": layout,
            "nodes": n,
            "sector_nodes": sum(sector_nodes) / len(sector_nodes),
            "ink_in": sum(ink_in) / len(ink_in),
            "ink_out": sum(ink_out) / len(ink_out),
            "blank_frac": empties / max(1, sum(sector_nodes)),
            "floor_mse": sum(floor) / len(floor),
        })

    print("%-7s %6s %8s %8s %8s %9s %10s" % (
        "layout", "nodes", "sector_n", "ink_in", "ink_out", "blank", "floor_mse"))
    for r in rows:
        print("%-7s %6d %8.1f %8.3f %8.3f %8.1f%% %10.4f" % (
            r["layout"], r["nodes"], r["sector_nodes"], r["ink_in"], r["ink_out"],
            100 * r["blank_frac"], r["floor_mse"]))

    print()
    print("model sector r by layout, from the runs (dim 64, 1500 / 9000 steps):")
    for tag, path in (("1500", "runs/synth-transfer-s0/metrics.json"),
                      ("9000", "runs/synth-budget9000-s0/metrics.json")):
        if not os.path.exists(path):
            continue
        m = json.load(open(path))
        by = {}
        for v in m["val"]:
            by.setdefault(v["layout"], []).append(v["sector_r"])
        print("  %-5s %s" % (tag, {k: round(sum(v) / len(v), 3) for k, v in by.items()}))

    print()
    print("if the ordering follows ink, the easiest layout should be the emptiest one:")
    order = sorted(rows, key=lambda r: r["ink_in"])
    print("  least ink first:", [(r["layout"], round(r["ink_in"], 3)) for r in order])


if __name__ == "__main__":
    main()
