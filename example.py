#!/usr/bin/env python3
"""Train one model on one drawing and print what it measured.

    python example.py                        # honeycomb, 200 steps, ~15 s on CPU
    python example.py --mesh shells --steps 400
    python example.py --drawing drawings/star-mandala.jpg --mesh rings

This is the whole loop the repo is built on: a drawing becomes patches on a
lattice, a 405k-parameter GNN with a chaos pyramid reconstructs them with a
contiguous wedge held out, and the metrics come back as numbers rather than as
an impression. `--loop 2` runs the same weights twice; `--mesh` picks the
lattice (`scripts/reproduce.sh` lists the ones behind every published table).
"""
from __future__ import annotations

import argparse
import os
import tempfile

from mandalanet.lattices import MESHES
from mandalanet.train import Config, run_recon


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drawing", default="drawings/hex-tessellation.jpg")
    ap.add_argument("--mesh", default="hex", choices=sorted(MESHES))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--loop", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    out = a.out or os.path.join(tempfile.gettempdir(), "mandalanet-example")
    cfg = Config(drawing=a.drawing, mesh=a.mesh, steps=a.steps, loop=a.loop,
                 seed=a.seed, out=out)
    out_dict = run_recon(cfg, save=True, save_weights=False)
    m = out_dict.get("metrics", out_dict)

    floor = m.get("mean_baseline_wedge_mse")
    print(f"\n{a.mesh} on {os.path.basename(a.drawing)}, {a.steps} steps, "
          f"loop={a.loop}, seed {a.seed}")
    print(f"  val_mse    {m['val_mse']:.5f}")
    print(f"  wedge_mse  {m['wedge_mse']:.5f}"
          + (f"   (mean-patch floor {floor:.5f})" if floor else ""))
    print(f"  wedge_corr {m['wedge_corr']:.3f}   <- held-out wedge, never trained on")
    print(f"  params     {m['params']:,}")
    print(f"\nreconstruction -> {os.path.join(out, 'recon.png')}")
    print("A single run is an anecdote: docs/results.md quotes two seeds and the "
          "controls\n(rewired, none) next to each other for every claim.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
