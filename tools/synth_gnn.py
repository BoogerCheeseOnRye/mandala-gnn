"""Step 6, candidate A: a GNN trained to draw, not to reconstruct one drawing.

The main checkpoints were trained on three photographs, so asking them to fill a
synthetic drawing from nothing measures transfer, not ability. This trains the
same 405 k architecture on synthetic drawings from the three lattices, with the
mask ratio drawn from 0.1 to 1.0 each step -- the schedule a fill-from-empty
loop needs, since a model trained to fill 20% of a canvas has never been asked
for the other 80%.

The first version of this trained masks up to 0.9 only, so the loop's first
pass, on a fully empty canvas, was outside its training distribution; it scored
0.55x the constant-image floor. `--mask-max 0.9` reproduces that run.

Held-out drawings are the frozen eval seeds (1000-1011 per layout); training
uses seeds from 200000 up, which cannot collide.

    .venv/bin/python tools/synth_gnn.py --steps 1500 --out runs/synth-gnn

Writes runs/synth-gnn/{model.pt,metrics.json} in the same layout as the main
checkpoints, so tools/draw_gen.py --ckpt runs/synth-gnn scores it on the frozen
set exactly like the others.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mandalanet.graph import Graph  # noqa: E402
from mandalanet.lattices import Mesh, build_mesh  # noqa: E402
from mandalanet.synth import LAYOUTS, sample  # noqa: E402
from mandalanet.train import Config, build  # noqa: E402

TRAIN_SEED = 200000
VAL_SEED = 300000
VAL_PER_LAYOUT = 6


def drawing(layout: str, seed: int, size: int = 128, drop: bool = False):
    patches, coords, img = sample(layout, torch.Generator().manual_seed(seed))
    mesh = build_mesh(layout, size=size)
    return patches, coords, (stripped(mesh) if drop else mesh)


def stripped(mesh):
    """The same nodes, the same patches, no edges: the matched no-graph control."""
    return Mesh(mesh.pos_px, mesh.pos, torch.zeros((2, 0), dtype=torch.long),
                torch.zeros(0, dtype=torch.long))


def wedge_mask(coords: torch.Tensor, frac: float) -> torch.Tensor:
    """A contiguous angular sector: what cannot be interpolated from its neighbours."""
    ang = torch.atan2(coords[:, 1], coords[:, 0])
    return (ang.abs() <= frac * math.pi).nonzero(as_tuple=True)[0]


def graph_for(patches: torch.Tensor, coords: torch.Tensor, mask: torch.Tensor,
              mesh) -> Graph:
    x = patches * (~mask).float().unsqueeze(-1)
    return Graph(torch.cat([x, mask.float().unsqueeze(-1)], 1), coords,
                 mesh.edge_index, mesh.edge_type)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--mask-max", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/synth-gnn")
    p.add_argument("--resume", action="store_true",
                   help="continue from out/model.pt at the step it recorded; "
                        "the schedule and RNG are restored, so two resumed chunks "
                        "of a 9000-step run match one uninterrupted run")
    p.add_argument("--drop-edges", action="store_true",
                   help="strip the lattice's edges: matched no-graph control")
    p.add_argument("--layouts-per-step", type=int, default=1,
                   help="one update sees this many layouts (breadth per step)")
    p.add_argument("--sector", type=float, default=0.25,
                   help="held-out contiguous sector, as a fraction of the circle")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)

    cfg = Config(dim=a.dim, depth=a.depth, blocks=a.blocks, heads=a.heads,
                 lr=a.lr, steps=a.steps, seed=a.seed, threads=a.threads,
                 drawing="synthetic (3 layouts)")
    model = build(cfg, 16 + 1, 16)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps,
                                                       eta_min=cfg.lr * 0.1)
    gen = torch.Generator().manual_seed(a.seed + 7)
    start = 0
    ckpt = os.path.join(a.out, "model.pt")
    if a.resume and os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        if "opt" in ck:                     # a checkpoint from before resume existed
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            gen.set_state(ck["gen_state"])
            torch.set_rng_state(ck["rng_state"])
            start = int(ck["step"]) + 1
        print(f"resumed at step {start} of {a.steps}", flush=True)
    print(f"{model.n_params():,} params · {a.steps} steps · "
          f"{a.threads} threads", flush=True)

    t0 = time.time()
    history = []
    for step in range(start, a.steps):
        model.train()
        # breadth per step: the default asks one layout per update, so most updates teach
        # one of three geometries. --layouts-per-step 3 makes every update see all of them.
        loss = torch.zeros(())
        for j in range(a.layouts_per_step):
            layout = LAYOUTS[(step * a.layouts_per_step + j) % len(LAYOUTS)]
            patches, coords, mesh = drawing(
                layout, TRAIN_SEED + step * a.layouts_per_step + j, drop=a.drop_edges)
            n = patches.shape[0]
            ratio = 0.1 + (a.mask_max - 0.1) * float(torch.rand((), generator=gen))
            k = max(1, int(round(ratio * n)))
            mask = torch.zeros(n, dtype=torch.bool)
            mask[torch.randperm(n, generator=gen)[:k]] = True
            out = model(graph_for(patches, coords, mask, mesh))
            loss = loss + ((out["node_pred"][mask] - patches[mask]) ** 2).mean() \
                / a.layouts_per_step
        loss = loss + cfg.sparsity * out["gate_mean"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % max(1, a.steps // 10) == 0:
            history.append({"step": step, "loss": float(loss.detach()),
                            "seconds": round(time.time() - t0, 1)})
            print(f"  step {step:4d} loss {float(loss.detach()):.4f} "
                  f"{time.time() - t0:5.0f}s", flush=True)
            # a restart should cost minutes, not the run
            torch.save({"state_dict": model.state_dict(), "config": vars(cfg),
                        "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step, "gen_state": gen.get_state(),
                        "rng_state": torch.get_rng_state()}, ckpt)

    # held-out drawings at a fixed 50% mask: the model has to interpolate
    model.eval()
    val = []
    with torch.no_grad():
        for layout in LAYOUTS:
            for i in range(VAL_PER_LAYOUT):
                patches, coords, mesh = drawing(layout, VAL_SEED + 100 * i + len(layout),
                                               drop=a.drop_edges)
                n = patches.shape[0]
                mask = torch.zeros(n, dtype=torch.bool)
                mask[torch.randperm(n, generator=torch.Generator().manual_seed(i))[:n // 2]] = True
                pred = model(graph_for(patches, coords, mask, mesh))["node_pred"]
                val.append({"layout": layout, "mse": float(((pred[mask] - patches[mask]) ** 2).mean()),
                            "mean_mse": float(((patches[~mask].mean(0) - patches[mask]) ** 2).mean())})
                # the same held-out drawing, but with a whole sector hidden instead
                w = wedge_mask(coords, a.sector)
                wm = torch.zeros(n, dtype=torch.bool)
                wm[w] = True
                wp = model(graph_for(patches, coords, wm, mesh))["node_pred"]
                pv, tv = wp[w].flatten(), patches[w].flatten()
                r = float(torch.corrcoef(torch.stack([pv, tv]))[0, 1]) if w.numel() > 2 else float("nan")
                val[-1].update({"sector": float(((pv - tv) ** 2).mean()), "sector_n": int(w.numel()),
                                "sector_r": r,
                                "sector_mean_mse": float(((patches[~wm].mean(0) - patches[wm]) ** 2).mean())})
    sec_mse = sum(v["sector"] for v in val) / len(val)
    sec_r = sum(v["sector_r"] for v in val) / len(val)
    print(f"held-out sector: model mse {sec_mse:.4f} r {sec_r:.3f} "
          f"({sum(v['sector_n'] for v in val) // len(val)} nodes)", flush=True)
    val_mse = sum(v["mse"] for v in val) / len(val)
    mean_mse = sum(v["mean_mse"] for v in val) / len(val)
    print(f"held-out 50% mask: model mse {val_mse:.4f} · "
          f"mean-patch {mean_mse:.4f} ({mean_mse / val_mse:.2f}x)", flush=True)

    torch.save({"state_dict": model.state_dict(), "config": vars(cfg),
                "opt": opt.state_dict(), "sched": sched.state_dict(),
                "step": a.steps - 1, "gen_state": gen.get_state(),
                "rng_state": torch.get_rng_state()}, ckpt)
    metrics = {"config": vars(cfg), "params": model.n_params(),
               "history": history, "val_mse_50pct": val_mse,
               "sector_mse": sec_mse, "sector_r": sec_r, "val": val,
               "val_mean_patch_mse": mean_mse,
               "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
