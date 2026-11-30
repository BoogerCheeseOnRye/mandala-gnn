"""Does a learned correction beat running more iterations, at equal wall clock?

The only comparison that matters for a solver surrogate. Builds a diffusion problem on
a surface, solves it exactly (dense reference), runs a fixed number of Jacobi sweeps,
and trains a network to predict the remaining correction from those sweeps. Then it
compares:

  * the error of the sweep-5 iterate, unassisted;
  * the error after the network's correction;
  * the error after spending the network's inference time on more sweeps.

That last line is the honest baseline: if the network is not better than the iterations
it costs, it is a curiosity, not a surrogate.

    python tools/mesh_solver.py --shape fold --steps 800 --sweeps 5
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "mesh_field", os.path.join(os.path.dirname(os.path.abspath(__file__)), "mesh_field.py"))
mf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mf)

from mandalanet.graph import Graph, knn_edges          # noqa: E402
from mandalanet.layers import RadialBlock             # noqa: E402


# --------------------------------------------------------------------------- #
# the linear problem and one sweep
# --------------------------------------------------------------------------- #
def problem(pos, edge_index, alpha=40.0, beta=0.0, nrm=None, seed=0):
    """Reference solution and the operator pieces needed for a Jacobi sweep."""
    n = pos.shape[0]
    src, dst = edge_index
    w = 1.0 / (pos[dst] - pos[src]).norm(dim=-1).clamp(min=1e-6)
    if nrm is not None and beta:
        w = w * torch.exp(-beta * (1.0 - (nrm[src] * nrm[dst]).sum(-1)))
    a = torch.zeros((n, n), dtype=torch.float64)
    a.index_put_((src, dst), w.double(), accumulate=True)
    deg = a.sum(1)
    lap = torch.diag(deg) - a
    g = torch.Generator().manual_seed(seed)
    # pins: two vertices, uniformly chosen, at least a third of the diameter apart
    d = torch.cdist(pos, pos)
    i = int(torch.randint(0, n, (1,), generator=g))
    far = d[i] > 0.33 * float(d.max())
    j = int(torch.multinomial(far.float()[:n], 1, generator=g))
    b = torch.zeros(n, dtype=torch.float64)
    b[i], b[j] = 1.0, -1.0
    ystar = torch.linalg.solve(torch.eye(n, dtype=torch.float64) + alpha * lap, b).float()
    # jacobi on (I + alpha L) y = b: diagonal is 1 + alpha deg, off-diagonal -alpha A
    inv_diag = (1.0 + alpha * deg).reciprocal().float()
    return ystar, b.float(), a.float(), inv_diag, (i, j)


def sweep(y, b, a, inv_diag):
    return (b + (y @ a)) * inv_diag


def err(y, ystar):
    return float((y - ystar).norm() / ystar.norm())


# --------------------------------------------------------------------------- #
# model: predict the correction to the sweep-5 iterate
# --------------------------------------------------------------------------- #
class Corrector(nn.Module):
    def __init__(self, edge_dim, dim=48, blocks=6, heads=4, dropout=0.0):
        super().__init__()
        self.inp = nn.Linear(2, dim)
        self.blocks = nn.ModuleList(
            [RadialBlock(dim, edge_dim, heads, dropout, 2.0, True) for _ in range(blocks)])
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
                                  nn.Linear(dim, 1))

    def forward(self, g, feat):
        h = self.inp(g.x)
        for blk in self.blocks:
            h, _ = blk(h, g, feat)
        return self.head(h)[:, 0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shape", default="fold")
    p.add_argument("--level", type=int, default=2)
    p.add_argument("--beta", type=float, default=12.0)
    # alpha sets the conditioning. At 40 one sweep moves the error from 1.0 to 0.98 and
    # 200 sweeps do not help, which makes any comparison vacuous; at 1.0 the iterate
    # moves 0.93 -> 0.79 (5 sweeps) -> 0.03 (100), which leaves room in both directions.
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--sweeps", type=int, default=5)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--dim", type=int, default=48)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--train-problems", type=int, default=64)
    p.add_argument("--out", default="runs/mesh-solver")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)

    pos, nrm = mf.build_shape(a.shape, a.level)
    edge_index = knn_edges(pos, k=8)
    feats = "relpos"
    feat = mf.edge_features(pos, nrm, edge_index, feats)
    n = pos.shape[0]
    graph = Graph(x=torch.zeros(n, 2), pos=pos, edge_index=edge_index)

    # a pool of training problems: the network has to generalise across pin placement
    problems = [problem(pos, edge_index, alpha=a.alpha, beta=a.beta, nrm=nrm,
                        seed=1000 + s)
                for s in range(a.train_problems)]
    # a held-out problem it has never seen
    ys_test, b_test, a_test, inv_test, pins_test = problem(
        pos, edge_index, alpha=a.alpha, beta=a.beta, nrm=nrm, seed=99)

    def iterate(prob, k):
        ystar, b, aop, inv, _ = prob
        y = torch.zeros_like(ystar)
        for _ in range(k):
            y = sweep(y, b, aop, inv)
        return y

    model = Corrector(feat.shape[1], a.dim)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.1)
    hist = []
    for step in range(a.steps):
        ystar, b, aop, inv, _ = problems[step % len(problems)]
        y = torch.zeros_like(ystar)
        for _ in range(a.sweeps):
            y = sweep(y, b, aop, inv)
        # the pins are the only "observed" data; everything else is the sweep state
        pin_mask = (b != 0).float()
        x = torch.stack([y, pin_mask], -1)
        delta = model(graph.with_x(x), feat)
        loss = ((y + delta - ystar) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % max(1, a.steps // 5) == 0:
            hist.append(float(loss.detach()))

    # ---- the comparison, on the held-out problem ----
    model.eval()
    y5 = iterate((ys_test, b_test, a_test, inv_test, pins_test), a.sweeps)
    pin_mask = (b_test != 0).float()
    with torch.no_grad():
        t0 = time.perf_counter()
        delta = model(graph.with_x(torch.stack([y5, pin_mask], -1)), feat)
        t_model = time.perf_counter() - t0
    y_model = y5 + delta

    t0 = time.perf_counter()
    _ = sweep(y5, b_test, a_test, inv_test)
    t_sweep = time.perf_counter() - t0
    extra_sweeps = int(t_model / t_sweep) if t_sweep > 0 else 0

    y_extra = y5.clone()
    for _ in range(extra_sweeps):
        y_extra = sweep(y_extra, b_test, a_test, inv_test)

    curve = []
    y = y5.clone()
    for k in range(1, 31):
        y = sweep(y, b_test, a_test, inv_test)
        curve.append({"extra_sweeps": k, "rel_err": err(y, ys_test)})

    res = {
        "config": vars(a),
        "metrics": {
            "nodes": int(n),
            "sweeps": a.sweeps,
            "err_after_sweeps": err(y5, ys_test),
            "err_model_correction": err(y_model, ys_test),
            "err_equal_time_sweeps": err(y_extra, ys_test),
            "extra_sweeps_affordable": extra_sweeps,
            "ms_model": 1e3 * t_model,
            "ms_sweep": 1e3 * t_sweep,
            "curve": curve,
        },
        "history": hist,
    }
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.shape}-{a.sweeps}sweeps"
    with open(os.path.join(a.out, f"{tag}.json"), "w") as fh:
        json.dump(res, fh, indent=2)

    m = res["metrics"]
    print(f"{a.shape}: {n} nodes, {a.sweeps} sweeps")
    print(f"  error after {a.sweeps} sweeps      {m['err_after_sweeps']:.4f}")
    print(f"  error with model correction     {m['err_model_correction']:.4f}")
    print(f"  error with {extra_sweeps} extra sweeps      {m['err_equal_time_sweeps']:.4f}"
          f"   (equal wall clock: {m['ms_model']:.1f} ms model vs "
          f"{m['ms_sweep']:.2f} ms/sweep)")
    want = [c["extra_sweeps"] for c in curve
            if c["rel_err"] <= m["err_model_correction"]]
    print(f"  sweeps needed to match the model: {want[0] if want else '>30'}")


if __name__ == "__main__":
    main()
