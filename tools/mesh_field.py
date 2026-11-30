"""Does the geometry-aware message passing transfer off the drawings?

A real surface (icosphere / torus / perturbed sheet), kNN edges, and a scalar
field that is a solver intermediate rather than a decoration: the steady state of
a diffusion equation with two pinned vertices, i.e. the harmonic function a mesh
optimiser would have to relax. One region is held out and has to be filled in
from the rest.

Two arms, identical parameter count and depth:

  geom   mesh-native edge features -- RBF length, tangent-plane azimuth
         harmonics, normal agreement and signed dihedral -- with the learned
         edge gate. This is the candidate.
  plain  RBF length only, the other six channels zeroed, no gate. A generic GNN
         with the same edges and the same number of weights.

If `geom` wins by the margin the drawings show, the architecture has something to
say about meshes. If it ties, the drawings results were about the drawings.

    python tools/mesh_field.py --shape ico --steps 800 --seeds 2

Status: the rig is not stable across seeds yet. On the folded surface seed 0 trains
and seed 1 collapses in both arms; do not read a single-seed number from this tool as
a result. See "Mesh transfer on a folded surface" in docs/results.md.
    python tools/mesh_field.py --shape torus --arm geom --steps 200 --seeds 1

Note what is *not* reused: `EdgeGeometry` in `mandalanet.graph` is 2D (`atan2` on
the first two coordinates, radii from the sketch centre), so a mesh needs its own
edge features. That is the point of the exercise.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics as st
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mandalanet.graph import Graph, knn_edges
from mandalanet.layers import RadialBlock
from mandalanet.model import masked_corr, masked_mse


# --------------------------------------------------------------------------- #
# surfaces: vertices, faces, unit normals
# --------------------------------------------------------------------------- #
def icosphere(level: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    t = (1.0 + 5.0 ** 0.5) / 2.0
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
         (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
         (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
         (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
         (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [torch.tensor(p, dtype=torch.float64) for p in v]
    faces = list(f)
    for _ in range(level):
        cache: dict[tuple[int, int], int] = {}

        def mid(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = (verts[a] + verts[b]) / 2.0
                verts.append(m / m.norm())
                cache[key] = len(verts) - 1
            return cache[key]

        new = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new
    pos = torch.stack(verts)
    # every vertex must be on the unit sphere, the original twelve included:
    # they start at norm 1.9 and would otherwise leave spikes in the surface
    pos = pos / pos.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    return pos.float(), pos.float()


def torus(nu: int = 30, nv: int = 14, big: float = 1.0, small: float = 0.4):
    u = torch.linspace(0, 2 * math.pi, nu + 1)[:-1]
    v = torch.linspace(0, 2 * math.pi, nv + 1)[:-1]
    uu, vv = torch.meshgrid(u, v, indexing="ij")
    x = (big + small * torch.cos(vv)) * torch.cos(uu)
    y = (big + small * torch.cos(vv)) * torch.sin(uu)
    z = small * torch.sin(vv)
    pos = torch.stack([x, y, z], -1).reshape(-1, 3)
    nrm = torch.stack([torch.cos(vv) * torch.cos(uu),
                       torch.cos(vv) * torch.sin(uu),
                       torch.sin(vv)], -1).reshape(-1, 3)
    return pos, nrm / nrm.norm(dim=-1, keepdim=True).clamp(min=1e-9)


def sheet(n: int = 18, amp: float = 0.22):
    g = torch.linspace(-1, 1, n)
    xx, yy = torch.meshgrid(g, g, indexing="ij")
    z = amp * torch.sin(math.pi * xx) * torch.cos(math.pi * yy)
    pos = torch.stack([xx, yy, z], -1).reshape(-1, 3)
    # normals by finite differences of the analytic surface
    dzdx = amp * math.pi * torch.cos(math.pi * xx) * torch.cos(math.pi * yy)
    dzdy = -amp * math.pi * torch.sin(math.pi * xx) * torch.sin(math.pi * yy)
    nrm = torch.stack([-dzdx, -dzdy, torch.ones_like(dzdx)], -1).reshape(-1, 3)
    return pos, nrm / nrm.norm(dim=-1, keepdim=True).clamp(min=1e-9)


def folded_sheet(n: int = 17, theta_deg: float = 90.0):
    """A V-valley: two flat sheets meeting along x=0 at `theta_deg`.

    This exists to break locality. A diffusion field with the crease weighted down
    cannot be reached by averaging across the fold, so a model has to know where the
    fold *is* -- which is the geometry the edge features carry and a length-only
    control does not.
    """
    a = math.radians(theta_deg) / 2.0
    g = torch.linspace(-1, 1, n)
    xx, yy = torch.meshgrid(g, g, indexing="ij")
    pos = torch.stack([xx * math.cos(a), yy, xx.abs() * math.sin(a)], -1).reshape(-1, 3)
    nx = torch.where(xx < 0, torch.full_like(xx, math.sin(a)),
                     torch.full_like(xx, -math.sin(a)))
    nrm = torch.stack([nx, torch.zeros_like(xx), torch.full_like(xx, math.cos(a))],
                      -1).reshape(-1, 3)
    return pos, nrm


SHAPES = {"ico": icosphere, "torus": torus, "sheet": sheet, "fold": folded_sheet}


def build_shape(name: str, level: int):
    """Resolution is set by `level` so the receptive field can cover the surface:
    a hole the model cannot see across would measure depth, not edge features."""
    if name == "ico":
        return icosphere(level)
    if name == "torus":
        return torus(nu=max(8, 6 * level), nv=max(6, 3 * level))
    if name == "fold":
        return folded_sheet(n=max(9, 8 * level + 1))
    return sheet(n=max(8, 4 * level))


# --------------------------------------------------------------------------- #
# the field: steady state of a diffusion equation with pinned vertices
# --------------------------------------------------------------------------- #
def harmonic_field(pos: torch.Tensor, edge_index: torch.Tensor, alpha: float = 8.0,
                   nrm: torch.Tensor | None = None, beta: float = 0.0):
    """Solve (I + alpha L) y = b, b = +1 / -1 at two pinned vertices.

    This is what a relaxation solver converges to, so predicting it is a stand-in
    for predicting a solver intermediate. Uses the length-weighted graph
    Laplacian (not cotangent: this is not a FEM claim, it is a diffusion field).
    """
    n = pos.shape[0]
    src, dst = edge_index
    w = 1.0 / (pos[dst] - pos[src]).norm(dim=-1).clamp(min=1e-6)
    if nrm is not None and beta:
        # a crease is a barrier: conductance falls with the fold angle
        fold = 1.0 - (nrm[src] * nrm[dst]).sum(-1)
        w = w * torch.exp(-beta * fold)
    a = torch.zeros((n, n), dtype=torch.float64)
    a.index_put_((src, dst), w.double(), accumulate=True)
    deg = a.sum(1)
    lap = torch.diag(deg) - a
    # pin the two vertices farthest apart in Euclidean distance
    dist = torch.cdist(pos.double(), pos.double())
    i, j = divmod(int(dist.argmax()), n)
    b = torch.zeros(n, dtype=torch.float64)
    b[i], b[j] = 1.0, -1.0
    y = torch.linalg.solve(torch.eye(n, dtype=torch.float64) + alpha * lap, b)
    y = (y - y.mean()) / y.std().clamp(min=1e-9)
    return y.float(), i, j


def gradient_field(pos: torch.Tensor, edge_index: torch.Tensor,
                   y: torch.Tensor) -> torch.Tensor:
    """Per-vertex discrete gradient of the field: a *step direction* rather than a
    value, and unlike a scalar it rotates with the mesh.

    This is the mesh-side stand-in for what a solver surrogate would predict -- the
    direction it should move a vertex -- and it is the only target here for which
    rotation augmentation is a legitimate operation rather than a corrupted one.
    """
    src, dst = edge_index
    d = pos[dst] - pos[src]
    r2 = (d ** 2).sum(-1, keepdim=True).clamp(min=1e-12)
    comp = (y[dst] - y[src]).unsqueeze(-1) * d / r2
    acc = torch.zeros((pos.shape[0], 3), dtype=torch.float64)
    acc.index_add_(0, dst, comp.double())
    cnt = torch.zeros(pos.shape[0], dtype=torch.float64).index_add_(
        0, dst, torch.ones(dst.shape[0], dtype=torch.float64))
    g = (acc / cnt.clamp(min=1).unsqueeze(-1)).float()
    return g / g.norm(dim=-1, keepdim=True).mean().clamp(min=1e-9)


def cosine_sim(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    if int(mask.sum()) == 0:
        return 0.0
    p, t = pred[mask], target[mask]
    cos = (p * t).sum(-1) / (p.norm(dim=-1) * t.norm(dim=-1)).clamp(min=1e-9)
    return float(cos.mean())


def held_out_ball(pos: torch.Tensor, pins: tuple[int, int], frac: float = 0.2,
                  centre: int | None = None):
    """A contiguous patch of vertices, the mesh version of the held-out wedge."""
    n = pos.shape[0]
    d = torch.cdist(pos, pos)
    # centre away from both pins, so the patch is not trivially interpolated
    if centre is None:
        centre = int((d[:, list(pins)].min(dim=1).values).argmax())
    order = d[centre].argsort()
    radius = d[centre][order[int(frac * n)]]
    return d[centre] <= radius


# --------------------------------------------------------------------------- #
# mesh-native edge features
# --------------------------------------------------------------------------- #
def edge_features(pos: torch.Tensor, nrm: torch.Tensor, edge_index: torch.Tensor,
                  arm: str, bins: int = 8, harmonics: int = 2) -> torch.Tensor:
    src, dst = edge_index
    d = pos[dst] - pos[src]
    r = d.norm(dim=-1, keepdim=True)
    med = r.median().clamp(min=1e-6)
    centres = torch.logspace(-1.2, 0.9, bins)
    rbf = torch.exp(-((r / med - centres) ** 2) / (0.55 ** 2))
    extra = 2 * harmonics + 2
    if arm == "plain":
        return torch.cat([rbf, torch.zeros((r.shape[0], extra))], -1)

    dhat = d / r.clamp(min=1e-9)
    if arm == "relpos":
        # the control that matters: a generic GNN's relative displacement, in
        # world coordinates (EGNN-style, equivariant rather than invariant). Same
        # slot budget as `geom`, so a win here would mean the invariant mesh
        # features are not special.
        rel = torch.cat([dhat, (r / med - 1.0)], -1)                  # 4 slots
        pad = torch.zeros((rel.shape[0], extra - rel.shape[1]))
        return torch.cat([rbf, rel, pad], -1)
    ni, nj = nrm[src], nrm[dst]
    if arm == "inv":
        # No frame at all, and therefore genuinely invariant: how much of the edge
        # is in the tangent plane versus along the normal, plus the fold. Every
        # quantity below is unchanged by a rigid rotation of the whole mesh.
        #
        # A per-vertex tangent frame was tried three times and cannot be anchored
        # canonically: on a symmetric mesh the neighbour offsets cancel, so any
        # selection rule is tie-unstable under float noise (see docs/results.md).
        along = (d * ni).sum(-1, keepdim=True).abs() / r.clamp(min=1e-9)
        agree = (ni * nj).sum(-1, keepdim=True)
        fold = (torch.cross(ni, nj, dim=-1) * (d / r.clamp(min=1e-9))).sum(-1, keepdim=True)
        inplane = (1.0 - along ** 2).clamp(min=0.0).sqrt()
        inv = torch.cat([inplane, along, agree, fold], -1)
        pad = torch.zeros((inv.shape[0], extra - inv.shape[1]))
        return torch.cat([rbf, inv, pad], -1)
    # NOTE: this frame is anchored to a *world* axis, so the azimuth harmonics are
    # NOT rotation invariant -- measured change of 2.0 under a rigid transform.
    # Two attempts at a covariant frame failed (see docs/results.md, "Known
    # defect"); this is the version every reported number was produced with.
    ref = torch.where(ni[:, 2:3].abs() < 0.9,
                      torch.tensor([0.0, 0.0, 1.0]), torch.tensor([1.0, 0.0, 0.0]))
    t1 = torch.cross(ni, ref.expand_as(ni), dim=-1)
    t1 = t1 / t1.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    t2 = torch.cross(ni, t1, dim=-1)
    phi = torch.atan2((dhat * t2).sum(-1), (dhat * t1).sum(-1))
    k = torch.arange(1, harmonics + 1, dtype=phi.dtype)
    ang = torch.cat([torch.cos(k * phi[:, None]), torch.sin(k * phi[:, None])], -1)
    agree = (ni * nj).sum(-1, keepdim=True)                    # cos of the fold
    fold = (torch.cross(ni, nj, dim=-1) * dhat).sum(-1, keepdim=True)
    return torch.cat([rbf, ang, agree, fold], -1)


class MeshNet(nn.Module):
    def __init__(self, in_dim: int, edge_dim: int, out_dim: int = 1, dim: int = 64,
                 depth: int = 3, blocks: int = 2, heads: int = 4,
                 dropout: float = 0.1, gate: bool = True):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [RadialBlock(dim, edge_dim, heads, dropout, 2.0, gate)
             for _ in range(depth * blocks)]
        )
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
                                  nn.Linear(dim, out_dim))

    def forward(self, g: Graph, edge_feat: torch.Tensor):
        h = self.drop(self.inp(g.x))
        gates = []
        for blk in self.blocks:
            h, gate = blk(h, g, edge_feat)
            if gate is not None:
                gates.append(gate.mean(0))
        gate_mean = torch.stack(gates).mean() if gates else h.new_zeros(())
        return {"node_pred": self.head(h), "gate_mean": gate_mean}

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
def run(shape: str, arm: str, args) -> dict:
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    pos, nrm = build_shape(shape, args.level)
    edge_index = knn_edges(pos, k=args.k)
    y, i, j = harmonic_field(pos, edge_index, alpha=args.alpha, nrm=nrm,
                             beta=args.beta)
    hole_centre = None
    if shape == "fold":
        # straddle the crease, or the patch is ordinary interpolation again
        hole_centre = int(pos.norm(dim=-1).argmin())
    hole = held_out_ball(pos, (i, j), args.hole, centre=hole_centre)
    if arm.startswith("plain"):
        feats = "plain"
    elif arm.startswith("relpos"):
        feats = "relpos"
    elif arm.startswith("inv"):
        feats = "inv"
    else:
        feats = "geom"
    gate = not arm.endswith("nogate")
    feat = edge_features(pos, nrm, edge_index, feats)
    if args.target == "grad":
        y = gradient_field(pos, edge_index, y)
        in_dim, out_dim, n_out = 4, 3, 3
    else:
        y = y[:, None]
        in_dim, out_dim, n_out = 2, 1, 1
    g = Graph(x=torch.zeros(pos.shape[0], in_dim), pos=pos, edge_index=edge_index)
    model = MeshNet(in_dim, feat.shape[1], out_dim, args.dim, args.depth, args.blocks,
                    args.heads, args.dropout, gate=gate)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps,
                                                       eta_min=args.lr * 0.1)
    n = pos.shape[0]
    gen = torch.Generator().manual_seed(args.seed)
    history = []
    for step in range(args.steps):
        # random gaps inside the observed region; the hole is never supervised
        if args.augment_rotate:
            # a fresh rigid rotation each step; topology and the scalar field are
            # unchanged by it, so only the features move
            q, _ = torch.linalg.qr(torch.randn(3, 3, generator=gen))
            q = q * torch.sign(torch.det(q))
            feat_step = edge_features(pos @ q.T, nrm @ q.T, edge_index, feats)
        else:
            feat_step = feat
        keep = torch.rand(n, generator=gen) > args.mask_ratio
        # supervise the gaps, never the values the model was handed: the loss
        # and the input must not be the same set, or the run learns to copy
        gap = ~keep & ~hole
        given = keep & ~hole
        yobs = y * given.unsqueeze(-1).float() if n_out > 1 else y
        x = torch.cat([yobs, given.float().unsqueeze(-1)], -1) if n_out > 1 else \
            torch.stack([torch.where(given, y, torch.zeros_like(y)), given.float()], -1)
        out = model(g.with_x(x), feat_step)
        loss = masked_mse(out["node_pred"], y, gap[:, None].expand(-1, n_out))
        loss = loss + 1e-4 * out["gate_mean"]
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % max(1, args.steps // 5) == 0:
            history.append(float(loss.detach()))

    model.eval()   # without this every evaluation ran with dropout on
    with torch.no_grad():
        train_mask = ~hole
        if n_out > 1:
            x = torch.cat([y * train_mask.unsqueeze(-1).float(),
                           train_mask.float().unsqueeze(-1)], -1)
        else:
            x = torch.stack([torch.where(train_mask, y, torch.zeros_like(y)),
                             train_mask.float()], -1)
        out = model(g.with_x(x), feat)
        rnd = torch.rand(n, generator=torch.Generator().manual_seed(99)) < 0.2
        if n_out > 1:
            x2 = torch.cat([y * (~rnd).unsqueeze(-1).float(),
                            (~rnd).float().unsqueeze(-1)], -1)
        else:
            x2 = torch.stack([torch.where(~rnd, y, torch.zeros_like(y)),
                              (~rnd).float()], -1)
        out2 = model(g.with_x(x2), feat)
        gate_mean = float(out["gate_mean"])

        # pose test: the same graph, rigidly rotated, evaluated with the same
        # weights. A scalar target is nearly pose-independent; a gradient target
        # rotates with the mesh, which is what makes augmentation legitimate there.
        gen_r = torch.Generator().manual_seed(1234 + args.seed)
        q, _ = torch.linalg.qr(torch.randn(3, 3, generator=gen_r))
        q = q * torch.sign(torch.det(q))
        feat_rot = edge_features(pos @ q.T, nrm @ q.T, edge_index, feats)
        drift = float((feat_rot - feat).abs().max())
        out_r = model(g.with_x(x), feat_rot)
        out_r2 = model(g.with_x(x2), feat_rot)

        def score(pred, mask):
            if n_out > 1:
                return cosine_sim(pred, y, mask)
            return float(masked_corr(pred[:, :1], y, mask[:, None]))

        hole_corr = score(out["node_pred"], hole)
        interp_corr = score(out2["node_pred"], rnd)
        rot_hole = score(out_r["node_pred"], hole)
        rot_interp = score(out_r2["node_pred"], rnd)
        hole_mse = float(masked_mse(out["node_pred"], y, hole[:, None].expand(-1, n_out)))
        interp_mse = float(masked_mse(out2["node_pred"], y, rnd[:, None].expand(-1, n_out)))

    # the floor every arm has to beat: fill a node with the mean of its observed
    # neighbours. On a smooth field this is strong, which is exactly what makes a
    # field a bad benchmark if the arms cannot clear it.
    def neighbour_mean(given: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        if n_out > 1:
            tot = torch.zeros_like(y)
            tot.index_add_(0, dst, y[src] * given[src].unsqueeze(-1).float())
            cnt = torch.zeros(n).index_add_(0, dst, given[src].float())
            return tot / cnt.clamp(min=1).unsqueeze(-1)
        tot = torch.zeros(n).index_add_(0, dst, y[src, 0] * given[src].float())
        cnt = torch.zeros(n).index_add_(0, dst, given[src].float())
        return torch.where(cnt > 0, tot / cnt.clamp(min=1), torch.zeros(n))[:, None]

    def floor_score(given: torch.Tensor, mask: torch.Tensor) -> float:
        pred = neighbour_mean(given)
        if n_out > 1:
            return cosine_sim(pred, y, mask)
        return float(masked_corr(pred, y, mask[:, None]))

    floor_hole = floor_score(~hole, hole)
    floor_int = floor_score(~rnd, rnd)

    return {
        "config": {"shape": shape, "arm": arm, "target": args.target, **{k: v for k, v in vars(args).items()
                                                  if k != "func"}},
        "metrics": {"hole_corr": hole_corr, "hole_mse": hole_mse,
                    "interp_corr": interp_corr, "interp_mse": interp_mse,
                    "floor_hole_corr": floor_hole, "floor_interp_corr": floor_int,
                    "rot_hole_corr": rot_hole, "rot_interp_corr": rot_interp,
                    "feature_drift": drift,
                    "gate_mean": gate_mean, "params": model.n_params(),
                    "nodes": int(n), "edges": int(edge_index.shape[1]),
                    "hole_nodes": int(hole.sum())},
        "history": history,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shape", default="ico", choices=sorted(SHAPES))
    p.add_argument("--arm", default="both",
                   choices=["geom", "plain", "relpos", "inv", "geom_nogate",
                            "plain_nogate", "relpos_nogate", "inv_nogate",
                            "both", "all"])
    # 600 steps does not converge on the folded surface (one seed collapses to the
    # mean); 1200 reproduces at +-0.002 across seeds. Do not lower this to save time.
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--level", type=int, default=2,
                   help="resolution: icosphere subdivision level")
    p.add_argument("--k", type=int, default=8)
    # alpha 8 leaves spikes at the pins (|y| up to 4.4) and the head collapses
    # to the mean; 40 is smooth enough to train and still a real solve
    p.add_argument("--alpha", type=float, default=40.0)
    p.add_argument("--hole", type=float, default=0.2)
    p.add_argument("--augment-rotate", action="store_true",
                   help="rotate the mesh rigidly every training step, so a "
                        "coordinate-carrying arm is trained on the pose distribution "
                        "it will be evaluated in")
    p.add_argument("--target", default="scalar", choices=["scalar", "grad"],
                   help="scalar field, or its gradient (a step direction, which "
                        "rotates with the mesh)")
    p.add_argument("--beta", type=float, default=0.0,
                   help="crease barrier strength; nonzero needs a shape with normals")
    p.add_argument("--fold-angle", type=float, default=90.0)
    p.add_argument("--mask-ratio", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", default="runs/mesh-field")
    a = p.parse_args()

    if a.arm == "both":
        arms = ["geom", "plain"]
    elif a.arm == "all":
        arms = ["geom", "plain", "relpos", "inv", "geom_nogate", "plain_nogate",
                "relpos_nogate", "inv_nogate"]
    else:
        arms = [a.arm]
    rows = {}
    for seed in range(a.seed_start, a.seed_start + a.seeds):
        for arm in arms:
            a.seed = seed
            res = run(a.shape, arm, a)
            d = os.path.join(a.out, f"{a.shape}-{arm}-s{seed}")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "metrics.json"), "w") as fh:
                json.dump(res, fh, indent=2)
            rows.setdefault((a.shape, arm), []).append(res["metrics"])
            m = res["metrics"]
            print(f"{a.shape:6} {arm:6} s{seed}  hole r {m['hole_corr']:+.3f}  "
                  f"hole mse {m['hole_mse']:.4f}  interp r {m['interp_corr']:+.3f}  "
                  f"params {m['params']}", flush=True)

    print()
    print(f"{'shape':6} {'arm':6} {'hole_corr':>16} {'hole_mse':>9} {'interp_r':>10} "
          f"{'rot_int':>9} {'drift':>7} {'params':>8}")
    for (shape, arm), ms in rows.items():
        r = [x["hole_corr"] for x in ms]
        print(f"{shape:6} {arm:6} {st.mean(r):+.3f} +- {st.pstdev(r):.3f}  "
              f"{st.mean(x['hole_mse'] for x in ms):9.4f} "
              f"{st.mean(x['interp_corr'] for x in ms):10.3f} "
              f"{st.mean(x['rot_interp_corr'] for x in ms):9.3f} "
              f"{ms[0]['feature_drift']:7.2f} {ms[0]['params']:8}")


if __name__ == "__main__":
    main()
