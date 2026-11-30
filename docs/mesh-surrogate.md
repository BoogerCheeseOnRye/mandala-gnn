# A mesh surrogate: what this repo can and cannot offer

Status: **an experiment with a recipe**, not a library and not a claim. Everything below
comes from `tools/mesh_field.py` and the `runs/` directories named with each number.
Read the "what is not established" section before using any of it.

## Why this exists

The drawings work (`docs/results.md`) ends in a split: the sketch's *lattice* buys
nothing at convergence, while the *geometric edge features* are worth 7x-54x validation
error. The obvious question is whether any of that survives contact with a real surface.
This document is the answer so far.

## The recipe

1. **Graph.** kNN (k=8) on the vertices of a surface, both directions.
2. **Target.** A step direction: the per-vertex discrete gradient of a diffusion field
   solved on the mesh, `sum_j (y_j - y_i)(x_j - x_i)/|x_j - x_i|^2` averaged over
   neighbours, scaled to unit mean norm. This is shape-compatible with what a solver
   would move, and -- unlike a scalar field -- **it rotates with the mesh** (verified
   2.4e-06), which is what makes the next step legal.
3. **Features.** Relative displacement `x_j - x_i` in world coordinates (3 channels),
   an RBF of edge length (8), and the learned edge gate from `mandalanet.layers`.
4. **Training.** Random rigid rotation of the mesh every step, 20 % of vertices removed
   per step as supervised gaps, one contiguous 20 % patch never supervised.
5. **Evaluation.** Filling random gaps and filling the contiguous patch, both on the
   original pose and on a rigid rotation the model never saw. Metric is mean cosine.

## Numbers

Folded sheet (289 vertices, crease barrier `beta 12`, 1200 steps), the only surface with
a crease that blocks diffusion:

| training | interp | rotated | hole |
|---|---|---|---|
| relpos, no augmentation | 0.923 | 0.715 | 0.948 |
| relpos + rotation augmentation | 0.771-0.851 | **0.841-0.858** | 0.812-0.861 |

Same recipe on two further surfaces (one seed each, `runs/mesh-transfer`):

| surface | vertices | interp | rotated | hole |
|---|---|---|---|---|
| torus | 162 | 0.952 | **0.948** | 0.883 |
| perturbed sheet | 256 | 0.894 | **0.896** | 0.848 |
| folded sheet | 289 | 0.771-0.851 | **0.841-0.858** | 0.812-0.861 |

In every case the rotated score lands within ~0.005 of the in-distribution score, which
is the point of the recipe: it does not depend on the pose it was trained in.

**Precision.** Two identical runs (same seed, same command) differ by up to 0.08,
because `index_add_` reductions on two threads are not deterministic. Treat +-0.06 as
the honest precision of every number here. Pinning `--threads 1` would fix it and double
the runtime.

## What is established

* A coordinate-carrying GNN can learn a step-direction field on three different surfaces
  to 0.85-0.95 cosine, from 20 % observed vertices.
* Rotation augmentation is what makes it survive pose change, and it is only legitimate
  because the target rotates. On a *scalar* target solved from the graph, the same
  augmentation destroys the model (interp 0.999 -> -0.674): the target does not rotate,
  so the model learns its main cue is noise.
* Invariant features (in-plane vs normal split, normal agreement, dihedral) are pose
  robust by construction -- 0.988 before and after a rotation -- but cannot resolve a
  position-dependent hole (0.310 against 1.000 for the coordinate arm). Invariants buy
  pose robustness, coordinates buy position.
* The neighbour-mean floor is reported for every run and every arm has to beat it. On a
  smooth field it reaches 0.95, which is why the crease barrier exists.

## What is not established

* **One seed, three surfaces, one synthetic target.** No surface has two seeds at the
  recipe's settings; no real mesh has been used.
* **The target is not SecMesh's target.** A gradient of a harmonic solve is a plausible
  stand-in for a solver step, not evidence about your solver. It has no notion of
  energy, constraints, or mesh quality.
* **No baseline against the solver itself.** The only comparison that matters for a
  surrogate is "does it reach the same solution faster than running more iterations".
  Nothing here measures that, so nothing here shows a speedup.
* **No topology variation.** Every run uses kNN on one surface; real meshes have
  irregular connectivity, boundaries, and non-manifold bits.

## What would make it a candidate for SecMesh

1. Replace the synthetic target with a real one: one CG or Gauss-Seidel step on a posed
   mesh, or the residual after a fixed iteration budget.
2. Measure time-to-tolerance against the solver at equal wall clock. Until that number
   exists, this is a curiosity.
3. Train on several meshes of the same family and test on a held-out one (transfer
   across shapes, not just poses).
4. Keep the pose test: a surrogate that only works in its training pose is not usable.

## Reproduce

```bash
python tools/mesh_field.py --shape torus --level 3 --beta 0 \
  --target grad --arm relpos --augment-rotate --steps 1200 --dim 64 --threads 2 \
  --out runs/mesh-transfer

python tools/mesh_field.py --shape fold --beta 12 --level 2 --target grad \
  --arm relpos --augment-rotate --steps 1200 --dim 64 --threads 2 \
  --out runs/mesh-grad-aug

python tests/smoke.py     # includes the invariance assertion and the surface checks
```
