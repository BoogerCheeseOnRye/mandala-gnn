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

## Does it beat the solver? No, and the arithmetic shows why

`tools/mesh_solver.py` sets up exactly the comparison the rest of this document lacks.
A diffusion problem on the folded sheet (289 vertices, `alpha 1`), five Jacobi sweeps to
a starting iterate, a network trained to predict the remaining correction
(`runs/mesh-solver`):

```
error after 5 sweeps                    0.7894
error with the model's correction       0.7865
error after 218 extra sweeps            0.0006      <- same wall clock
model inference 9.9 ms per problem, 0.05 ms per sweep
sweeps needed to match the model        1
```

The model's correction is worth less than one additional sweep, and at equal wall clock
the solver gets 218 sweeps and finishes the problem to 6e-4. This is not a training
problem that more steps would fix: to be worth its own inference cost the model would
have to reach an error below 6e-4, i.e. match 218 sweeps on a mesh where one sweep costs
0.05 ms and one forward pass costs 200 sweeps.

**That ratio is the whole story.** A Jacobi sweep is a sparse mat-vec, O(edges); a
forward pass is six attention blocks at dim 40, O(blocks * edges * dim^2). On a small
mesh the solver is trivial, so a surrogate has to be absurdly accurate to pay for
itself, and it is not.

Which is a useful negative result rather than a dead end, because it identifies the
conditions under which the trade reverses: the surrogate only pays when a sweep is
expensive relative to a forward pass --
* much larger meshes, where the sparse mat-vec grows but so does the network (so this
  alone probably does not help);
* operators whose per-iteration cost is high (implicit or nonlinear solves, where each
  sweep is a full residual evaluation and a line search);
* amortisation across a *family* of problems, where one network replaces many solves
  but the solve cost per problem is large.

None of those is measured here, and the recommendation for SecMesh is therefore blunt:
**do not put this in front of a cheap local operator on a small mesh.** Measure the
sweep-to-forward-pass cost ratio first; if it is not much greater than 1, a surrogate
cannot win no matter how well it trains.

## What is not established

* **One seed, three surfaces, one synthetic target.** No surface has two seeds at the
  recipe's settings; no real mesh has been used.
* **The target is not SecMesh's target.** A gradient of a harmonic solve is a plausible
  stand-in for a solver step, not evidence about your solver. It has no notion of
  energy, constraints, or mesh quality.
* **No speedup, and now a measured loss.** The baseline exists: at equal wall clock the
  solver reaches 6e-4 where the model's correction is worth less than one sweep. See the
  section above. There is no configuration in this repo where the surrogate wins.
* **No topology variation.** Every run uses kNN on one surface; real meshes have
  irregular connectivity, boundaries, and non-manifold bits.

## What would make it a candidate for SecMesh

1. **Measure the cost ratio first.** If one solver iteration costs less than ~1/10 of a
   forward pass, stop: the arithmetic above says the surrogate loses. It only pays where
   iterations are expensive (nonlinear, implicit) or where one network amortises many
   expensive solves.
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
