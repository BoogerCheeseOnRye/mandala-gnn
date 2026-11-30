# What did not work, and what it taught

Every line below was an idea that looked good at a short budget, an ablation that should
have mattered, or a control that turned out to be measuring the wrong thing. Each has the
numbers that killed it, the run directories to check, and what replaced it. `docs/results.md`
has the full record; this page is the index of dead ends, kept because a research repo that
only lists its wins is not telling you anything.

## 1. Depth without weights (the chaos loop): convergence speed, not capability

**Claim:** extra passes over a shared block (`--loop N`) would buy boundary propagation
the way a second application of a diffusion operator does.

**Measured:** at 400 steps, loop=2 beat the baseline by 0.007 (`runs/loop-probe`). At 1600
steps all three arms arrive at the same place: **0.985 / 0.986 / 0.987**
(`runs/loop-long`). Stop-gradient kills it entirely; supervising the extra pass does not
rescue it.

**Why:** the block is a local operator and the task is smooth, so more depth buys a different
rate of approach to the same fixed point. The 400-step gap was measuring speed.

**Replaced by:** depth as a *parameter* budget question rather than a capacity trick. The
`depth_used` number reported by every run is the honest version.

## 2. The lattice: the graph has to exist, its shape is worthless

**Claim:** a honeycomb that matches the drawing's own hexagons should beat a generic grid or
a randomly rewired graph.

**Measured:** honeycomb **0.985 ± 0.001**, randomly rewired edges on the same positions
**0.985 ± 0.002**, grid 0.983 (`runs/long-mesh`). No separation at convergence.

**Why:** the geometric edge features do the work; the specific neighbour set contributes
variance, not signal. What matters is that *some* graph carries relative position.

**Still true** (and this is the part that survived): removing the graph entirely costs 0.45
of sector extrapolation at 1/8 held out and 0.83 at 1/2 (see `docs/results.md`,
"the graph's contribution scales with the hole"). Nor is locality optional: dropping it
entirely (`--global-edges`, all-pairs) ties at 400 steps (0.910 vs 0.919) and falls behind
at 650 (0.938 vs 0.966) at 6.5x the cost per step, so what matters is that a *local*
relation exists -- the graph's shape is nothing, but its locality is not.

## 3. A tangent frame per vertex, for meshes: cannot be anchored

**Claim:** port the 2D edge geometry (in-plane / normal components, dihedral angle) to a
mesh by giving each vertex a local frame, then port the invariants for free.

**Measured:** symmetric surfaces cancel neighbour offsets, so any frame-selection rule is
tie-unstable: rotating the mesh rotates the frame, and a different but equally valid choice
changes the features by O(1). There is no canonical anchor without a global reference.

**Replaced by:** dropping the frame. The invariant arm (`inv`) uses normal agreement plus
in-plane/out-of-plane splits, verified to be invariant to 4.2e-07 in `tests/smoke.py`, and it
is pose-robust by construction — at the cost of not being able to place a hole
(0.310 vs 1.000 for the coordinate arm).

## 4. Rotation augmentation, on a target that does not rotate

**Claim:** train on randomly rotated meshes and any arm becomes pose-robust.

**Measured:** on the scalar field, which is solved on the graph and does not rotate,
augmentation destroys the coordinate arm: interp 0.999 → **-0.674** (`runs/mesh-aug`). The
target's own drift under rotation is 0.26, so the model is being taught that its main cue is
noise.

**Replaced by:** augmentation only for targets that transform with the pose. On the
step-direction target it does what it should: 0.923 interp / 0.715 rotated without it,
0.771–0.851 / 0.841–0.858 with it (`runs/mesh-grad`, `runs/mesh-grad-aug`).

## 5. A GNN as a solver surrogate: loses by 200×

**Claim:** predict the correction to a partially converged diffusion solve, and skip
iterations.

**Measured:** five Jacobi sweeps leave 0.789 relative error; the network's correction makes
it 0.7865; the same wall clock buys 218 sweeps and reaches **0.0006**. Inference costs
9.9 ms against 0.05 ms per sweep (`runs/mesh-solver`). In the stalled regime (alpha 4) 262
sweeps buy nothing — but the model cannot beat them either (0.961 vs 0.959,
`runs/mesh-solver-stiff`).

**Why:** a sweep is a sparse mat-vec; a forward pass is six attention blocks. On a small
mesh the solver is nearly free, so a surrogate must be absurdly accurate to pay for itself.

**The general lesson:** compare the cost of one iteration with the cost of one forward pass
*before* building the surrogate. If the ratio is near 1, the surrogate loses regardless of
how well it trains. This is now the first thing `docs/mesh-surrogate.md` says.

## 6. Validation as the headline metric: saturated, and it hides architecture

**Claim:** `val_corr` around 0.99 is the model working.

**Measured:** 0.987 at mask ratio 0.2, 0.986 at 0.5, 0.984 at 0.7 — `--mask-ratio` only
sets training-time dropout, and the evaluation partition is fixed. And validation stays at
0.992 whether the model has to extrapolate an eighth of a drawing or half of it, while the
held-out sector moves 0.987 → 0.944 and the graph-less control 0.538 → 0.114.

**Replaced by:** `wedge_corr` (a whole held-out sector) as the primary metric, with the
size of that sector as the difficulty knob (`--n-sectors`).

## 7. Method errors, all caught by re-running

These are not failed ideas but failed measurements. They are here because each one produced
a number that was briefly believed.

| error | what it did | fix |
|---|---|---|
| `model.eval()` missing in the mesh tool | all early mesh numbers were measured with dropout on; the hole numbers were superseded | eval mode, asserted in the smoke test |
| `--mesh none` used as the no-graph control | it is a *grid* with edges removed: 196 nodes against the honeycomb's 203 and the rings' 61. Confounded "no graph" with "different lattice" and understated the effect by half (0.823 vs 0.538) | `--drop-edges`: same lattice, same nodes, no edges |
| 400-step results quoted at 1600-step authority | three separate claims reversed at a longer budget (loop, lattice, sector) | every claim re-checked at 1600 steps before it is written down |
| a target's invariance asserted before it was measured | the doc claimed the mesh target did not drift under rotation; measured drift is 0.26 | measure `drift` in every run, report it |
| a flaky smoke test recorded as passing | piping the suite through `tail` swallowed the exit status; the int8 check failed one run in ten because it built an unseeded model with near-tied logits | seed it, and check the exit status (`set -o pipefail`) |
| `--threads 2` results compared across harnesses | `index_add_` reductions are not deterministic: two identical mesh runs differ by up to 0.08 | ±0.06 is the honest precision of every mesh number |

## 8. Cross-layout comparisons, including "chart is easiest"

**Claim:** the synthetic layouts differ in how well the model extrapolates them (chart >
rings > hex, in four training regimes).

**Measured:** `tools/sector_diag.py` -- the held-out sector holds 6.7 nodes on the chart
lattice, 14.7 on rings and 50.7 on the honeycomb, and the score ordering is perfectly
monotone in that count. Distinct layouts, distinct sector sizes: the comparison was never
like-for-like. Not blankness (0% blank nodes on every layout; chart has the least ink and
the highest floor, yet the best score).

**Replaced by:** nothing. The ordering is retired as a finding. Within a layout the results
stand, and graph-vs-no-graph is safe because both arms are scored on the same nodes.
**Lesson:** before comparing scores across configurations, check that the configurations are
scored on the same quantity.

## What is left standing

* Geometric edge features plus the learned gate: 7× validation MSE without harmonics, 54×
  without the gate, at 1600 steps.
* The graph carries the drawing across a hole, and its worth scales with the hole: 0.449 at
  1/8 held out, 0.831 at 1/2. Replicated on two drawings with a matched control.
* A pose-robust mesh recipe (coordinates + a pose-transforming target + rotation
  augmentation), on three surfaces.
* Nothing about a learned solver surrogate that wins on compute. It does not, at this size.
