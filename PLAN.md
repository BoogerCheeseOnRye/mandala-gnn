# Plan

Written 2026-11-30. This is the ordered plan, not a wish list: every branch has a
measured starting point, a decision rule, and an estimated cost. `docs/results.md` is
the record of what has already been measured; this file is what happens next and why.

## 1. Where things actually stand

Closed, with measurements (details in `docs/results.md`):

| line | outcome | evidence |
|---|---|---|
| loop / chaos depth | buys convergence speed, nothing at convergence | 0.985 / 0.986 / 0.987 at 1600 steps |
| lattice shape (hex vs rewired) | a tie | 0.985 / 0.985, no-edges 0.823 |
| edge geometry + gate | **the asset** | 7x val MSE without harmonics, 54x without the gate |
| mesh inpainting recipe | works on 3 surfaces, pose-robust | 0.95 rotated / 0.95 interp on the torus |
| mesh as a solver surrogate | **loses** | 200 sweeps at equal wall clock reach 6e-4, the model's correction is worth <1 sweep; stalled regime (alpha 4) gives no gain either |
| the reconstruction task at mask 0.2 | **the metric is saturated** | val 0.987 +/- 0.003 at every mask ratio |

That last row is the important one for the future of this repo. The story so far --
"everything converges to 0.985, the lattice buys nothing" -- is partly an artifact of a
saturated metric on a task that is too easy to distinguish architectures. Changing
`--mask-ratio` does nothing to val (0.9843 / 0.9856 / 0.9874 at 0.7 / 0.5 / 0.2) because
it only changes training-time dropout; the evaluation partition is fixed.

## 2. The live claim: extrapolation around the drawing's symmetry

Every run already reports `wedge_corr`: the model must reconstruct an entire held-out
1/8 sector, i.e. it must use the drawing's *symmetry* rather than copy a neighbour.
Honeycomb, 400 steps, 3 seeds, 405k parameters:

| arm | val_corr | **wedge_corr** |
|---|---|---|
| geometric edges + gate | 0.988 +/- 0.003 | **0.919 +/- 0.011** (0.904 / 0.928 / 0.924) |
| no edges (`--mesh none`) | 0.862 +/- 0.015 | **0.110 +/- 0.223** (0.352 / -0.186 / 0.164) |
| no gate | 0.623 | 0.024 |
| no harmonics | 0.669 | 0.038 |

The sector separates the arms by 8x on means and 37x on single seeds, where val separates
them by 1.6x. And the shape of the failure is the interesting part: without geometric
edges the model does not degrade gracefully, it lands *below the mean baseline* on one
seed -- it has no mechanism for relating a sector to its mirror image.

This is the claim worth having: **geometric edge features are what make a GNN extrapolate
around a drawing's symmetry, and a saturated reconstruction metric hides that completely.**
It is one drawing and one seed-count away from being a result, which is what branch A is for.

## 3. Branches

### A. Make the sector claim solid (primary; ~3 h of CPU, ~40 min of my time)
1. **A1 (done)**: 3 seeds at 400 steps, base vs no-edges. Gap 0.81 against a base sd of
   0.011 -- and it did not survive (below).
2. **A2 (done, and it corrected A1)**: at 1600 steps the sector gap is 0.164, not 8x:
   base 0.9871 +- 0.0007 (3 seeds), rewired 0.9812 (1 seed), no edges 0.8234 +- 0.0025
   (2 seeds). The 400-step gap was convergence speed for the third time in this repo.
   The surviving claim is "geometric edges buy 0.164 of symmetry extrapolation at
   convergence", not "they are what makes it possible". Lattice shape is still nothing.
3. **A3 (done, and it caught a bad control)**: `--mesh none` was a grid with edges
   removed, i.e. a different node set -- it confounded "no graph" with "different
   lattice". Added `--drop-edges` (same nodes, no edges). Corrected, 1600 steps:
   honeycomb 0.9871 +- 0.0007 vs 0.5378 +- 0.0006 (gap 0.449, 340x the spread); star
   mandala on rings 0.9987 vs 0.683 (gap 0.316). The claim replicates, and the matched
   control makes it stronger. The rings is a replication of direction, not magnitude
   (61 nodes, a 7-cell sector, 0.59-0.78 spread on the control arm).
4. **A4 and B (both done)**: the sector ladder at 1600 steps, 2 seeds each -- 1/8 0.9871,
   1/4 0.9743, 1/2 0.9444 for the full model, against 0.5378 and 0.1138 for the matched
   no-graph control. A dose-response: the gap grows 0.449 -> 0.831 as the hole grows, the
   full model degrades 0.043 where the graph-less one loses 0.424. This is now the repo's
   headline claim and it satisfies the promotion rule (two drawings, matched control,
   converged budget, seed-stable, monotone).
- **Promotion rule**: claim it only if the gap exceeds 3x the pooled sd at 1600 steps on
  *both* drawings, and the sign is the same on all seeds. Otherwise record it as a
  400-step effect and say so.

### B. Does the task have a real ceiling? (~1 h CPU)
Sector ladder 1/8 -> 1/4 -> 3/8 with the base arm, 1600 steps. A graceful decay is a
difficulty curve worth a figure; a cliff is a limit worth naming. This is the difference
between "the model works" and "the model works up to here", and the second is more useful.

### C. Close the negatives (30 min, no compute)
One page, `docs/negatives.md`, collecting the four closed lines with their numbers: the
loop, the lattice, the mesh recipe's limits, and the solver-surrogate loss. Link it from
the README and the site. The distinguishing feature of this repo is that it reports what
did not work with the same care as what did, and right now that is scattered across ten
sections of `results.md`.

### D. Product polish (only after A and B)
The repo is already 3.4k lines of package, 25 tools, a site, a paper page and tests, so
"flesh it out" is not the bottleneck. Anything here -- a public-API example, a
`reproduce.sh` that recomputes the headline table -- is worth doing *after* the headline
table is the one from branch A.

### E. Stress-test the headline claim (started)
The rebuttal a reviewer will write: "your no-edges control is crippled, a global-mixing
model would match you". `--global-edges` answers it: all-pairs ties at 400 steps
(0.910 vs 0.919) and falls behind at 650 (0.938 vs 0.966) at 6.5x the cost per step
(`runs/global*`, `runs/base650-*`). So relational mixing is necessary, its *shape* is
nothing, but its *locality* is not free either. Remaining: a second seed for the 650-step
all-pairs arm, and the 1600-step comparison (~11 min per seed, does not fit one command).

### F. Transfer across drawings (started, one result in)
`tools/synth_gnn.py` now scores a held-out sector and a matched no-graph control on frozen
synthetic eval seeds: graph 0.571 +- 0.004 against 0.426 +- 0.005 on unseen drawings, with
the control below the mean-patch floor. Mechanism transfers; competence does not (0.571
against 0.987 in-distribution). Doubling the budget to 3000 steps gives 0.615 with every
layout improving and the training loss still falling, so the transfer number is a lower
bound rather than a ceiling -- unfinished training, not (only) missing data. The 9000-step run is now done (chained with the new `--resume`):
0.567 -> 0.615 -> 0.655, with the per-1500-step gain falling 0.048 -> 0.010. So the gap is
not budget; the candidates left are capacity, one-layout-per-step data breadth, and task
difficulty. Data breadth is now tested and rejected: three layouts per
update gives 0.616 at 3x the compute per update, where serial training buys the same 0.048
for 2x. Capacity is now tested too: `--dim 128` (1.56M parameters
against 405k) gives 0.550 against 0.567 at equal steps and would be 4x worse at equal
compute. So **the transfer line is closed**: budget helps sublinearly, breadth and capacity
do not help at all, and the remaining gap to 0.99 is a pretraining-and-scale question, i.e.
a different project. The layout ordering is now explained and retired:
`tools/sector_diag.py` shows chart/rings/hex score 6.7 / 14.7 / 50.7 nodes per held-out
sector, perfectly monotone in the score, so the ordering is a sample-size artefact and not
a property of the layouts. Cross-layout comparisons in this repo are not like-for-like;
within a layout, and for graph-vs-no-graph on the same nodes, everything stands.

## 4. Order

1. **A2** (1600 steps, base / none / rewired, 3 seeds) -- decides whether the claim
   survives convergence. Everything else depends on the answer.
2. A3 (second drawing) at the budget A2 selects.
3. B (sector ladder) at that budget.
4. C, then update README / site / paper with whichever claim survived.
5. D.

## 5. What I will not do

* Run the mesh surrogate further. Both regimes are measured and both lose; more compute
  there buys nothing.
* Tune `--mask-ratio` as a "hardness" knob. It does not move the metric.
* Report a 400-step result at 1600 steps' authority. That mistake has been made twice in
  this repo already and is why A2 comes first.
