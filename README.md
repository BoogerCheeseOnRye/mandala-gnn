# mandala-gnn

**Paper:** [arXiv-style page](https://boogercheeseonrye.github.io/mandala-gnn/arxiv.html) · [PDF](paper/main.pdf) — source in [paper/](paper/), every figure generated from `runs/`  
**Project page:** https://boogercheeseonrye.github.io/mandala-gnn/  
**Paper:** https://boogercheeseonrye.github.io/mandala-gnn/paper.html  
**Weights:** https://huggingface.co/BoogerCheeseOnRye/mandala-gnn  
**Sweeps:** https://huggingface.co/datasets/BoogerCheeseOnRye/mandala-gnn-ablations
**What did not work:** [docs/negatives.md](docs/negatives.md) — the closed lines, the numbers that killed them, and the method errors caught by re-running

![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)
![params](https://img.shields.io/badge/parameters-405%2C342-orange)

A 405,342-parameter geometric GNN that redraws a hand-drawn lattice, with a
contiguous 45° wedge of the drawing held out and never trained on.

![The live cockpit](docs/img/cockpit.jpg)

## What it is

Six of my drawings, each turned into a graph whose topology is read off the
drawing: honeycomb cells with 6-fold edges, spoke mandalas at 12- and 8-fold
symmetry, a hub-and-spoke chart. Every node owns an 8×8 px patch of the paper, so
"reconstruct" means "redraw". A mask hides 20 % of the cells for fitting, another
20 % for validation, and one whole sector that is only ever scored.

The model is a stack of geometry-biased attention blocks under a chaos pyramid:
pool by spatial cell three times, climb back with gated residual skips, and read
out per-level weighted summaries. Attention logits get a learnable bias from edge
length (RBF), edge angle (cos/sin harmonics, which is the drawing's n-fold
symmetry), both endpoint radii and the edge type; messages carry a learned gate,
so the model can close edges the drawing does not support.

The point of the repo is the third thing: an ablation log. Every claim below has
two seeds, the `rewired` and `none` controls beside it, and a `metrics.json` in
`runs/` that produced it. Half of the hypotheses lost, and the losses are kept.

## How it works

```
 drawing  ---------------->  mesh (nodes + radial/ring/spoke edges)
   |                              |
   |  one patch per node          v
   +------------------->  RadialAttention  (content + RBF length + angle
   |                        |               harmonics + endpoint radii +
   |                        |               edge gate)
   |                        v
   |                   ChaosPyramid  (cell-pool down ×3, gated residual up,
   |                        |         learned per-level read-out weights)
   |                        v
   +------------------->  patch prediction  ->  redrawn image
```

| module | what it holds |
|---|---|
| `mandalanet/lattices.py` | 16 meshes: the six hand-read 2D lattices, the 3D attempts, and the controls (`rewired`, `random`, `jitter`, `none`) |
| `mandalanet/layers.py` | `RadialAttention` and `RadialBlock` |
| `mandalanet/pyramid.py` | pooling down, gated climb up, per-level read-out mixture |
| `mandalanet/model.py` | `MandalaNet`: patch head, class head, `--loop N` |
| `mandalanet/data.py` | drawings → patches on a lattice, the train/val/wedge split |
| `mandalanet/train.py` · `ablate.py` | one run → `metrics.json`; one axis × n seeds → a report |
| `mandalanet/serve.py` · `web/` | the cockpit (`docs/cockpit.md`) |
| `tools/circuit_video.py` · `prep_art.py` · `build_pages.sh` | the two films, artwork provenance, the published site |
| `tests/smoke.py` | forward pass, pooling (2D and 3D), the loop, PyG parity when installed |

## The task

| set | what it is | what it tests |
|---|---|---|
| `train_mask` | 20 % of cells outside one sector | fitting |
| `val_mask` | a different 20 % outside that sector | generalisation |
| `wedge_mask` | one 45° sector, never trained on | symmetry inpainting |

A model that memorised positions cannot fill the wedge, because those positions
are never seen. One that carries the drawing's angular structure across the graph
can. That distinction is what the whole repo measures.

## Results

Held-out 45° sector of `hex-tessellation`, 400 steps, two seeds, square patches
(`runs/abl-hex400`):

| | wedge r | wedge MSE |
|---|---|---|
| mean-patch floor | — | 0.0154 |
| MLP, no edges, no pyramid | 0.00 | 0.0286 |
| pyramid, **no edges** (`none`) | 0.730 ± 0.002 | 0.01770 |
| **honeycomb, full model** | **0.896 ± 0.010** | **0.00280** |
| same nodes, random edges (`rewired`) | 0.878 ± 0.001 | 0.00325 |
| square grid | 0.960 ± 0.002 | 0.00235 |

* Edges are worth 6× on the wedge (0.73 → 0.90) and the pyramid another 4-5
  points over a flat stack. Remove the angular harmonic bias and the run
  collapses to 0.24; remove the edge gate, 0.08.
* **The architecture, unlike the lattice, survives a longer budget.** At 1600 steps
  the full model is 0.985 ± 0.001; `--harmonics 0` is 0.912 with **7×** the
  validation error, and `--no-edge-gate` is 0.419 with **54×**. Those are ceilings,
  not head starts. So what this repo has to offer with confidence is the
  **geometry-aware message passing** — RBF distance, angular harmonics, learned
  gate — and not the drawings' lattices.
* The *specific* lattice does not earn its keep: random edges on the same 203
  positions land within 2 points of the honeycomb.
* **At four times the budget that becomes exact.** Same drawing, 1600 steps
  (`runs/long-mesh`, two seeds): honeycomb 0.985 ± 0.001, random edges on the same
  positions 0.985 ± 0.002, **no edges 0.823 ± 0.003** with validation MSE 18×
  worse. So the graph's existence is worth 0.16 r and its shape is worth nothing;
  the 400-step 2-point edge over random wiring was convergence speed. (That no-edges arm
  used `--mesh none`, a grid with its edges removed — a *different* node set. The matched
  control, `--drop-edges`, is harsher: 0.538 against 0.987 on the held-out sector. See below.)

* **The graph is what carries the drawing across a hole, and the effect scales with the
  hole.** Held-out sector at 1600 steps (`--n-sectors`), full model against the *same
  nodes with no edges* (`--drop-edges`): **1/8 → 0.987 ± 0.001 vs 0.538 ± 0.001**,
  **1/4 → 0.974**, **1/2 → 0.944 vs 0.114** (`runs/sector*`, `runs/matched-*`). Removing
  half the drawing costs the full model 0.043 and the graph-less one 0.424. The star
  mandala replicates on its own 61-node lattice (0.999 vs 0.683), and random rewiring
  still ties the honeycomb (0.981): it is the graph's *existence*, not its shape. Dropping
  locality entirely (`--global-edges`, 41,209 edges) ties at 400 steps (0.910 vs 0.919)
  and falls behind at 650 (0.938 vs 0.966), at 6.5× the cost per step — a graph with no
  locality is not free, it is just a slower way to learn the same thing.
* **The mechanism transfers to unseen drawings; the model does not yet.** On 18 held-out
  procedurally drawn mandalas (a fresh hand every time: jitter, rotation, stroke, ink), the
  graph reaches **sector r 0.571 ± 0.004** against **0.426 ± 0.005** for the same nodes
  without edges — and the edge-less model is *worse than predicting the mean*
  (`runs/synth-transfer-*`). But 0.571 against 0.987 in-distribution says the architecture's
  advantage is robust while its competence is narrow, and it is **not a budget problem**:
  the sector score goes 0.567 → 0.615 → 0.655 at 1500 / 3000 / 9000 steps, so the gain per
  1500 steps falls from 0.048 to 0.010. Reaching 0.9 at that rate is a 10⁵-step run.
  Nor is it data breadth per update (three layouts per step: 0.616 at 3× the compute, where
  serial training buys the same for 2×) or capacity (1.56M parameters: 0.550 at equal steps,
  4× worse at equal compute). Closing the gap needs pretraining and scale — a different
  project.
* The grid's 6-point win disappears with disc patches (0.989 hex, 0.990 grid,
  `runs/abl-round`), so that was patch tiling, not topology.

Full tables, both patch shapes, every seed: [docs/results.md](docs/results.md).

### Three more drawings

Same protocol on drawings the model was never tuned for. `floor` is the
do-nothing predictor's error on that drawing.

| drawing | mesh | nodes | wedge r | wedge MSE | floor |
|---|---|---|---|---|---|
| `hex-lattice` (dense ink) | honeycomb | 203 | 0.538 ± 0.064 | 0.0267 | 0.0370 |
| `hex-lattice`, random edges | rewired | 203 | **0.603 ± 0.070** | **0.0240** | 0.0370 |
| `hex-lattice`, no edges | — | 196 | 0.178 ± 0.053 | 0.0347 | 0.0370 |
| `star-8-mandala` | 8 spokes × 5 rings | 41 | **0.964 ± 0.032** | **0.0016** | 0.0325 |
| `star-8-mandala`, no edges | — | 196 | 0.516 ± 0.019 | 0.0291 | 0.0325 |
| `diamond-mandala` | hub, 4 arms, lens ribs | 25 | **0.993 ± 0.002** | **0.0003** | 0.0478 |
| `diamond-mandala`, no edges | — | 196 | 0.656 ± 0.004 | 0.0279 | 0.0478 |

The two clean radial drawings land near the ceiling, 20× and 150× below the
mean-patch floor, so the symmetry path reproduces on drawings it never saw. The
dense ink lattice is the hard one (0.54): edges still carry it (0.18 without),
and the honeycomb again ties its rewired control. Reconstructions:
`runs/art-hex-main/recon.png`, `runs/art-star8-main/`, `runs/art-diamond-main/`.

### Depth without weights: `--loop N`

The same pyramid weights run N times, fed their own finest node states. Parameter
count never moves: 405,342 at every depth.

| loop | wedge r | wedge MSE | val MSE |
|---|---|---|---|
| 1 | 0.896 ± 0.010 | 0.00281 | 0.00184 |
| 2 | **0.936 ± 0.016** | **0.00182** | 0.00255 |
| 3 | 0.931 ± 0.004 | 0.00184 | 0.00216 |

Two passes buy +0.040 r; a third sits inside the seed spread and costs
in-distribution accuracy. (These are the `--threads 1` numbers; a different
thread count shifts absolutes by ~0.02, so compare within one harness.) On the 25-cell diamond, already at 0.993, looping wins
nothing. Inside one `loop=3` checkpoint the refinement is monotone (pass 1/2/3 =
0.701 / 0.885 / 0.930), because that head was trained with three passes.

Three probes in one harness (`runs/loop-probe`) say where the gain comes from:
deep supervision keeps it and removes the cost (**loop 2 + supervision: 0.936
wedge r with `val_mse` 0.00177**, against 0.921 / 0.00187 for one pass), a
stop-gradient drops it to 0.909, looping a depth-1 stack gives 0.901, and
supervision *with* the path cut gives 0.906 -- so supervision does not rescue the
gain, making the loop depth rather than a sequence of answers. But it is *cheap*
depth: at roughly equal compute it beats an unshared stack with 53 % more
parameters (0.914 for double blocks, 0.924 for a wider single pass, against
0.947 shared at 405k). `--loop 2 --loop-supervise` is the variant to use -- it
beats one pass on both axes and carries 35 % fewer parameters than a wider
single pass with better `val_mse`. On the second drawing it does not hold up:
loop 2 loses 0.012 on the star-8 mandala (inside the spread) and only
supervision-on-loop stays ahead. At four times the budget all three converge to the same place (0.985 +- 0.001,
0.986 +- 0.001, 0.987 +- 0.000 at 1600 steps), so the loop buys convergence speed,
not accuracy. Defaults stay at `loop=1`, and the honeycomb table is a statement
about the 400-step demo budget rather than a general claim -- worth saying because
none of the other tables in this repo have a long-budget point either.

### A mesh surrogate (real surfaces, not pictures)

The split above — lattice no, edge geometry yes — is only interesting if it reaches a
real mesh. `tools/mesh_field.py` tests that: kNN graph on a surface, a **step
direction** as the target (the per-vertex gradient of a diffusion field, which rotates
with the mesh), coordinate edge features and the learned gate, trained with random
rigid rotations. It reaches 0.85–0.95 cosine on a torus, a perturbed sheet and a folded
sheet, and keeps that score at a pose it never saw (0.948 vs 0.952 on the torus).

The trade-off it measures: **invariants buy pose robustness, coordinates buy position.**
Invariant features hold 0.988 under rotation but cannot fill a position-dependent hole
(0.310 against 1.000); the coordinate arm does the reverse.

One seed, a synthetic target, no solver baseline, ±0.06 run-to-run — a recipe to test,
not a result to quote: [docs/mesh-surrogate.md](docs/mesh-surrogate.md).

### 3D lattices: tried, not adopted

`pos` may be 3D while `pos_px` stays the 2D sampling point, and `pool_graph`
works in any dimension, so the SecMesh-style concentric shells could be built and
measured. They lost.

| mesh | drawing | wedge r |
|---|---|---|
| `hex3d` (hex points + depth) | hex-tessellation | 0.879 ± 0.037 vs hex 0.921 ± 0.007 |
| `shells` (phyllotaxis, 3 heights) | hex-tessellation | 0.442 ± 0.036 |
| `shells_rewired` | hex-tessellation | 0.347 ± 0.011 |
| `shells_sym` (8-fold, 3 heights) | hex-tessellation | 0.125 ± 0.017 |
| `rings3d` (spoke points + depth) | star-mandala | 0.815 ± 0.010 vs rings 0.805 ± 0.035 |
| `shells12` (one shell per level) | star-mandala | 0.514 ± 0.011 |

Depth alone is worth nothing (hex3d), and the shell lattices lose because their
sampling grid stops landing on the drawing's cell centres and they give up the
n-fold symmetry the wedge is inferred from. The one non-negative reading is
`rings3d` on the radial drawing, +0.010 with a third of the spread: inside noise,
not a result. No film was made for any of this. Details and the next experiment:
[docs/results.md](docs/results.md), [ROADMAP.md](ROADMAP.md).

## Films

[15 s promo](docs/img/mandala-gnn-promo.mp4) (1080p60, 21.8 MB) and
[24 s exploded explainer](docs/img/circuit-explode.mp4) (1080p60, 7 MB, the
promo's bed slowed to fit). Both are streamed by the project page and rendered
from real forward passes: every edge and number on screen comes out of the pass
and the run's `metrics.json`. The explainer keeps all three pyramid levels on
screen at once, then closes on the loop with the wedge error falling pass by
pass. Palette, beat sheet, data contract, flags:
[docs/promo-style.md](docs/promo-style.md), [docs/circuit-video.md](docs/circuit-video.md).

## Beyond reconstruction

Three transfer tests, all negative, all kept: the drawing is not a positional
prior for a language model (R0, 4.661 bits/code against 4.534 for plain order),
the pair-bias mechanism is 3 % behind RoPE on byte-level code (R1), and the
drawing is not a better computation graph than a random one with the same nodes
and edges (R2). A learned energy head was implemented and closed: the energy is
flat along the quality axis and descending it never improves the redraw, and as a
reranker it sits at chance (0.504 ± 0.014) on the regime a search loop would
actually face. Designs and kill criteria: [ROADMAP.md](ROADMAP.md); numbers:
[docs/results.md](docs/results.md).

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # CPU wheels are enough
python tests/smoke.py
python example.py                        # one drawing, numbers out
bash scripts/reproduce.sh                # every table here, ~25 min on 2 cores
bash run.sh                              # the cockpit on :8000
```

`runs/<name>/recon.png` is `drawing | what the model sees | prediction |
composite`. The cockpit is one no-scroll landscape panel that runs a real forward
pass from a chat line or a tap on the drawing; how it is wired, and why the page
comes up before torch loads, is in [docs/cockpit.md](docs/cockpit.md).

## Publishing to Hugging Face

```bash
hf auth login && ./tools/push_hf.sh        # model + dataset (+ Space, if allowed)
./tools/push_hf.sh --stage                 # assemble the folders, upload nothing
```

The Space is staged but unpublished: Hugging Face now requires PRO for Docker
Spaces.

## Citation

```bibtex
@misc{mandala-gnn,
  title  = {Mandala-GNN: masked-patch reconstruction on hand-drawn lattices},
  author = {BoogerCheeseOnRye},
  year   = {2026},
  url    = {https://github.com/BoogerCheeseOnRye/mandala-gnn},
  note   = {405k-parameter geometric GNN; ablations, controls and negative
            results are part of the artefact}
}
```

## License

MIT, see [LICENSE](LICENSE). The drawings are mine.

## What this is not

Not a new architecture. Message passing, RBF edge features, angular harmonics and
U-Net-style pooling are standard; the claim is that they were chosen from the
drawings, and the sweep then asks whether the sketch topology earns its keep.
Half of it does: symmetry-aware attention and the pyramid clearly pay. The
hand-drawn *lattice* does not, at this scale, which is the more useful thing to
know than another demo of the good run.
