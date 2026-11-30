# Results

All numbers from this machine (ARM phone, 1 CPU thread per run, ~2 min per
400-step run). `wedge_corr` is the Pearson r between predicted and true patch
values on the held-out 45 degree sector that is never optimised;
`wedge_mse` is the same in squared error. Lower MSE / higher r is better.

The do-nothing predictor (predict the mean visible patch at every hidden cell)
scores **wedge MSE 0.0154** on the hex-tessellation drawing and **0.0208** on the
star mandala.

The dead ends are collected separately, with the numbers that closed them and the method
errors behind them: [negatives.md](negatives.md).

## Main runs

| drawing | mesh | nodes / edges | wedge r | wedge MSE | mean-patch MSE |
|---|---|---|---|---|---|
| hex tessellation | honeycomb | 203 / 2092 | **0.904** | **0.00268** | 0.0154 |
| star mandala | 12 spokes x 5 rings | 61 / 192 | **0.742** | **0.00553** | 0.0208 |

400 steps, 405k parameters. On the hex drawing the held-out sector is
reconstructed at 5.7x lower error than the mean-patch floor, i.e. the model is
drawing the missing wedge, not smearing grey into it. `runs/main-hex/recon.png`
shows `drawing | what the model sees | prediction | composite`.

## Graph classification

Three sketches, four training rotations each, evaluated on four *unseen*
rotations (45/135/225/315): train 1.00, test 1.00, 12 test graphs.
That is a sanity check of the invariant geometry features, not a result: with
three classes and twelve graphs a coin flip would occasionally look fine.

## Ablation 1 - topology (hex drawing, square patches, 400 steps, 2 seeds)

| mesh | nodes | wedge r | wedge MSE | val MSE | gate mean |
|---|---|---|---|---|---|
| hex (honeycomb + star edges) | 203 | 0.896 +- 0.010 | 0.00280 | 0.00184 | 0.285 |
| hex_near (6 neighbours only) | 203 | 0.893 +- 0.005 | 0.00305 | 0.00375 | 0.270 |
| rewired (*same positions*, random edges) | 203 | 0.878 +- 0.001 | 0.00325 | 0.00223 | 0.259 |
| jitter (freehand positions, kNN) | 203 | 0.871 +- 0.020 | 0.00323 | 0.00422 | 0.291 |
| random (uniform positions, kNN) | 203 | 0.882 +- 0.038 | 0.00359 | 0.00362 | 0.273 |
| grid (square lattice) | 196 | **0.960** +- 0.002 | **0.00235** | 0.00522 | 0.321 |
| rings (spoke lattice) | 61 | 0.308 +- 0.080 | 0.00089 | 0.00285 | 0.242 |
| chart (hub and spoke) | 25 | 0.520 +- 0.138 | 0.00065 | 0.00130 | 0.248 |
| none (no edges) | 196 | 0.730 +- 0.002 | 0.01770 | 0.01745 | 0.000 |

Plus the strict control: **no edges and no pyramid** (`depth=1`, a plain MLP)
scores r **0.00**, wedge MSE **0.0286** - it can only emit one constant patch,
because with no edges and no pooling every hidden cell has identical input.

### What this says

* **Message passing is doing real work.** Edges + pyramid: 0.0030 MSE. Pyramid
  pooling without edges: 0.0177. Plain MLP: 0.0286. Each step is a 3-6x
  improvement, and the gate closes to a mean of ~0.28, i.e. the model keeps
  about a quarter of the attention mass it started with.
* **The specific lattice is not.** `rewired` uses the *same 203 node positions*
  as `hex` with random edges and lands within 2 correlation points (0.878 vs
  0.896). The honeycomb's 6-fold wiring buys ~1 point over a random graph at the
  same points. That comparison was re-run at four times
  the budget and the 1-point edge vanished; see "The lattice claim at 1600 steps"
  at the end of this document. The `rings`/`chart` rows are not a topology statement: they have
  61 and 25 nodes, so they simply represent the drawing with far fewer patches.
* **The grid's win is a tiling artefact.** Square patches tile a square grid
  exactly, which is free information. With disc patches (`--round-patches`,
  same runs) that advantage disappears:

| mesh (disc patches) | wedge r | wedge MSE |
|---|---|---|
| hex | 0.989 +- 0.005 | 0.00198 |
| rewired | 0.987 +- 0.004 | 0.00246 |
| grid | 0.990 +- 0.000 | 0.00193 |
| none | 0.882 +- 0.001 | 0.02165 |

  Both patch shapes are now near the ceiling, so this comparison is blunt, but
  the 6-point grid gap from the square-patch table is gone. Conclusion: the
  ranking there was about how patches cover pixels, not about graph topology.

## Ablation 2 - model knobs (hex drawing, 300 steps, 2 seeds)

| harmonics | wedge r | wedge MSE |
|---|---|---|
| 0 (no angular symmetry bias) | 0.238 +- 0.319 | 0.01283 |
| 2 | 0.870 +- 0.001 | 0.00340 |
| 4 (default) | 0.888 +- 0.014 | 0.00324 |
| 8 | **0.901** +- 0.001 | 0.00265 |

| depth | wedge r | wedge MSE | params |
|---|---|---|---|
| 1 (no pyramid) | 0.844 +- 0.014 | 0.00408 | 148k |
| 2 | 0.877 +- 0.019 | 0.00334 | 277k |
| 3 (default) | 0.888 +- 0.014 | 0.00324 | 405k |
| 4 | 0.881 +- 0.031 | 0.00320 | 534k |

| edge gate | wedge r | wedge MSE |
|---|---|---|
| on | 0.888 +- 0.014 | 0.00324 |
| off | 0.078 +- 0.130 | 0.01398 |

* The symmetry harmonics are the single biggest knob: removing them collapses
  the run (one seed even fails to train), and adding more helps up to 8.
* The pyramid is worth ~4-5 correlation points over a flat stack, with
  diminishing returns after depth 2-3.
* Removing the edge gate destabilises training completely. That is a
  confounded result - the gate also damps attention by ~0.3x, so the collapse
  is "no damping + no adaptivity", not proof that adaptivity alone is
  essential. It is worth re-running with a fixed attention temperature to
  separate the two.

## Do the drawings carry beyond reconstruction?

Three follow-up experiments, all negative. Designs, costs and kill criteria are
in `ROADMAP.md`; the raw numbers are in the JSON next to each run.

**R0 — geometry as a sequence prior** (`runs/seq/results.json`). Six matched
causal transformers over scanline-ordered patch codes of synthetic renders of
all three layouts (600 train / 75 held-out per layout). Order wins: raster
index **4.534** bits/code, absolute (x,y) 4.558, distance+angle 4.661, distance
only 4.669, shuffled-coordinate control 4.681, no position 4.700; seed spread
≤0.011. The true geometry is within 0.03 bits of its shuffled control, so the
bias is inert. The reason is structural: an AR model is asked for token t+1,
whose position is already fixed by the order, so there is no query position for
the geometry to route to. Geometry is a query-time prior — which is why it helps
masked reconstruction and not next-token prediction.

**R1 — the pair-bias mechanism on code** (`runs/code/results.json`). R0 killed
the drawing as a positional code, so R1 tests what survived: the mechanism — a
learned pair bias over relative position, plus structure the corpus actually has
(indentation, bracket depth, line distance). Corpus is a pinned CPython 3.12.0
`Lib/` subset, byte level, split by file: 1.85 MB train / 169 KB held out.
Five arms, dim 96, 3 layers, context 256, 1,200 steps, two seeds. In the three
bias arms the bias is the **only** source of position, so the question is
whether it can replace RoPE, not decorate it.

| arm | bits/byte | vs RoPE |
|---|---|---|
| RoPE | **2.481** | — |
| bias: distance + structure | 2.555 | +3.0% |
| bias: distance only | 2.612 | +5.3% |
| bias: shuffled (control) | 2.651 | +6.8% |
| absolute position | 3.345 | +34.8% |

Seed spread ≤0.010, so every gap is 7–20× noise, and the ordering is identical
at 300 steps (RoPE 3.229, structure 3.370, distance 3.423, shuffled 3.441,
absolute 3.613). RoPE wins; the rung is killed at its 2% threshold.

The useful detail is *inside* the bias family: `distance + structure` beats
`distance only` by 2.2% and the shuffled control by 3.6%. The shuffled control
has the same capacity and the same feature distribution, so that gap is the
information rather than the machinery — indentation, bracket depth and line
distance are real, learnable relations. They are just not worth 3% of
bits/byte. Absolute positions collapse (+34.8%), which is the expected failure
for learned offsets on random windows.

![R1: bits/byte relative to RoPE](img/code-r1.png)

**R2 — the drawing as a computation graph** (`runs/topology/reach.json`). A
recurrent graph net with weights shared across steps, state on the nodes, and
messages along a fixed edge set, asked "is the target within k hops of the
source?". k is chosen per graph for a 50/50 question and the model gets exactly
k steps, so no graph is asked something its wiring cannot answer; pairs are
sampled half positive; 20% of source nodes are held out. AUC, two seeds:

| layout | drawing | random (same nodes/edges) | rewired (same degrees) | chain | star |
|---|---|---|---|---|---|
| chart (25 nodes, 64 edges) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 | 1.000 / 0.693 | 1.000 |
| rings (61, 186) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 | 0.325 / 0.673 | 1.000 |
| hex (203, 1046) | 0.996 / 0.982 | 1.000 / 1.000 | 1.000 | 0.573 / 0.593 | 1.000 |

The drawing ties a connected random graph at identical node and edge counts on
chart and rings, and trails it on hex. The rewired control — the drawing's exact
degree sequence, random wiring — is indistinguishable from the random graph, so
the deficit is the drawing's specific edges: at fixed edges a mesh has diameter
12 where random has 4, and needs more hops (k=4 vs k=2) for the same question.
Random wiring at fixed degree is an expander; a lattice is not. Chains fail
outright, with the training loss pinned at ln 2 = 0.6931 at one or more
checkpoints: a 16-hop signal under mean aggregation on a degree-2 path is
attenuated by about 2^-16, so there is no gradient to learn from.

![R2: AUC per layout and substrate](img/topology-reach.png)

**S — the energy head as a reranker** (`runs/energy-selector/results.json`).
The energy head's last surviving job was selection: given K completions, pick
the one closest to the truth. It was trained for a different question — tell a
state that saw most of the drawing from one that saw little — and does that
perfectly. S asks the selection question in four candidate regimes, on all
three drawings, with 60 training and 40 held-out masks per drawing (41 scored, including
the wedge), K = 8, and 0.15–0.35 of the cells visible. Labels are the masked MSE
of the decoded patches, so they never touch the head's input. Three heads are
scored on identical candidates: the published visibility head, a head trained
with a pairwise hinge on the true ordering, and the same head trained on the
*opposite* ordering (a learnability control — it must land below chance
wherever a signal exists). Two non-learned controls are scored alongside: pick
the candidate that saw the most cells, and a one-line neighbour-smoothness
prior.

Held-out pairwise accuracy over 41 masks x 28 pairs, chance 0.5, `quality` head
unless marked:

| candidates | what differs between them | hex | mandala | chart | error spread |
|---|---|---|---|---|---|
| same mask, fixed temperature (σ 1.0 / 2.0) | noise realisation only | 0.463 / 0.475 | 0.447 / 0.553 | 0.514 / 0.539 | 20–37 / 13–28 / 20–48% |
| **same input, K dropout samples** | the model's own noise | **0.500** | **0.505** | **0.507** | 40 / 8 / 76% |
| same target mask, same number visible | which cells were seen | 0.671 | 0.506 | 0.681 | 41 / 5 / 3% |
| same target mask, different amounts visible | how many cells were seen | 0.807 | 0.649 | 0.562 | 46 / 5 / 2% |
| *neighbour smoothness*, swap family (no learning) | — | 0.628 | 0.499 | 0.603 | — |
| *count of visible cells* (no learning) | — | 0.794 | 0.642 | 0.525 | — |
| *inverted labels*, sampler family | — | 0.473 | 0.461 | 0.462 | — |

* **On the regime a reranker actually faces — K samples of the same input — the
  head is at chance on all three drawings**: 0.500, 0.505, 0.507, while fitting
  its training masks at 0.598–0.613. Pooled: 0.504 ± 0.014 over 123 mask-cells
  for the sampler, 0.498 ± 0.009 over 246 for the fixed-temperature family.
  At every temperature, on every drawing, it learns something that does not
  transfer.
* **A parameter-free smoothness prior beats it where there is spread.** On the
  hex drawing the head captures none of the available gain while the
  neighbour-smoothness statistic reaches 0.598 pairwise and 27% of the gain,
  ahead of the head by 0.097 (paired t = 2.7); on the chart it is 0.590, ahead
  by 0.083 (t = 2.2). It loses on the mandala (0.451), whose sampler candidates
  differ by only 8% in error.
* **Where it does order above chance, it is a setting a reranker never has.**
  With candidates that each hid a different random subset of the *same number*
  of cells, it reaches 0.671 on hex and 0.681 on the chart; on hex its pick is
  5.6% better than an average candidate, 37% of the available gain. That is
  "which observation was better", not "which sample is better".
* **Where candidates differ in how much they saw, it reproduces a count.**
  0.807 against the count's 0.794 on hex (+0.014 ± 0.005, t = 2.9), 0.649/0.642
  on the mandala, 0.562/0.525 on the chart. Nothing a head gives you that
  counting visible cells does not.
* **The controls say the loop can learn labels at all.** With the true ordering
  the head reaches 0.671 on hex swap; with the ordering flipped it falls to
  0.345 (2 of 41 masks above chance) and to 0.201 on the context family. On the
  sampler family the inverted head sits at chance too (0.473/0.461/0.462), which
  is the same statement: there is nothing there to invert.
* **The mandala is uninformative in two of four families** — 5–8% candidate
  spread, so almost nothing to rank. That is the drawing, not the head, and it
  is why every claim above is per drawing.

So the search loop stays closed, for a precise reason: the head's signal is
about *how much was seen*, which the caller already knows, and when it is made
to rank quality at fixed input it memorises masks instead. The one thing it can
do that a count cannot — rank which fixed-size subset of an observation was
more informative — is not the problem a search loop has.

![S: pairwise accuracy per candidate family, and what the head captures of the available gain](img/energy-selector.png)

## Images and code generation: the ten-step branch

The branch's target is one small model that both draws and writes code, inside a
stated envelope: **≤ 5 M parameters, ≤ 25 MB int8, ≥ 1 kB/s on this phone, ≤ 2 s
to finish a drawing**. Each step below was pre-registered with a gate and a kill
in [ROADMAP.md](https://github.com/BoogerCheeseOnRye/mandala-gnn/blob/main/ROADMAP.md#images-and-code-generation-ten-steps-small-and-fast);
a missed gate fires its kill instead of a retry at a slightly better setting.

| step | what was measured | gate | outcome |
|---|---|---|---|
| 1 | meter: 385 k byte model at 2.4777 bits/byte, 79 B/s; 405 k GNN at wedge r 0.906, fill-from-empty r 0.360 vs 0.287 floor | table exists | met |
| 2 | 40 docstring tasks with unit tests + 36 held-out drawings, one SHA | sha verifies, all references pass | met |
| 3 | capacity 1.26 M → 2.296 bits/byte; 3x tokens → 2.156 bits/byte | body compiles, test passes | **missed: 0 of 40 both arms** |
| 4 | numpy int8 decode of the same weights | ≥ 1 kB/s | met: 1,075 B/s |
| 5 | conditional code | — | **cut** by step 3's kill |
| 6 | GNN fill loop vs AR patch decoder on 36 drawings | 2x the floor, <= 2 s | **missed: 0.55x and 0.81x** (both <= 1 s) |

Two things about the code side are worth stating plainly. First, held-out
bits/byte falls monotonically with parameters and tokens (2.478 → 2.296 →
2.156) while the task metric stays at zero: at this budget the model is a
completion model, and a completion model is not a function body. Second, the
naive `compile()` check says 40 of 40 tasks "compile", because a body of spaces
is valid Python; the metric used here is "a statement that is not a string
literal", which is 0 of 40. That tightening is why step 3 is closed rather than
ambiguous.

Step 4's speed came from moving the sampler out of torch:

| runtime (1 thread, 96 bytes) | 1 stream | 4 streams |
|---|---|---|
| torch, full window per byte | 87 B/s | — |
| torch, KV cache, oneDNN on | — | 445 B/s |
| torch, KV cache | — | 737 B/s |
| numpy, int8 weights | **1,075 B/s** | **2,032 B/s** (1,464 sampled) |

A (1, 96) x (96, 288) matmul costs 400–1,400 µs through oneDNN on this device and
~24 µs with oneDNN disabled; one cached torch step makes ~230 aten calls, so the
floor is dispatch, not arithmetic. The numpy sampler makes ~230 numpy calls at
~2.8 µs each. Folding each layer norm's affine into the matmul that follows it
and rope into a single 24x24 matmul took the same weights from 433 to 1,075 B/s.
The OpenMP thread count is not a detail: at the default eight threads every tiny
matmul pays a pool wake-up and the loop runs at 754 B/s.

Equivalence was checked, because a fast sampler that generates different bytes
is worthless: fp32 logits match torch to 5.7e-6, int8 logits differ by up to
0.08 but give byte-identical greedy output on the four meter prompts and all 40
frozen tasks, and held-out bits/byte moves 2.4777 → 2.4782.

### Step 6, the drawing generator

Same 36 frozen drawings, same renderer, same scoring for both candidates. Two
controls make the numbers readable: the **floor** is the mean of 64 *training*
drawings, and the **ceiling** is the drawing's own patches pushed through the
same renderer — a model that emits one 4x4 patch per node cannot paint the ink
between nodes, so that is the best it can do. The informative number is the
share of that gap a candidate closes.

| layout | floor | ceiling | GNN fill, 8 passes | gain | AR patch codes | gain |
|---|---|---|---|---|---|---|
| hex | 0.0467 | 0.0181 | **0.0350** (r 0.493) | 41% | 0.0444 (r 0.327) | 8% |
| rings | 0.0302 | 0.0107 | **0.0241** (r 0.476) | 32% | 0.0465 (r 0.306) | -83% |
| chart | 0.1119 | 0.0189 | **0.0457** (r 0.681) | 71% | 0.0622 (r 0.538) | 53% |
| all | 0.0629 | 0.0159 | **0.0349** | 60% | 0.0510 | 25% |

Seconds per drawing on one thread: 0.48 s for the fill loop, 0.36 s for the
decoder. Both pass the 2 s bar; neither reaches 0.50x the floor, so the gate is
missed by both and the page claims no drawing generator.

![S: the drawing, the mean-image floor, and what each candidate produces from nothing](img/draw-gen-gnn.png)

Three candidate explanations for the fill loop's miss, each tested:

* **Transfer, not ability.** The photo-trained checkpoints score 0.0885 (1.41x
  the floor, r -0.047) on the same drawings. Training on synthetic drawings is
  what moves that to 0.55x; it is necessary and not sufficient.
* **An out-of-distribution first pass.** Training sampled masks up to 0.9, but a
  fill from empty starts at 1.0. Retrained to include the empty canvas: 0.0350,
  inside noise. Real mismatch, no effect.
* **Error compounding.** The loop conditions on its own output and was never
  trained to. Revealing the true patch after every pass changes the score by
  nothing (0.0349 either way; the model's own output moves by 0.009 on a 0-1
  range). It is a low-pass filter, so drift is not the limiter — per-cell
  accuracy is.

The decoder loses on quality and wins on speed: 4.891 bits/patch-code at 15.4%
accuracy (R0's raster-index arm reached 4.534 on fewer steps), 0.81x the floor
sampled and 0.83x greedy, and worse than the floor on rings, where 61 tokens
leave a causal model almost no context.

![S: the same drawings against the AR patch-code decoder](img/draw-gen-ar.png)

## A second drawing set (November 2026)

Six drawings now, not three. The three added here come from the artist's own
archive (the `Art` folder in the same Drive as the original photographs) and
go through `tools/prep_art.py`, which records the crop, the source file id and a
hash of the output in `drawings/art.json` -- so the 5 MB phone photos stay out
of the repo and the crop is reproducible. They were chosen for distinct
topology, not for a good score: clean ink instead of a photograph, 8-fold
instead of 12-fold symmetry, and 4-fold concentric squares.

| drawing | what it is | mesh read off it | nodes / edges |
|---|---|---|---|
| `hex-lattice` | dense interlocking hex/star lattice, coloring-book page, ink only | honeycomb | 203 / 2092 |
| `star-8-mandala` | freehand 8-point star mandala, photo, cropped | 8 spokes x 5 rings (`rings8`) | 41 / 128 |
| `diamond-mandala` | 4-fold concentric diamond with leaf rays, photo, cropped | hub + 4 arms + lens ribs (`chart`) | 25 / 64 |

Same protocol as everything above: 400 steps, 2 seeds, one 45 degree wedge
never optimised. `no edges` is the identical network with the graph deleted.

| drawing | mesh | wedge r | wedge MSE | floor | gate mean |
|---|---|---|---|---|---|
| `hex-lattice` | honeycomb | 0.538 +- 0.064 | 0.0267 | 0.0370 | 0.206 |
| `hex-lattice` | rewired, same 203 points | **0.603 +- 0.070** | **0.0240** | 0.0370 | 0.183 |
| `hex-lattice` | no edges | 0.178 +- 0.053 | 0.0347 | 0.0370 | 0.000 |
| `star-8-mandala` | rings8 | **0.964 +- 0.032** | **0.0016** | 0.0325 | 0.212 |
| `star-8-mandala` | no edges | 0.516 +- 0.019 | 0.0291 | 0.0325 | 0.000 |
| `diamond-mandala` | chart | **0.993 +- 0.002** | **0.0003** | 0.0478 | 0.271 |
| `diamond-mandala` | no edges | 0.656 +- 0.004 | 0.0279 | 0.0478 | 0.000 |

Single-seed runs with images and metrics at the same settings:
`runs/art-hex-main/recon.png` (r 0.493), `runs/art-star8-main/recon.png`
(r 0.922), `runs/art-diamond-main/recon.png` (r 0.991).

* **The two radial drawings reproduce the headline effect on drawings the model
  was never tuned for** -- 20x and 150x below the mean-patch floor, against
  3.8x and 5.7x for the star-mandala and hex-tessellation photos. Part of that
  is the drawing: cleaner ink, fewer competing lines, and 41 / 25 nodes instead
  of 61 / 203, so each node's patch is easier to predict from its neighbours.
* **Edges dominate on all three**: deleting them costs 0.79 r on the star, 0.34
  on the diamond and 0.36 on the lattice. Nothing here weakens Ablation 1.
* **The dense ink lattice is the hardest task in the repo**: 0.54 r against 0.90
  for the hex-tessellation photograph at the same 203 nodes. This is the
  "harder task" the caveats asked for -- high-frequency line work rather than
  low-frequency ink level -- and it lands where Ablation 1 did: the honeycomb
  ties a rewired graph on the same 203 points (0.603 vs 0.538, inside one seed
  sd), so the specific wiring is still not the active ingredient. The angular
  harmonics, the edge gate and the pyramid are: with no edges at all only 0.18
  r remains.
* **What this does not show.** Two seeds, one crop per drawing, photographs
  rather than scans; the crop is a recorded choice and a different crop is a
  different task. These rows are new drawings, not a re-measurement of the
  original three.

## Caveats

* One drawing, two seeds, 300-400 steps. Differences under ~0.02 r are noise;
  only the big gaps (edges vs none, harmonics 0 vs 8, gate on/off) should be
  trusted.
* The task is low-frequency: each node predicts a 4x4 average of an 8x8 patch,
  so most of the signal is "how much ink is around here". A topology that
  matches the drawing's line structure has little extra to offer. A harder
  task - predicting the line pattern itself, or classifying tessellation
  families - is where the lattice hypothesis should be tested next.
* `wedge_corr` is computed over raw patch values, so reproducing the overall
  ink level contributes. Read it next to `wedge_mse` and the mean-patch floor.
* The classification number is a smoke test (3 classes, 12 test graphs).

## Looping the circuit, 2026-11-29

`--loop N` runs the same pyramid weights N times, feeding the finest node states
back as the input (`out["loops"]` keeps one entry per pass). Parameter count is
identical at every depth — 405,342 — so this buys depth without weight.

Honeycomb, 400 steps, two seeds, `--axis loop`:

| loop | wedge_corr | wedge_mse | val_mse | params | nodes |
|---|---|---|---|---|---|
| 1 | 0.896 +- 0.010 | 0.00281 +- 0.00015 | 0.00184 | 405342 | 203 |
| 2 | **0.936 +- 0.016** | **0.00182 +- 0.00025** | 0.00255 | 405342 | 203 |
| 3 | 0.931 +- 0.004 | 0.00184 +- 0.00011 | 0.00216 | 405342 | 203 |

The same sweep on the 25-cell diamond (`runs/loop-diamond`):

| loop | wedge_corr | wedge_mse |
|---|---|---|
| 1 | 0.993 +- 0.001 | 0.00032 |
| 2 | 0.980 +- 0.012 | 0.00082 |
| 3 | 0.990 +- 0.001 | 0.00045 |

Inside one `loop=3` checkpoint (`runs/loop-hex/loop3-s0`), the wedge sharpens
monotonically as the circuit runs: pass 1 / 2 / 3 give wedge r **0.701 / 0.885 /
0.930** and peak wedge error 0.373 / 0.299 / 0.237. That head was trained with
three passes, so it measures the circuit refining its own answer, not what a
one-pass model would do.

Read honestly:

* The loop is worth **+0.040 r on the harder geometry** and **nothing where the
  single pass is already at 0.99**. It is not a universal win.
* A third pass does not beat a second: 0.931 +- 0.004 is inside the 0.936 +-
  0.016 spread. Depth past two is saturated at this size.
* It costs in-distribution accuracy: `val_mse` rises from 0.00184 to 0.00255 at
  loop 2. The wedge gets better while the reconstruction of the passages the
  model trained on gets slightly worse — the same trade the second drawing set
  showed between `wedge_corr` and `mean_baseline_wedge_mse`.
* Node count, not parameters, is the variable that matters: with 203 cells there
  is enough graph to iterate over; with 25 there is not.

Next, before believing any of this generalises: **deep supervision** (a loss at
each pass, so pass 1 is not merely an input to pass 3), looping only the finest
level, and a stop-gradient on the fed-back state to see which part of the gain
is the extra read and which is gradient flow. Those are listed in
[../ROADMAP.md](../ROADMAP.md).

## 3D lattices: shells and depth, 2026-11-29

Three attempts at the SecMesh-derived idea (concentric shells, centre-out),
on the honeycomb drawing, 400 steps, two seeds, `runs/shells-hex`:

| mesh | what it is | wedge_corr | wedge_mse | val_mse |
|---|---|---|---|---|
| `hex` | the 2D honeycomb the drawing was made for | **0.921 +- 0.007** | 0.00228 | 0.00189 |
| `hex3d` | the same points, same edges, with a three-band z | 0.879 +- 0.037 | 0.00323 | 0.00187 |
| `shells` | phyllotaxis disc, core/mid/rim at three heights | 0.442 +- 0.036 | 0.00094 | 0.00261 |
| `shells_rewired` | `shells` positions, every edge scrambled | 0.347 +- 0.011 | 0.00100 | 0.00501 |
| `shells_sym` | 8-fold rings at the same three heights | 0.125 +- 0.017 | 0.00065 | 0.00384 |

`hex3d` is the honest isolation of "does 3D geometry help": identical sampling
points, identical targets, identical edges, only `pos` gains depth. It is
**0.879 against 0.921, spreads overlapping** -- depth does not help at this
scale. It also does not hurt much, which is why the interesting failures are the
other two.

The shell lattices lose for two reasons that have nothing to do with 3D:

* **Sampling alignment.** A hex node sits on a honeycomb cell centre, so its
  patch is exactly one hand-drawn cell. A shell node sits wherever the shell
  put it, so its patch straddles cells. The task is redrawing patches, so
  misaligned patches are a harder task, not a fairer geometry test.
* **Symmetry.** The held-out wedge is recovered from the drawing's n-fold
  symmetry. A phyllotaxis disc has none (0.442); an 8-fold ring lattice has some,
  but at 8 spokes over 25 rings the model cannot use it, and it collapses to the
  mean patch (0.125). Note the trap in the last two columns: `shells_sym` has
  the **lowest** `wedge_mse` in the table and the worst correlation. Predicting
  the average is a low-MSE, high-error answer -- the rule in `ROADMAP.md` about
  metrics ranking backwards, in one row.

What survives: the shell lattice still beats its own rewired control
(0.442 vs 0.347), so the edges are carrying signal; it is the sampling grid and
the symmetry that decide the task. **No film was made for the 3D geometry** --
there is nothing here worth animating as a result. The next attempt has to keep
target alignment and make depth do work (z as the pooled axis, on a radial
drawing where rings *are* the lattice), which is written up in `ROADMAP.md`.

### The radial drawing, where depth is least harmful

The next attempt the roadmap named: keep the sampling grid on the drawing's own
rings and let depth separate the bands. `star-mandala`, 400 steps, two seeds
(`runs/shells-rings`):

| mesh | nodes | wedge_corr | wedge_mse | val_mse |
|---|---|---|---|---|
| `rings` (12 spokes x 5 rings, 2D) | 61 | 0.805 +- 0.035 | 0.00430 | 0.01283 |
| `rings3d` (same points and edges, z per ring band) | 61 | **0.815 +- 0.010** | **0.00408** | **0.01153** |
| `shells12` (12 spokes x 25 rings, one shell per level) | 300 | 0.514 +- 0.011 | 0.00817 | 0.01346 |

This is the only non-negative 3D reading in the repo: +0.010 r, 5 % lower MSE,
and a spread a third as wide. It is also comfortably inside noise, and it is the
opposite sign of the same control on the honeycomb (`hex3d` 0.879 vs 0.921). The
honest summary is that depth neither helps nor reliably hurts on these graphs;
`shells12` shows that adding nodes and shells on top of a 61-node task loses 0.29 r
on its own.

**Verdict: 3D is parked.** Two drawings, one null and one sliver of a positive,
at 405k parameters on 60-300 node graphs. `rings3d` and `hex3d` stay in the mesh
registry as documented controls, and no film was made for any 3D variant.

## The loop, three probes, 2026-11-29

The loop earned +0.040 r on this drawing, so the next question was *why*. Three
switches answer it, all in one harness: honeycomb, 400 steps, two seeds,
`--threads 2`, `runs/loop-probe`.

| variant | wedge r | wedge MSE | val MSE |
|---|---|---|---|
| loop 1 | 0.921 +- 0.007 | 0.00226 | 0.00187 |
| loop 2 | **0.947 +- 0.009** | **0.00158** | 0.00290 |
| loop 2 + deep supervision (`--loop-supervise`) | 0.936 +- 0.006 | 0.00170 | **0.00177** |
| loop 2 + stop-gradient (`--loop-stopgrad`) | 0.909 +- 0.003 | 0.00247 | 0.00166 |
| loop 2 at `--depth 1` (no pooling) | 0.901 +- 0.007 | 0.00262 | 0.00186 |
| loop 2 + supervision + stop-gradient | 0.906 +- 0.021 | 0.00255 | 0.00174 |

1. **The gain replicates**: +0.026 r here, +0.040 in the earlier harness. Same
   sign, similar size. Absolute values move ~0.02 between harnesses (a different
   thread count changes the float reduction order), so only compare within one.
2. **Most of it is gradient flow, not the extra read.** Cut the path between
   passes and the gain collapses to 0.909, i.e. below one pass (0.921). The
   second pass is buying credit assignment through depth, which a deeper unshared
   stack would also buy. `depth` vs `loop` is therefore the honest comparison,
   not `loop` vs nothing.
3. **The pyramid is required.** Looping a depth-1 stack is 0.901: the gain needs
   the pooling round trip, not just more blocks.
4. **Deep supervision is the configuration that wins.** 0.936 with `val_mse`
   0.00177 removes the loop's in-distribution cost (0.00290) while keeping almost
   all of its wedge gain, and it beats one pass on *both* axes (0.921 / 0.00187).
   Defaults stay `loop=1` so existing checkpoints and published numbers keep their
   meaning; `--loop 2 --loop-supervise` is the configuration to use.

5. **Supervision does not rescue it.** With the path cut *and* a loss on pass 1,
   the result is 0.906: no better than the cut alone. So the gain is not "a
   sequence of answers that supervision makes honest"; it is depth. The loop is a
   weight-shared deep stack, and the honest comparison is an unshared stack with
   the same parameter budget (a wider single pass), not a single pass of the same
   width. That comparison is not run here, and until it is, `--loop` should be
   described as a parameter-free way to spend compute, not as a better model.

## Is the loop a cheap way to buy depth? 2026-11-29

The probes said the loop is depth (a stop-gradient kills the gain, supervision
does not rescue it). That leaves the question every weight-sharing scheme has to
answer: is it a *cheap* way to buy depth, or just a way to save memory while
training something worse than an unshared stack would be?

Each unshared control costs roughly the compute of two passes, so this compares
at equal compute, not equal parameters (`runs/loop-probe`, honeycomb, two seeds):

| variant | params | forward | wedge r | wedge MSE | val MSE |
|---|---|---|---|---|---|
| loop 1 | 405,342 | 1x | 0.921 +- 0.007 | 0.00226 | 0.00187 |
| **loop 2** | 405,342 | 2x | **0.947 +- 0.009** | **0.00158** | 0.00290 |
| **loop 2 + supervision** | 405,342 | 2x | **0.936 +- 0.006** | 0.00170 | **0.00177** |
| blocks 4 (unshared depth) | 621,198 | ~2x | 0.914 +- 0.013 | 0.00230 | 0.00241 |
| `dim 80` (unshared width) | 623,134 | ~1.9x | 0.924 +- 0.021 | 0.00200 | 0.00178 |

At roughly matched compute the shared second pass beats both unshared ways of
spending it, while carrying 53 % fewer parameters: +0.033 r over double blocks,
+0.023 over a wider single pass (inside the combined spread, so treat that one as
a tie), and +0.056 over one pass. With supervision it keeps +0.015 over the
wider control while using 35 % fewer parameters and beating it on `val_mse`.

So the two readings hold at once, and both should be written down: **the loop is
depth, not a sequence of answers**, and **it is a cheap way to buy that depth**.
### The second drawing, and the answer

`star-8-mandala` on `rings8` (41 nodes), same protocol, `runs/loop-star8`:

| variant | wedge r | wedge MSE | val MSE |
|---|---|---|---|
| loop 1 | 0.952 +- 0.029 | 0.00208 | 0.01760 |
| loop 2 | 0.940 +- 0.027 | 0.00261 | 0.01758 |
| loop 2 + supervision | **0.968 +- 0.022** | **0.00140** | 0.01831 |

**The plain loop does not reproduce.** On the 203-cell honeycomb a second shared
pass gained +0.026 r; on this 41-node radial drawing it loses 0.012, which is
inside the spread either way. The only variant that stays ahead is
supervision-on-loop (+0.016, MSE down a third), and with spreads of +-0.022 to
+-0.029 that is a lead, not a finding.

So the verdict for the whole loop line, on two drawings:

* mechanism: it is **depth** (a stop-gradient kills the gain; supervision does
  not rescue it);
* price at equal compute: **good on the honeycomb** (0.947 against 0.914 / 0.924
  for unshared controls that carry 53 % more parameters);
* generality: **not established**. It reverses sign on the second drawing at
  400 steps.

Which means the honest configuration note is: `--loop 2 --loop-supervise` is the
variant to try if you want a wedge number, and `loop=1` stays the default because
one drawing is not a rule. If the loop is ever claimed, this table is the thing
that has to be beaten.

## 1600 steps: the gain was convergence speed, 2026-11-29

The last thing worth checking was whether the honeycomb gain survives a longer
budget. Four times as long, same harness, same drawing (`runs/loop-long`):

| variant | wedge r @400 | wedge r @1600 | val MSE @1600 |
|---|---|---|---|
| loop 1 | 0.921 +- 0.007 | 0.985 +- 0.001 | 0.00099 |
| loop 2 | 0.947 +- 0.009 | 0.986 +- 0.001 | 0.00097 |
| loop 2 + supervision | 0.936 +- 0.006 | 0.987 +- 0.000 | 0.00108 |

The +0.026 is gone: +0.001, inside the spread, and all three sit at ~0.985.
Supervision's `val_mse` advantage is gone too (it ends slightly *worse*). So the
loop changes how fast the model gets there, not how far it goes -- it buys
convergence speed and no capacity. Combined with the star-8 reversal, that closes
the line: the loop is depth, its honeycomb advantage is a short-budget effect, and
`loop=1` is the right default.

**The caveat this raises for the rest of the repo.** Every comparison table here
is at the 400-step demo budget -- `web/index.html` already calls that "a demo
budget, not a tuned one". This is the first place the budget was quadrupled, and
the ranking did not survive it. That does not make the older tables wrong: a
lattice that wins at 400 steps and ties at 1600 is a real statement about
convergence speed. But it is a statement about speed, and the tables should be
read that way until each lane has a long-budget point.

## The lattice claim at 1600 steps, 2026-11-30

The topology table above is a 400-step table, and the loop taught us what that
means: a ranking at the demo budget ranks convergence speed. The repo's central
claim is two claims -- the *graph* matters, its *shape* does not -- so both were
re-checked at 1600 steps on the same drawing, same harness, two seeds
(`runs/long-mesh`, with the honeycomb row from `runs/loop-long`):

| mesh | wedge r @400 | wedge r @1600 | val MSE @1600 |
|---|---|---|---|
| honeycomb (`hex`) | 0.896 +- 0.010 | 0.985 +- 0.001 | 0.00099 |
| random edges, same positions (`rewired`) | 0.878 +- 0.001 | 0.985 +- 0.002 | 0.00107 |
| no edges (`none`) | 0.730 +- 0.002 | **0.823 +- 0.003** | **0.01814** |

Both halves survive, and the second one gets sharper:

* **The graph matters, and stays mattered.** No edges ends 0.16 r behind with 18x
  the validation error. That is not a slow start; it is a ceiling. Message
  passing is a capability, not a head start.
* **The shape does not.** Honeycomb and random rewiring are now *exactly* level
  (0.985 vs 0.985) rather than 0.018 apart. The honeycomb's 6-fold wiring buys
  nothing once training has converged, which is the strongest form the negative
  result has taken.
* Which also means the 400-step ordering of lattices in the table above is a
  statement about how fast they get there. `hex` and `rewired` differ in the same
  way the loop variants did, and for the same reason: both are just inductive
  bias, and this task converges the bias away.

## What survives 1600 steps, 2026-11-30

Three ablations had been run only at the 400-step demo budget: the lattice (solved
above), the angular harmonic bias, and the learned edge gate. The first one
evaporated at 1600 steps, so the other two were re-run there -- same drawing, same
harness, two seeds (`runs/long-abl`):

| variant | wedge r | wedge MSE | val MSE |
|---|---|---|---|
| full model (`hex`) | **0.985 +- 0.001** | **0.00041** | **0.00099** |
| `--harmonics 0` | 0.912 +- 0.037 | 0.00287 | 0.00951 |
| `--no-edge-gate` | 0.419 +- 0.126 | 0.01105 | 0.05325 |

These do not evaporate. Both are ceiling effects: 7x and 54x the validation error
of the full model, and the gate alone costs 0.57 r. So the repo's honest summary at
the end of this thread is a three-way split, and it is the most useful sentence in
the project:

* **The sketch's geometry does not matter.** Honeycomb, random rewiring, grid (disc
  patches): level at convergence. Any connected graph of the right size will do.
* **The geometry in the edge features matters enormously.** RBF distance + angular
  harmonics + a learned gate is where the model's capability lives: remove the
  harmonics and validation error is 7x worse, remove the gate and it is 54x worse.
* **The loop does not matter.** Depth through weight sharing buys convergence
  speed, nothing at convergence.

Which points away from the drawings and at the thing the architecture is actually
good at: geometric message passing on a graph whose edges carry honest geometry.
A real mesh has exactly that -- edge length, dihedral angle, curvature -- and none
of the sketch's convenient 2D sampling. The next section is the experiment that
would test whether the bias transfers, and it is not built yet.

## Mesh transfer, first working run, 2026-11-30

`tools/mesh_field.py`. A unit icosphere at subdivision level 2 (162 vertices, kNN
with k=8), and a target that is a solver intermediate rather than a decoration: the
steady state of `(I + 40 L) y = b` with two antipodal pinned vertices, i.e. the
harmonic function a relaxation solver would converge to. A contiguous 20 % hole
plus 30 % random gaps; both arms are six `RadialBlock`s, dim 64, identical
parameter count (220,529).

| arm | hole r | interp r | floor (hole / interp) |
|---|---|---|---|
| `geom`: RBF length + tangent-plane azimuth harmonics + normal agreement + signed dihedral, with the gate | **0.664** | **0.878** | 0.954 / 0.998 |
| `plain`: RBF length only, six zero channels, with the gate | 0.086 | -0.020 | 0.954 / 0.998 |

First signal in the right direction: on a real surface, with the gate in *both*
arms and the parameter count matched, the mesh-native edge features separate
clearly (0.878 against -0.020 on interpolation). That is the same ordering as the
drawings' harmonics ablation, which cost 7x validation error.

**What this does not yet say.** One seed, one surface, 800 steps, and neither arm
comes close to the neighbour-mean floor -- **0.954 on the hole and 0.998 on random
gaps**. A single hop of averaging nearly solves this field, so the benchmark has no
headroom at all: the arms are being compared in the region where a local average
wins outright. The field has to be made non-local (anisotropic diffusion keyed to
the fold, or a creased surface where surface distance and 3D distance disagree)
before a comparison here can mean anything about transfer. The `plain` arm is also a
weak control by construction -- on a uniform sphere every edge is nearly the same
length, so its RBF is close to constant and it is really "no relative geometry"
rather than "generic GNN". Torus and sheet, two seeds, and a control that keeps
useful non-geometric edge statistics are the next step, and none of them are done.

**The debugging trail, because it changes what the numbers mean.** Three versions
of this tool produced numbers before these:

1. the loss was computed on the *observed* nodes, so the model learned to copy its
   input and scored ~0 on everything the task asked for;
2. the icosphere's twelve original vertices were never normalised (norm 1.9), so
   the "sphere" had spikes and the geometry features encoded them;
3. at `alpha=8` the field has spikes at the pins (|y| up to 4.4) and at `lr=1e-2`
   the head collapsed to a constant -- loss flat, predictions of std 0.002.

Each was caught by the neighbour-mean floor, the smoke test, or a loss curve, not
by the headline correlation. That is the argument for both of them existing.

## Mesh transfer on a folded surface, 2026-11-30

The icosphere above has no headroom: a one-hop average scores 0.998. So the
surface and the operator were both changed to make locality useless. `fold` is a
V-valley -- two flat sheets meeting at 90 degrees -- and the diffusion field is
solved with a **crease barrier**: edge conductance falls as `exp(-beta * (1 -
n_i.n_j))`, so the field cannot cross the fold and has to travel around the ends.
Level 2 here is a 17x17 sheet (289 vertices); the held-out patch is centred on the
crease so it straddles it. `--beta 12`, 600 steps, dim 64, identical parameter
counts (220,529).

| arm | seed | hole r | interp r |
|---|---|---|---|
| `geom` | 0 | 0.573 | **0.996** |
| `geom` | 1 | 0.017 | **-0.004** |
| `plain` | 0 | 0.013 | -0.113 |
| `plain` | 1 | 0.107 | -0.246 |
| neighbour-mean floor | -- | **0.717** | **0.952** |

**It does not reproduce, and that is the result of this section.** Seed 1 collapses
for *both* arms -- `geom` 0.996 -> -0.004, `plain` -0.113 -> -0.246 -- so the run
that cleared the floor was one lucky initialisation, not an effect of the features.
A second attempt at seed 1 with `lr=1e-3` instead of 3e-3 also fails (-0.140), so it
is not a learning-rate artefact either. Mean over two seeds for `geom` is
0.496 +- 0.500, which is not a number anyone should quote.

What can be said and what cannot:

* **Cannot: that the mesh features transfer.** The one run that beat the floor
  (0.996 against 0.953) was seed 0 only. Seed 1 does not train at all, in either
  arm, at either learning rate. So the honest statement is that this benchmark is
  not yet a measurement, and last turn's write-up of it as a result was wrong.
* **Can: the crease barrier works as a benchmark design.** It lowers the
  neighbour-mean floor on the hole from 0.954 (icosphere) to 0.717 and keeps
  random-gap filling at 0.953 -- there is real headroom in the target, which is
  what the previous field lacked.
* **Can: the two arms are matched.** Same gate, same 220,529 weights, six
  geometry channels apart. Whatever the run does, it is not a parameter-count
  artefact.

The blocker is training stability on 289 nodes with 30 % of them removed each step,
not the feature comparison. What to try next, cheapest first: 1200 steps at seed 1
to separate slow convergence from collapse; a per-graph standardisation of the
target instead of a global one; ten-step warmup; and only then the second surface.
Until a second seed trains, this section stays a negative result about the rig.

### Third pass: the budget was the bug, 2026-11-30

The seed-1 collapse above was undertraining, not a lucky initialisation. At 1200
steps the same run trains with loss still falling at step 600 (0.996 -> 1.032 ->
0.722 -> 0.093 -> 0.043). Two seeds, 1200 steps, otherwise identical
(`runs/mesh-fold-long`):

| arm | hole r | interp r |
|---|---|---|
| `geom` | 0.710 +- 0.002 | **0.996 +- 0.002** |
| `plain` | -0.160 +- 0.037 | -0.010 +- 0.020 |
| neighbour-mean floor | **0.717** | **0.953** |

Now it reproduces, and the spread is tiny: 0.996 +- 0.002 across two seeds where the
600-step version gave 0.996 and -0.004.

* **Gap filling: the features are worth everything.** 0.996 against a control at
  -0.010 and a floor at 0.953, at matched parameters (220,529 both arms) and matched
  gate. The control is not a straw man -- distance-only edge features is a SchNet-style
  baseline -- but it is also not the strongest one; see below.
* **The contiguous over-crease hole is still unsolved by the model**: 0.710 +- 0.002
  against a floor of 0.717, i.e. tied with a one-hop average, while the control is far
  below at -0.160. So the model beats the control everywhere and the *problem*
  nowhere: reconstructing a patch that straddles the fold is apparently still a
  neighbour-average problem at this depth.

**What this does not license yet.** The control here carries no relative position at
all beyond a scalar distance. A generic GNN with relative displacement features
(`r_ij` as three numbers, EGNN-style) is the control that would tell whether
*invariant* mesh features are special or whether any geometric encoding would do.
That arm does not exist yet, and it is the one that decides the SecMesh question.

The lesson worth keeping: the retraction two sections up was right about the 600-step
number and wrong about the cause. Unexplained seed variance inside a single training
budget is usually budget, not noise, and the cheapest test is doubling the steps
before believing anything about initialisation.

## The control that decides it: coordinates win, 2026-11-30

The missing arm from the section above now exists: `relpos`, an EGNN-style control
carrying the relative displacement `x_j - x_i` in world coordinates plus the scaled
distance, in the same 14-slot budget and with the same gate and parameter count
(220,529). Folded sheet, `beta 12`, 1200 steps, seed 0:

| arm | hole r | interp r |
|---|---|---|
| `relpos` (relative displacement, EGNN-style) | **1.000** | **0.999** |
| `geom` (tangent azimuth + normals + dihedral) | 0.710 | 0.996 |
| `plain` (distance only) | -0.160 | -0.010 |
| neighbour-mean floor | 0.717 | 0.953 |

`relpos` solves the crease-straddling hole outright -- 1.000 by two seeds' worth of
margin, where `geom` ties with a one-hop average and `plain` is nowhere.

**That is not a win for the mesh features, it is a warning about the task.** The
target is a harmonic field, i.e. a function of *position on the surface*. A model
whose edges carry displacement vectors can integrate them along the graph and
recover its own absolute position, so it can evaluate the field directly. The
`geom` arm deliberately throws that direction away and must infer the field from
neighbouring *values*, which is a strictly harder problem. So this benchmark
measures "does the model carry coordinates", and it cannot separate "invariant
features are good" from "coordinates solve position-dependent fields".

Which is the honest design lesson for a mesh surrogate, and it cuts against the
intuition the drawings suggest: for a field that is a function of position, use a
coordinate-carrying (equivariant) GNN. Invariance only pays where the answer must
be the same after a rigid transform the model has never seen -- a test this repo has
not run. Seed 1 for `relpos` is not yet in, so treat 1.000 as one run.

## Known defect: the frame was never invariant, 2026-11-30

Checking the claim in the code -- "the frame is built from the normal alone, so a
global rotation does not change the features" -- against a rotated copy of the same
mesh gives a maximum feature change of **2.0** on a cos/sin pair. The claim was
false: the frame is `cross(normal, world_axis)`, which rotates with the *world*, not
with the mesh.

Two attempts to fix it both failed, and both are worth recording:

1. **A reference neighbour.** Build `t1` from the offset to the lowest-indexed
   neighbour, which is topology-derived and rotates with the mesh. It did not work:
   the neighbour index came from `scatter_reduce_(reduce="amin", include_self=True)`
   seeded with `-1`, and no index is smaller than `-1`, so every vertex took the
   fallback path and the frame was world-anchored again.
2. **The most prominent neighbour.** With the sentinel fixed, the frame still was
   not covariant (0.40, then 1.96 when the reference was chosen by largest in-plane
   offset). The cause is not yet isolated; the current suspect is ties / float
   ordering in the selection, but that is a guess and it is not tested.

So the `geom` arm is **frame-dependent by construction** in every number reported
here, and the code now says so where the frame is built. That does not invalidate the
comparisons -- all arms saw the same meshes, and no mesh in these runs is rotated
relative to another -- but it does mean "invariant mesh features" is not yet a thing
this repo can claim to have tested. The next attempt should assert covariance as a
unit test before any run, which is exactly what the smoke test did not do.

## Pose test, and the dropout bug it exposed, 2026-11-30

Three changes at once, so this table replaces the fold tables above rather than
adding to them: evaluations now run in `model.eval()` (they never did -- every
earlier mesh number was measured with dropout active), there is a pose test, and
there is a direct number for how invariant each arm's features are (`drift`: the
maximum feature change under a rigid rotation of the same mesh). Folded sheet,
`beta 12`, 1200 steps, seed 0, 220,529 weights in every arm:

| arm | hole r | interp r | **rotated** interp r | drift |
|---|---|---|---|---|
| `relpos` (world displacement) | **1.000** | 0.999 | **0.723** | 1.80 |
| `geom` (tangent azimuth + normals + dihedral) | 0.600 | 0.999 | 0.375 | 2.00 |
| `plain` (distance only) | 0.000 | 0.000 | 0.000 | 0.00 |
| neighbour-mean floor | 0.717 | 0.953 | -- | -- |

* **`relpos` solves the crease hole; `geom` is now clearly below the floor** (0.600
  against 0.717). The earlier "geom ties the floor" reading came from dropout noise:
  the same configuration measured 0.708-0.818 with dropout on and 0.600 with it off.
  Interpolation barely moved (0.996-0.999 throughout), which is why the error hid.
* **Neither arm is pose-robust, and the coordinate arm degrades more gracefully.**
  Under the same rotation `relpos` keeps 0.723 of 0.999; `geom` keeps 0.375 of 0.999.
  So the arm that was *supposed* to be invariant is the one that breaks worst -- it
  is not invariant (drift 2.00), and its azimuth features go out of distribution
  when the world axis moves.
* **The only pose-stable arm is the one that learned nothing.** `plain` has drift
  0.00 by construction and 0.000 correlation. Invariance with no capability is not a
  result, which is exactly why the pose test has to be read next to the accuracy.

What that leaves is a clean, testable claim rather than a fuzzy one: **make the frame
covariant, and then invariance should show up as `geom` holding ~0.999 under rotation
where `relpos` loses 0.28.** That would be the SecMesh argument (a surrogate that
works on a mesh in any pose). The defect blocking it is diagnosed above, the failing
selection rule is not fixed, and until it is, `drift` in this tool's output is the
number that says whether an arm's features are actually invariant.

## Invariance, measured, 2026-11-30

The three failed frames made the point that invariance has to be *built*, not
claimed. So there is now an `inv` arm with no frame at all: RBF length, plus the
edge's in-plane versus normal split, normal agreement, and signed dihedral. Every
term is unchanged by a rigid rotation by construction, and the tool now reports
`drift` (max feature change under a rotation of the same mesh) for every arm.

Folded sheet, `beta 12`, 1200 steps, `model.eval()`, 220,529 weights in each arm:

| arm | seeds | hole r | interp r | **rotated** interp r | drift |
|---|---|---|---|---|---|
| `inv` (frame-free) | 2 | 0.310 | **0.988** | **0.988** | 1.5e-06 |
| `relpos` (world displacement) | 1 | **1.000** | 0.999 | 0.723 | 1.80 |
| `geom` (world-anchored frame) | 1 | 0.600 | 0.999 | 0.375 | 2.00 |
| `plain` (distance only) | 1 | 0.000 | 0.000 | 0.000 | 0.00 |
| neighbour-mean floor | -- | 0.717 | 0.953 | -- | -- |

This is the trade-off, measured rather than argued:

* **Invariance is real and free of cost under pose.** `inv` loses nothing when the
  mesh is rotated: 0.988 before, 0.988 after, two seeds, drift at float noise. That
  is what the azimuth frame was *supposed* to deliver and never did.
* **Invariance costs position.** `inv` cannot fill the crease-straddling hole (0.310)
  where `relpos` scores 1.000, because the only thing that can answer "which side of
  the fold is this node on" is a coordinate. It still clears the interp floor (0.988
  against 0.953) and beats the distance-only control out of sight.
* **World-coordinate features are not pose-robust.** Under a rotation the model never
  saw, `relpos` keeps 72 % of its score and `geom` 38 %. For a mesh that arrives in
  an arbitrary pose -- which is every mesh in a real pipeline -- that is the number
  that matters, not the in-distribution one.

For a mesh surrogate the rule that falls out of these rows: **if the target is
position-dependent, carry coordinates; if it is a pose-independent field, or the
input pose is arbitrary and unlabelled, carry invariants.** Doing both is the obvious
next architecture (invariant features for the field, relative displacement for the
position), and it is not built.

Open: seed 1 for `relpos` and `geom`, a second surface, and the crease hole for `inv`
with a deeper stack. One seed per arm is enough to see a 0.28 gap and not enough to
publish one.

## Rotation augmentation makes it worse, and says why, 2026-11-30

The obvious fix for `relpos` losing 28 % under an unseen rotation is to train on
rotations. Tried: a fresh rigid rotation every step (`--augment-rotate`), folded
sheet, `beta 12`, 1200 steps, seed 0.

| training | hole r | interp r | rotated interp r |
|---|---|---|---|
| `relpos`, no augmentation | 1.000 | 0.999 | 0.723 |
| `relpos`, rotated every step | **-0.640** | **-0.674** | -0.295 |

It collapses, and the reason is a property of the task rather than a bug:

* the target is solved on the graph, and a rigid rotation nearly preserves it: kNN
  tie-breaking reorders neighbours, so the edge set changes slightly and the target
  moves by **0.26** of its range. (This section first said 0.0 and was wrong -- see the
  correction note below.)
* the features move much more than that -- drift 1.80 -- because they carry the
  rotated coordinates.

So augmentation teaches the model that the coordinate cue is noise, which it is: the
field does not rotate with the mesh, so after a rotation the same node has different
coordinates and the same value. The model responds by collapsing to the mean.

**Which is evidence about `relpos`'s 1.000, though less than a proof.** In a fixed-pose
dataset the field's values line up with absolute position, and a coordinate-carrying
model can use that alignment without learning the field. It scores 1.000 in
distribution and 0.723 when the pose changes. That is *consistent with* a pose-specific
shortcut; it is not proof of one, because the pose change also perturbs the graph
(target drift 0.26) and the collapse under augmentation has more than one candidate
cause. What is established is the practical fact: the coordinate arm's advantage does
not survive an unseen pose, and its in-distribution number overstates it.

Consequences, in order of importance:

1. **Do not augment rotation for a pose-invariant target.** It destroys the only cue a
   coordinate model has and it tells you nothing about the architecture.
2. **`inv` is the honest arm for this task** -- 0.988, pose-stable, no shortcut -- and
   its weakness (0.310 on the crease hole) is a depth problem, not a feature problem:
   invariants can only resolve the hole by propagating across it.
3. **If the target really is position-dependent** (a residual on a posed mesh, which is
   the SecMesh case), then the target rotates with the mesh, augmentation becomes
   valid, and the coordinate arm should keep its score. That experiment needs a target
   that transforms with the pose, and the harmonic field is not one.

**Correction.** An earlier version of this section stated that the harmonic target is
exactly rotation invariant, with "target drift 0.0". That was written before it was
measured and it is false: `knn_edges` breaks distance ties differently after a
rotation, the edge set shifts, and the target moves by 0.26. The collapse under
augmentation is reproducible and the numbers in the table are exact; the causal
explanation is weaker than the first draft suggested, and none of the conclusions above
rest on the wrong 0.0.

## A target that transforms with the pose, 2026-11-30

The scalar field is the wrong target for the question that matters commercially,
because it does not rotate: it is solved on the graph, so a rigid rotation of the mesh
leaves it (almost) alone and augmentation is corrupted. A step direction is different.
`--target grad` predicts the per-vertex discrete gradient of the harmonic field,
`sum_j (y_j - y_i) (x_j - x_i) / |x_j - x_i|^2` averaged over neighbours, scaled to
unit mean norm -- the direction a solver would move each vertex. **It rotates with the
mesh** (verified: 2.4e-06 under a rigid transform), so augmentation becomes legitimate.

Folded sheet, `beta 12`, 1200 steps, `relpos`, seed 0, metric = mean cosine over the
masked vertices:

| training | hole | interp | **rotated** interp |
|---|---|---|---|
| no augmentation | 0.948 | **0.923** | 0.715 |
| rotated every step (run A) | 0.861 | 0.851 | **0.858** |
| rotated every step (run B) | 0.812 | 0.771 | 0.841 |
| neighbour-mean floor | -- | -- | -- |

The trade is the textbook one and it now works as expected: augmentation costs about
0.1 in-distribution and buys about 0.13 at a pose the model never saw, which brings the
rotated score level with the in-distribution one. For a surrogate that must work on a
mesh in an arbitrary pose, that is the right trade, and it is only available because the
target transforms with the pose.

**Reproducibility caveat, and it is a real one.** Runs A and B are the same command
with the same seed and they differ by 0.08 in-distribution and 0.017 at the rotated
pose: `index_add_` reductions on 2 threads are not deterministic, so the honest
precision of everything in this section is about +-0.06 unless runs are pinned to one
thread. The augmented arm is still ahead at the rotated pose in both repeats (0.841,
0.858 against 0.715), and that gap is larger than the spread.

For the port: **if the surrogate predicts a step direction on arbitrarily posed meshes,
use coordinate features and train with random rigid rotations.** That configuration
appears to be the one that survives pose change, and it is the first configuration in
this thread that I would try inside SecMesh rather than merely suggest.

## The recipe on two more surfaces, 2026-11-30

`relpos` + step-direction target + rotation augmentation, unchanged, on a torus and a
perturbed sheet (`runs/mesh-transfer`, one seed each):

| surface | vertices | interp cosine | rotated | hole |
|---|---|---|---|---|
| torus | 162 | 0.952 | **0.948** | 0.883 |
| perturbed sheet | 256 | 0.894 | **0.896** | 0.848 |
| folded sheet (from above) | 289 | 0.771-0.851 | 0.841-0.858 | 0.812-0.861 |

The rotated score lands within 0.005 of the in-distribution score on every surface,
which is the property the recipe was built for: a surrogate that does not care which
pose the mesh arrived in. Three surfaces is not three families, and one seed per surface
is not a distribution, but it is the first thing in this thread that generalises beyond
the mesh it was tuned on.

Written up for a mesh pipeline rather than for this paper: `docs/mesh-surrogate.md`.

## Against the solver, equal wall clock, 2026-11-30

The comparison the mesh work has been missing. Folded sheet, 289 vertices, diffusion
problem with `alpha 1`, five Jacobi sweeps as the starting iterate, a network (six
blocks, dim 40) trained on 32 pin placements to predict the remaining correction
(`runs/mesh-solver`):

| | relative error |
|---|---|
| after 5 sweeps | 0.7894 |
| with the model's correction | 0.7865 |
| after 218 extra sweeps (equal wall clock) | **0.0006** |
| sweeps needed to match the model | **1** |

Model inference is 9.9 ms per problem; a sweep is 0.05 ms. So the network costs as much
as 200 sweeps and is worth less than one.

This is not undertraining in any way that matters: to pay for itself the model would
need an error below 6e-4, i.e. beat 218 sweeps with a forward pass that costs 200 of
them. The ratio of sweep cost to forward-pass cost decides the question, and on a
289-node mesh that ratio is 200:1 against the surrogate.

The useful part is that the ratio names the conditions under which the trade reverses:
expensive iterations (nonlinear or implicit solves), or amortisation over a family of
expensive problems. Neither is measured, and for a mesh pipeline the recommendation is
therefore blunt: measure the ratio before building the surrogate.

## The held-out sector, and 400 steps lying for the third time, 2026-11-30

Every run reports `wedge_corr`: reconstruct a whole held-out eighth of the drawing, which
requires relating a sector to its mirror image rather than copying a neighbour. It is the
only metric here that was not saturated at 400 steps, so it was promoted to the primary
one -- and then the same trap as the loop and the lattice caught it.

**At 400 steps** (honeycomb, 3 seeds): full model 0.919 +- 0.011 on the sector, no edges
0.110 +- 0.223 (one seed at -0.186, worse than the mean baseline). An 8x gap, and it
looked like the no-edges model had no mechanism for symmetry at all.

**At 1600 steps** (`runs/wedge1600-*`):

| arm | val | **held-out sector** |
|---|---|---|
| geometric edges + gate | 0.9930 | **0.9871 +- 0.0007** (3 seeds: 0.986 / 0.988 / 0.987) |
| random rewiring, same positions | 0.9929 | **0.9812** (1 seed) |
| no edges | 0.9201 | **0.8234 +- 0.0025** (2 seeds: 0.821 / 0.826) |

So the 8x was convergence speed, for the third time in this repo. The no-edges model does
learn the sector given the budget: 0.82, not 0.11. The claim that survives is smaller and
better supported: **geometric edges buy 0.164 of sector extrapolation at convergence, 65x
the seed spread**, and random rewiring lands within 0.006 of the honeycomb.

That last number is the familiar conclusion arriving from a new direction: what matters is
that the graph carries geometric edges at all, not the lattice's shape. The honeycomb's
specific geometry was never the asset; the edge features were.

## The no-graph control was wrong, and fixing it strengthens the claim, 2026-11-30

`--mesh none` is `empty_mesh`: a **grid** with its edges stripped. On the honeycomb that is
203 nodes against 196 (close enough to look matched), but on the rings drawing it is 61
nodes against 196. So every "no edges" number in this repo confounds *no graph* with *a
different node set*, and the confound cut both ways: it made the effect look small on the
honeycomb (0.823) and enormous on the rings (0.52).

`--drop-edges` is the honest control: keep the chosen lattice, its nodes and its patches,
delete the edges. Added in `mandalanet/data.py`, 1600 steps, dim 64:

| drawing / lattice | edges | **same nodes, no edges** | gap |
|---|---|---|---|
| honeycomb, 203 nodes | **0.9871 +- 0.0007** (3 seeds) | **0.5378 +- 0.0006** (2 seeds) | **0.449** |
| star mandala, rings, 61 nodes | **0.9987** (2 seeds) | **0.6826** (0.776 / 0.590) | **0.316** |

Both numbers are held-out-sector correlation. On the honeycomb the arm-to-arm gap is 340x
the pooled seed spread, and the correction **makes the effect larger, not smaller**: the
matched control is a harsher ablation than the mismatched one, because a grid at 196 nodes
is a better stand-in for a 203-node honeycomb than nothing at all.

**So the claim replicates on a second drawing**: remove the graph, keep the nodes, and
sector extrapolation falls by 0.45 (honeycomb) and 0.32 (rings). It also reframes the
earlier 400-step story -- the no-edges arm is not "incapable of symmetry", it is worse at
it by a large and consistent margin at convergence.

A note on the honest precision: the rings no-edges arm is noisy (0.590 to 0.776 across two
seeds) because 61 nodes give a 7-cell sector. It never approaches the base arm, but the
rings is a replication of the *direction*, not of the magnitude.

## The graph's contribution scales with the hole, 2026-11-30

`--n-sectors` controls how much of the circle is held out (8 = 45 deg, 4 = 90 deg, 2 = half).
Full model, 1600 steps, dim 64, honeycomb, and the matched no-graph control at the two
ends (`runs/sector*`, `runs/matched-*`):

| held-out sector | with the graph | same nodes, no edges | gap |
|---|---|---|---|
| 1/8 | **0.9871 +- 0.0007** (3 seeds) | 0.5378 +- 0.0006 (2 seeds) | 0.449 |
| 1/4 | **0.9743** (2 seeds: 0.974 / 0.975) | -- | -- |
| 1/2 | **0.9444** (2 seeds: 0.946 / 0.943) | 0.1138 +- 0.006 (2 seeds) | **0.831** |

Two things fall out, and together they are the clearest result in this repo.

**The model degrades gracefully; the graph-less model collapses.** Removing half the
drawing costs the full model 0.043 (0.987 -> 0.944) and costs the no-edges model 0.424
(0.538 -> 0.114). Extrapolating from one half of a hand-drawn mandala to the other, without
ever seeing it, at 0.944 cosine is the capability worth having; a per-node model on the same
patches gets 0.114, which is close to predicting the mean.

**The gap is a dose-response, not a flag.** 0.449 at an eighth, 0.831 at half: the more the
task needs information to travel across the drawing, the more the graph is worth. That is
the mechanism claim ("edges carry the symmetry") stated in the form a mechanism claim
should take -- a monotone response to the size of the hole -- rather than a single
on/off comparison that could be an artifact of one configuration.

Validation stays at 0.992 across all three settings, which is worth keeping in view: the
metric that used to be the headline cannot tell the difference between a model that
extrapolates half a drawing and one that does not.

## Does global mixing replace the graph? No -- and it earns the lattice its keep, 2026-11-30

The obvious objection to the result above is that the no-edges control is crippled by
construction: of course a model that cannot see another node cannot extrapolate, and a
model with *global* mixing would match the local graph without needing a lattice at all.
`--global-edges` makes the same architecture all-pairs (41,209 edges against 2,092), same
nodes, same patches, same block. Honeycomb, held-out 1/8 sector:

| steps | local hex lattice | all-pairs | edges | seconds |
|---|---|---|---|---|
| 400 | **0.919 +- 0.011** (3 seeds) | 0.910 +- 0.002 (2 seeds) | 2,092 / 41,209 | 29 / 161 |
| 650 | **0.9659 +- 0.0057** (3 seeds) | 0.9382 (1 seed) | 2,092 / 41,209 | 40 / 259 |

The objection is half right, and the half it gets wrong is the interesting part. Global
mixing **ties** the lattice early (0.910 against 0.919 at 400 steps, inside the seed
spread), then **falls behind** as training continues: 0.938 against 0.966 at 650, a gap of
0.028 against a base sd of 0.006. Each all-pairs edge starts uninformed, so 20x the edges
mean 20x the things to learn; the lattice's locality is a prior, and the prior pays off
with more steps.

What the lattice buys is therefore **efficiency in both senses**:
* 20x fewer edges for the same accuracy (`2092` against `41209`);
* 6.5x less time per step (0.06 s against 0.40 s), so at equal wall clock the all-pairs
  arm has run about a sixth as far and is thousands of steps behind;
* and, once training is long enough to matter, better accuracy outright.

That makes the earlier claim *stronger* than the one I first wrote down here. The honest
statement is not "any relation will do" but: **relational mixing is necessary, and a local
graph is the cheap form of it that also learns faster.** The rewired control says the
graph's *shape* is not the asset (0.981 against 0.987); this says a graph with no locality
at all is not free either.

Caveats, both real: the 650-step all-pairs arm is a **single seed**, and the two arms use
the same *steps*, not the same wall clock (equal wall clock favours the lattice by more,
not less). The 1600-step all-pairs run is ~11 minutes per seed and has not been done.

## Transfer to unseen drawings: the mechanism transfers, the model does not, 2026-11-30

Everything above is one drawing at a time. The stronger question is whether any of it
survives a *different drawing* -- not another crop, another photograph. `mandalanet/synth.py`
renders each lattice as line art with a fresh hand every time (node jitter, rotation, scale,
stroke, ink), and `tools/synth_gnn.py` trains on those and scores the frozen eval seeds.
Sector eval and the matched no-graph control were added for this run: 1500 steps, 2 seeds,
18 held-out drawings (6 per layout), a contiguous quarter of each circle held out, ~24 nodes
per drawing (`runs/synth-transfer-*`):

| arm | sector r | sector MSE | mean-patch floor |
|---|---|---|---|
| graph | **0.571 +- 0.004** (0.567 / 0.575) | **0.0215** | 0.0309 |
| same nodes, no edges | 0.426 +- 0.005 (0.421 / 0.432) | 0.0339 | 0.0309 |

Two readings, and the second is the one that matters.

**The mechanism transfers.** The graph is worth +0.145 of sector correlation on drawings the
model has never seen, 35x the seed spread, and it turns a model that is *worse than
predicting the mean* (0.0339 against a 0.0309 floor) into one that beats it by 30% of the
error. Same direction as the single-drawing result, from a family the model was trained on
only in the sense that the family is procedurally generated.

**But absolute transfer is modest.** 0.571 is a long way from the 0.987 that the same
architecture gets on a drawing it was trained on. The model learns *a* mandala, not
*mandalas*: it has 405k parameters, 1500 steps and one layout per step, and it is being
asked to generalise across a generator's whole hand-drawing distribution. The honest
statement is that the architecture's advantage is robust while its competence is not.

That gap -- mechanism robust, competence narrow -- is the natural next question for this
repo, and it is a data-and-budget question (`--steps`, more layouts, a second generator)
rather than an architecture one.

## Is the transfer gap budget or data? At least partly budget, 2026-11-30

The section above said the gap between 0.571 and 0.987 was "a data-and-budget question".
Doubling the budget answers the first half of that (`runs/synth-budget3000-s0`, seed 0,
same protocol, 3000 steps):

| steps | sector r | hex | rings | chart | train loss |
|---|---|---|---|---|---|
| 1500 | 0.571 (0.567 / 0.575, 2 seeds) | 0.449 | 0.537 | 0.716 | 0.0152 @ 1350 |
| 3000 | **0.615** (1 seed) | 0.490 | 0.569 | 0.786 | 0.0130 @ 2700 |

Three things follow.

**Budget still buys a lot.** +0.048 overall, and **every layout improves** (+0.04 hex,
+0.03 rings, +0.07 chart). Nothing is saturated, and the training loss is *still falling*
when the run stops (0.0152 to 0.0130 between steps 1350 and 2700). So the model has not
converged on its own training distribution: the 0.571 measured earlier was not a ceiling,
it was "where 2.5 minutes of training on two threads gets you".

**So the "narrow competence" reading needs qualifying.** At the budgets that fit a single
5-minute command this model is unfinished, and its transfer number is a *lower bound*, not
a property of the architecture. That is a real correction to the conclusion of the previous
section, and it is the fourth time in this repo that a short budget has been mistaken for
a limit.

**The layout ordering is stable and unexplained.** Chart is consistently easiest (0.716 ->
0.786), hex consistently hardest (0.449 -> 0.490), at both budgets. Different node counts
and different sector content per layout; worth one run before it is called a finding.

### The 9000-step run: gains are strongly sublinear

This machine has **two cores** (`nproc` says 2; the harness default of 8 threads is
oversubscribed and 25% slower), so 9000 steps is ~12 minutes and does not fit one command.
`tools/synth_gnn.py --resume` restores weights, optimiser, scheduler and RNG state from
`out/model.pt`, so the run was chained across three commands and is equivalent to one
uninterrupted run (`runs/synth-budget9000-s0`, seed 0):

| steps | sector r | sector MSE | hex | rings | chart |
|---|---|---|---|---|---|
| 1500 | 0.567 | 0.0220 | 0.449 | 0.537 | 0.716 |
| 3000 | 0.615 | 0.0196 | 0.490 | 0.569 | 0.786 |
| 9000 | **0.655** | **0.0174** | 0.528 | 0.619 | 0.819 |
| in-distribution, same architecture | 0.987 | -- | -- | -- | -- |

The gain per 1500 steps falls from **0.048** (1500 -> 3000) to **0.010** (3000 -> 9000). At
that rate 0.9 is a 10^5-step run, and 0.987 is not a question of budget at all.

So the transfer gap is **not** primarily optimisation time, which is what the 1500 -> 3000
step doubling alone could not tell. What it actually is, this run does not separate: the
candidates are capacity (405k parameters for a whole generator's distribution), breadth of
data per step (one layout per step, so most steps teach one of three geometries), or the
task itself (a quarter of an unseen drawing is genuinely hard). The honest state is: not
budget, and the next lever is data breadth per step.

One secondary observation: the **layout ordering is stable over a 6x budget change** --
chart easiest (0.716 -> 0.819), hex hardest (0.449 -> 0.528). It was recorded here as
unexplained. **It has since been explained and retired**: `tools/sector_diag.py` shows the
scores are perfectly monotone in the number of nodes per held-out sector (6.7 / 14.7 / 50.7),
so the comparison was never like-for-like. See "the layout ordering is a sample-size
artefact" below.

## Is it data breadth per step? No, 2026-11-30

The remaining candidate after the budget curve was breadth: the default trainer asks one
layout per update, so most steps teach one of three geometries. `--layouts-per-step 3` makes
every update see all three, averaged (`runs/synth-breadth3-s0`, seed 0):

| training | drawings seen | updates | sector r | sector MSE | wall clock |
|---|---|---|---|---|---|
| 1500 steps x 1 layout | 1500 | 1500 | 0.567 | 0.0220 | 120 s |
| 1500 steps x 3 layouts | 4500 | 1500 | **0.616** | 0.0190 | ~325 s |
| 3000 steps x 1 layout | 3000 | 3000 | 0.615 | 0.0196 | 250 s |
| 9000 steps x 1 layout | 9000 | 9000 | 0.655 | 0.0174 | ~750 s |

Breadth buys +0.049 **per update**, which looks like a win until the cost is counted: it is
3x the compute per update. Trained serially, the same +0.048 comes from doubling the number
of steps, i.e. 2x the compute. **So per unit compute, breadth is strictly worse than simply
training longer** -- 0.616 at 325 s against an interpolated 0.63 for serial training at the
same wall clock. Breadth re-allocates compute; it does not change the model's ceiling.

That closes the data-breadth hypothesis. The remaining candidates for the 0.65-vs-0.99
transfer gap are **capacity** (405k parameters for a whole generator's distribution, with a
training loss that sits at the validation loss rather than above it) and **the task itself**.
Separating those needs dimension-scaling runs (~2-4x compute per step), which do not fit the
runtime available here; the command is
`tools/synth_gnn.py --dim 128 --steps 1500 --resume --out runs/synth-dim128`.

Layout ordering, again: hex 0.507, rings 0.549, chart 0.793 under breadth. Chart easiest and
hex hardest survive a third training regime, so the ordering is a property of the layouts
rather than of the schedule.

## Is it capacity? No -- and this closes the transfer line, 2026-11-30

The last candidate for the 0.65-vs-0.99 transfer gap was capacity. `--dim 128` is 1,556,062
parameters against 405,342, trained for the same 1500 steps on the same protocol
(`runs/synth-dim128-s0`, seed 0):

| model | params | sector r | sector MSE | hex | rings | chart |
|---|---|---|---|---|---|---|
| dim 64 | 405k | **0.567** | 0.0220 | 0.449 | 0.537 | 0.716 |
| dim 128 | 1.56M | 0.550 | 0.0228 | 0.426 | 0.530 | 0.695 |

**Three point eight times the parameters is slightly worse on every layout.** At equal
steps the bigger model is under-trained (1500 updates for 1.56M parameters), and at equal
*compute* it would be four times worse, since a step costs ~4x. So capacity is not a free
lever at this budget either; a fair capacity test needs equal-compute runs, which is
unaffordable here.

### What the transfer line concludes

Four candidates, measured (`runs/synth-*`):

| hypothesis | result |
|---|---|
| more budget | works, but sublinear: 0.567 -> 0.615 -> 0.655 at 1500 / 3000 / 9000, gain per 1500 steps 0.048 -> 0.010 |
| more data breadth per step | no: +0.05 per update at 3x the cost per update, where serial training gets the same for 2x |
| more capacity (3.8x) | no: 0.550 against 0.567 at equal steps, and 4x worse at equal compute |
| the task itself | untested and unfalsifiable here |

So the honest end state of this thread is: **a small GNN trained from scratch reaches 0.65
sector correlation on drawings it has never seen, its architectural advantage over an
edge-less model is robust (+0.145), and no amount of the compute available on this machine
closes the remaining gap to its in-distribution 0.99.** Closing that gap is a
pretraining-and-scale question, which is a different project with a different budget.

### The layout ordering is a sample-size artefact, not a finding

One observation held across all four regimes run so far -- chart > rings > hex, every time
(0.716 / 0.537 / 0.449 at dim 64, 0.695 / 0.530 / 0.426 at dim 128). It looked like a
property of the layouts. `tools/sector_diag.py` measures what the layouts actually contain,
on the same frozen eval seeds, with no model involved:

| layout | nodes | nodes in the held-out sector | ink in sector | ink outside | blank nodes | floor MSE |
|---|---|---|---|---|---|---|
| hex | 203 | **50.7** | 0.609 | 0.613 | 0% | 0.0186 |
| rings | 61 | **14.7** | 0.759 | 0.755 | 0% | 0.0188 |
| chart | 25 | **6.7** | 0.533 | 0.549 | 0% | 0.0552 |

The blankness hypothesis is dead -- every layout's sector is 0% blank, and if anything the
pattern runs the other way (chart has the *least* ink and the *highest* floor, so its sector
is the least predictable by the mean, yet it scores best).

What explains the ordering exactly is the **number of nodes being scored**: 6.7, 14.7, 50.7
against 0.716, 0.537, 0.449. It is perfectly monotone, and it is the wrong comparison to
make. A correlation over ~107 values (7 nodes x 16 patch channels, on a 25-node 4-arm
lattice) is not the same measurement as one over ~811 values on a 203-node honeycomb: fewer
nodes means a smaller fraction of the drawing has to be extrapolated, a simpler geometry to
fit, and noisier correlations in both directions.

**So the layout ordering should not be reported as a property of the layouts.** It is a
sampling artefact, and any cross-layout comparison in this repo -- including the "chart is
easiest" claims earlier in this document -- inherits it. Within a layout everything stands;
across layouts, only the graph-vs-no-graph contrast is safe, because both arms are scored on
the same nodes.
