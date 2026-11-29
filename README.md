# mandala-gnn

**Project page:** https://boogercheeseonrye.github.io/mandala-gnn/  
**Paper:** https://boogercheeseonrye.github.io/mandala-gnn/paper.html  
**Weights:** https://huggingface.co/BoogerCheeseOnRye/mandala-gnn  
**Ablation sweep:** https://huggingface.co/datasets/BoogerCheeseOnRye/mandala-gnn-ablations

![python](https://img.shields.io/badge/python-3.10+-blue)
![license](https://img.shields.io/badge/license-MIT-green)
![params](https://img.shields.io/badge/parameters-405%2C342-orange)
![tests](https://img.shields.io/badge/smoke%20suite-passing-brightgreen)

|  |  |
|---|---|
| **Task** | masked-patch reconstruction of a hand drawing on a lattice, with a contiguous wedge of the drawing held out and never trained on |
| **Model** | 405,342 parameters: RBF + angular-harmonic edge features, attention blocks, a chaos pyramid (L0 -> L1 -> L2), a gated residual climb, a patch head |
| **Geometries** | 14 lattices in one model, 2D and 3D (`--mesh`), plus the controls that make the comparison mean something |
| **Depth without weights** | `--loop N` re-runs the same weights over their own output: +0.040 wedge r on the honeycomb at two passes |
| **Films** | [15 s promo](docs/img/mandala-gnn-promo.mp4) and [24 s exploded explainer](docs/img/circuit-explode.mp4), 1080p, streamed on the project page |
| **Evidence** | every number here comes from a `runs/*/metrics.json`; two seeds and the `rewired` / `none` controls sit next to each claim |
| **Docs** | [results](docs/results.md) · [roadmap](ROADMAP.md) · [film contract](docs/circuit-video.md) · [promo spec](docs/promo-style.md) · [paper](https://boogercheeseonrye.github.io/mandala-gnn/paper.html) |

![The live cockpit](docs/img/cockpit.jpg)

A small research prototype built from hand drawings: a geometric GNN whose
*topology is read off the sketches*, a residual multi-scale pyramid on top of
it, and a real training/eval loop with ablations. Three are the original
photographs; three more come from the artist's own archive -- a clean ink
lattice and star mandalas at 8- and 4-fold symmetry -- cropped and normalised
by `tools/prep_art.py`.

The prompt that started it asked for a hybrid geometric GNN over a hexagonal
sketch, radial edges for sparse message passing, symmetry-aware attention, and
a pyramid of residual blocks with learnable radial biases. That is what the
code does -- with the drawings as data rather than decoration.

## The idea in one picture

```
 drawing  ---------------->  mesh (nodes + radial/ring/spoke edges)
   |                              |
   |  local patch per node        v
   +------------------->  RadialAttention  (content + geometry bias + symmetry
   |                        |              harmonics + learned edge gate)
   |                        v
   |                   ChaosPyramid  (cell-pool down x3, gated residual up,
   |                        |         learnable per-level read-out weights)
   |                        v
   +------------------->  patch prediction  ->  redrawn image
```

* `mandalanet/lattices.py` -- the sketches as graphs: honeycomb with 6-fold
  radial edges, concentric spoke mandalas (12- and 8-fold), hub-and-spoke
  chart, plus jittered/random/grid/rewired controls and an edgeless variant.
* `mandalanet/layers.py` -- `RadialAttention`: attention logits get a learnable
  bias from an RBF over edge length, cos/sin harmonics of the edge angle (the
  n-fold symmetry), both endpoint radii and the edge type. Messages are scaled
  by a learned edge gate, so the model can close edges the drawing does not
  support. `RadialBlock` wraps it pre-norm with an MLP.
* `mandalanet/pyramid.py` -- spatial cell pooling down, gated residual skips
  back up, softmax mixture of per-level mean+max read-outs.
* `mandalanet/model.py` -- `MandalaNet` (shared trunk, patch head, class head).
* `mandalanet/data.py` -- the sketches as data: patch sampling (square or
  disc), masks, the held-out wedge, rotation augmentation.
* `tools/prep_art.py` -- raw photo or page -> 128 px working drawing, with the
  crop, the source id and a hash of the result recorded in `drawings/art.json`.
* `tools/circuit_video.py` -- films one forward pass per geometry (attention,
  pooling, the climb, the patches, the fill loop) straight to mp4.
* `mandalanet/train.py`, `mandalanet/ablate.py` -- training and the sweeps.
* `mandalanet/pyg_adapter.py` -- optional: the same layer as a
  `torch_geometric.nn.MessagePassing` module, exact parity with the pure-torch
  path (tested in `tests/smoke.py` when PyG is installed).
* `docs/design-notes.md` -- prompt-to-code map and the decisions behind it.
* `docs/results.md` -- full tables, including the controls and the failures.

## Task

Masked patch reconstruction on the drawing itself. Each mesh node owns an 8x8
px patch of the sketch (pooled to 4x4 values), so "reconstruct" means "redraw
the pencil". Node features are those patches plus a visibility flag; the model
predicts the patch of every hidden node.

Three disjoint hidden sets, so the numbers mean something:

| set | what it is | what it tests |
|---|---|---|
| `train_mask` | 20% of cells outside one sector | fitting |
| `val_mask` | a different 20% outside that sector | generalisation |
| `wedge_mask` | one 45 deg sector, never trained on | symmetry inpainting |

A position-memorising model cannot fill in the wedge: those positions are never
seen. A model that carries the sketch's angular structure across the graph can.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install torch numpy pillow   # see requirements.txt
.venv/bin/python tests/smoke.py
.venv/bin/python -m mandalanet.train --drawing drawings/hex-tessellation.jpg \
    --mesh hex --steps 400 --out runs/main-hex
.venv/bin/python -m mandalanet.train --drawing drawings/star-8-mandala.png \
    --mesh rings8 --steps 400 --out runs/art-star8-main
.venv/bin/python -m mandalanet.train --task classify --steps 150 --out runs/classify
.venv/bin/python -m mandalanet.ablate --axis mesh --seeds 2 --workers 3 --out runs/abl-hex
./tools/experiments.sh        # everything, ~45 min on this phone
```

`runs/<name>/recon.png` is `drawing | what the model sees | prediction |
composite` (3x). Docs: `docs/design-notes.md`, `docs/results.md`.

## Live demo

```bash
./run.sh            # start the server if needed, then open localhost:8000
./run.sh status
./run.sh stop
```

The static project page in `docs/` (GitHub Pages) is generated with
`tools/build_pages.sh`; it embeds the paper, the results and a recorded clip,
because Pages cannot run the Python server.

`run.sh` is also on PATH as `mandala-gnn` and installed as a Linux app
(`~/.local/share/applications/mandala-gnn.desktop`), so it can be opened from
the app drawer without a terminal.

The page comes up in about a second, before torch or the checkpoint is in
memory: the drawing, mesh and metrics are served from `demo.json` next to the
weights. Its **launch the model** button imports torch, builds the network and
loads `model.pt` (about 4.5 s cold on this phone, 0.3 s of it the weights), then
runs the held-out-wedge demo. `tools/dump_demo_state.py` regenerates the cache
after retraining.

The page is one fixed, no-scroll cockpit in landscape (topology | chat | live
rail); portrait phones get a stacked, scrollable fallback and a fullscreen
button tries to lock orientation there. The **Paper** and **Data** buttons open
full-screen sheets instead of stretching the live view.

Chat is the only control surface: say anything and it runs one real forward
pass. `hide sector 4`, `held-out wedge`, `hide 24 random cells`, `clear`,
`results` and `heads` are understood; any other sentence is deterministically
mapped to a sector, masked and reconstructed, and the reply reports what it
masked and the measured r / MSE / latency. A tap on the drawing masks the cells
under the finger. Every gate, hop count, latency and predicted patch on the
canvas comes from that pass, not a recording.

The right rail shows the four attention heads: each meter is that head's share
of the attention routed in the pass just run (the edge gate itself is a function
of edge geometry, so it does not change between passes — the attention does),
the canvas colours each edge by the head carrying the most attention over it,
a halo wave follows the BFS hop distance from visible cells, and head-coloured
pulses travel along the strongest edges.

Endpoints: `GET /api/state`, `POST /api/load`, `POST /api/redraw` (returns
`gates`, `headEdge`, `heads`, `hop`, `top`, `nodeErr`, composite/prediction
PNGs), `GET /recon.png` — the page is plain HTML/CSS/JS with no build step.

## Promo

[![The 15 s promo: MANDALA-GNN over the gold mandala graph](docs/img/promo-poster.jpg)](https://github.com/BoogerCheeseOnRye/mandala-gnn/blob/main/docs/img/mandala-gnn-promo.mp4)

15 s, 1080p60 ([mp4](https://github.com/BoogerCheeseOnRye/mandala-gnn/blob/main/docs/img/mandala-gnn-promo.mp4),
21.8 MB). Every figure in it is read from `runs/main-hex/metrics.json`: the
mandala draws itself, the held-out wedge opens in the cockpit, and the wedge r
counts to 0.904. The cut's palette, type, layout, beat sheet and the rules for
the next one are in [docs/promo-style.md](docs/promo-style.md).

The explainer is [docs/img/circuit-explode.mp4](docs/img/circuit-explode.mp4)
(24 s, 1080p60, 7 MB, the promo's bed slowed to fit): one real forward pass per
geometry with the pyramid **exploded** -- every level on screen at once, L0 in
front, L1 and L2 behind it, struts from each cell to the pooled cell it feeds,
attention lit on all three simultaneously -- then the loop, the same weights fed
their own output, with the wedge error falling pass by pass. It is rendered from
the checkpoints by `tools/circuit_video.py`; every edge and number on screen
comes out of that pass and the run's `metrics.json`, and the project page streams
both cuts. [docs/circuit-video.md](docs/circuit-video.md) has the data contract,
the beat sheet and the flags.

### Looping the circuit

`--loop N` runs the *same* pyramid weights N times, feeding the finest node
states back in (`loops` in the forward output keeps each pass). Parameters do
not change: 405,342 at every depth. On the 203-cell honeycomb, two passes beat
one -- wedge r 0.936 +- 0.016 vs 0.896 +- 0.010 over two seeds, wedge MSE
0.00182 vs 0.00281 -- while a third pass lands inside the seed spread (0.931 +-
0.004) and costs in-distribution accuracy. On the 25-cell diamond, where the
single pass is already at 0.993, looping wins nothing (0.980 / 0.990). Inside
one trained model the effect is monotone: pass 1, 2, 3 give wedge r 0.701 /
0.885 / 0.930, because that head was trained with three passes. Full numbers in
[docs/results.md](docs/results.md).

## Results

Held-out 45 degree sector of the hex-tessellation drawing, never trained on:

| | wedge r | wedge MSE |
|---|---|---|
| mean-patch floor | - | 0.0154 |
| plain MLP (no edges, no pyramid) | 0.00 | 0.0286 |
| pyramid pooling, **no edges** | 0.73 | 0.0177 |
| **honeycomb mesh, full model** | **0.90** | **0.0030** |
| same nodes, random edges (`rewired`) | 0.88 | 0.0033 |
| square grid, disc patches | 0.99 | 0.0019 |

What survives scrutiny:

* Edges are worth 6x on the missing wedge; the pyramid is worth another 4-5
  points of correlation over a flat stack; removing the angular symmetry bias
  collapses the run (0.24 r); removing the edge gate collapses it too (0.08 r).
* The *specific* lattice is not measurably doing the work: random edges on the
  same 203 node positions score within 2 points of the honeycomb. The grid's
  6-point win with square patches disappears with disc patches - it was patch
  tiling, not topology.

### The second drawing set

Three more drawings, same protocol (400 steps, 2 seeds, one 45 degree wedge
never trained on). `floor` is the do-nothing predictor's error on that drawing.

| drawing | mesh | nodes | wedge r | wedge MSE | floor |
|---|---|---|---|---|---|
| `hex-lattice` (dense ink) | honeycomb | 203 | 0.538 +- 0.064 | 0.0267 | 0.0370 |
| `hex-lattice`, random edges | rewired | 203 | **0.603 +- 0.070** | **0.0240** | 0.0370 |
| `hex-lattice`, no edges | - | 196 | 0.178 +- 0.053 | 0.0347 | 0.0370 |
| `star-8-mandala` | 8 spokes x 5 rings | 41 | **0.964 +- 0.032** | **0.0016** | 0.0325 |
| `star-8-mandala`, no edges | - | 196 | 0.516 +- 0.019 | 0.0291 | 0.0325 |
| `diamond-mandala` | hub, 4 arms, lens ribs | 25 | **0.993 +- 0.002** | **0.0003** | 0.0478 |
| `diamond-mandala`, no edges | - | 196 | 0.656 +- 0.004 | 0.0279 | 0.0478 |

The two clean radial drawings land near the ceiling -- 20x and 150x below the
mean-patch floor -- so the symmetry-aware path reproduces on drawings it was
never tuned for. The dense ink lattice is the hardest drawing here (0.54
against 0.90 on the hex-tessellation photo): edges still carry it (0.18 with
none), and the real honeycomb ties a rewired graph at the same 203 points, so
its specific wiring is again not the active ingredient. Reconstructions:
`runs/art-hex-main/recon.png`, `runs/art-star8-main/`, `runs/art-diamond-main/`;
full tables in [docs/results.md](docs/results.md).

Beyond reconstruction, three transfer experiments test the lattice directly,
and all three come out negative: the drawing is not a positional prior for a
language model (R0 — 4.661 bits/code against 4.534 for plain order, and within
0.03 of a shuffled control), the pair-bias mechanism is 3% behind RoPE on
byte-level code (R1), and the drawing is not a better computation graph than a
random one with the same nodes and edges (R2 — 0.996/0.982 against 1.000 on the
203-node layout, with a degree-matched rewired control at 1.000). Designs,
costs and kill criteria: **[ROADMAP.md](ROADMAP.md)**.

Full tables, both patch shapes, all seeds: **[docs/results.md](docs/results.md)**,
and as raw files on Hugging Face:
[huggingface.co/datasets/BoogerCheeseOnRye/mandala-gnn-ablations](https://huggingface.co/datasets/BoogerCheeseOnRye/mandala-gnn-ablations).

## Publishing to Hugging Face

The checkpoint and the sweeps are mirrored there, generated from this repo so
nothing is hand-maintained on the Hub:

```bash
hf auth login          # once
./tools/push_hf.sh     # model + dataset (+ Space, if the account can host one)
./tools/push_hf.sh --stage   # assemble the folders, upload nothing
```

`tools/push_hf.sh model` and `... dataset` are the two repos that exist:
`BoogerCheeseOnRye/mandala-gnn` (weights, metrics, `demo.json`) and
`.../mandala-gnn-ablations` (every sweep, plus a flattened `summary.csv`).
The third target is a Docker Space that serves this exact cockpit on port 7860;
its files are in `tools/hf/` and are staged the same way, but Hugging Face now
requires a PRO subscription to host Docker Spaces, so it is not published.

## Energy head: one search loop, measured and closed

The obvious follow-up is to search instead of predicting once: freeze the
backbone, learn a scalar `E(h) = Σφ(h_i) + Σψ(h_i, h_j, e_ij)` over its node
states, and descend it on the hidden cells. It is implemented in
`mandalanet/energy.py` (6,946 parameters) and tested end to end by
`tools/energy_experiment.py` on all three drawings, merged by
`tools/energy_compare.py`.

| test | hex (203 nodes) | mandala (61) | chart (25) |
|---|---|---|---|
| baseline wedge r | 0.9057 | 0.7663 | 0.9357 |
| E(true) − E(model's guess) | +0.08% | +0.36% | −0.03% |
| descend h, 25 steps | 0.9049 | 0.7622 | 0.9354 |
| best of 8 sampled states, Δr | −0.0007 ± 0.0009 | −0.0003 ± 0.0036 | +0.0002 ± 0.0005 |
| descend the completion, 10 steps | 0.832 → 0.156 | 0.697 → 0.015 | 0.789 → 0.132 |
| visibility ranking, 24 pairs | 24/24 | 19/24 | 14/24 |
| per-node E vs per-node error | −0.52 | −0.66 | +0.75 |

Two things hold on all three drawings: the energy is flat along the quality
axis (within 0.4% from the guess to the true patches, sign inconsistent), and
descending it never improves the redraw -- while letting the patches themselves
move destroys the drawing as the score improves. The visibility ranking does
*not* replicate (24/24, 19/24, 14/24 against 12/24 for chance), so "visibility
scorer" is a fact about the 203-node graph, not about the method.

The last open question was reranking: given eight completions, pick the one
closest to the truth. Four candidate regimes, 60 training and 40 held-out
masks (plus the wedge) per drawing, labels from the decoded patches so they
never enter the head's input (`tools/energy_selector.py`,
`runs/energy-selector/results.json`). Held-out pairwise accuracy, chance 0.5:

| candidates | hex | mandala | chart |
|---|---|---|---|
| 8 dropout samples of the same input | **0.500** | **0.505** | **0.507** |
| same mask, different amounts visible | 0.807 | 0.649 | 0.562 |
| same mask, same count, different subsets | 0.671 | 0.506 | 0.681 |
| fixed temperature, σ 1.0 / 2.0 | 0.463 / 0.475 | 0.447 / 0.553 | 0.514 / 0.539 |
| *neighbour smoothness*, sampler (no learning) | 0.598 | 0.451 | 0.590 |
| *count of visible cells* (no learning) | 0.794 | 0.642 | 0.525 |

On the regime a reranker meets it is at chance on all three (pooled 0.504 ±
0.014) while fitting its training masks at 0.598-0.613, and a one-line
smoothness prior beats it on two drawings. Where it does order above chance it
is either reproducing a count (0.807 against 0.794) or ranking which
fixed-size subset was seen (0.671 / 0.681) -- neither is a question a search
loop asks. The inverted-label head falls to 0.345 on the subset pairs where the
signal is real and sits at chance on sampler pairs where there is none, so the
loop can learn labels; there are just no useful ones at a fixed input.

What that closes is test-time search *and* reranking on a frozen backbone's
states -- not the direction this repo is on. Topology is untouched by the
result. Write-up and figures:
**[docs/energy.html](https://boogercheeseonrye.github.io/mandala-gnn/energy.html)**.

The next branch is images *and* code in one small model, and its ten-step plan
(with kill criteria) is in [ROADMAP.md](ROADMAP.md#images-and-code-generation-ten-steps-small-and-fast).
Step 1 is measured: the 385 k byte model reproduces R1 at 2.478 bits/byte and
generates at 65-83 B/s single-thread (1 of 16 continuations compiles), while
the 405 k GNN completes a held-out wedge at r 0.906 but only reaches r 0.360
when asked to draw from an empty canvas, against 0.287 for a constant image.
Step 2 froze the scoreboard: 40 hand-written docstring tasks with unit tests and
36 held-out drawings, under one SHA. On those tasks the same model compiles a
real function body on 0 of 40 (a naive `compile()` says 40 of 40, because
whitespace is valid Python) and passes 0 of 40. Step 3 tried capacity (1.26 M
parameters) and 3x the tokens: bits/byte fell 2.478 → 2.156, the task metric
stayed at 0, so the pre-registered kill cut conditional code. Step 4 got
generation to 1,075 B/s on one stream (2,032 over four) by decoding the same
weights in numpy, with identical greedy bytes on all 44 prompts and 0.42 MB on
disk. Step 6 asked two candidates to draw the 36 held-out drawings from an empty
canvas against a mean-image floor and a representation ceiling (the drawing's own
patches through the same renderer): the GNN's fill loop reaches 0.55x the floor
— 60% of the gain the patch representation allows — in 0.48 s, and an AR patch
decoder 0.81x (25%) in 0.36 s. Both missed the pre-registered 2x gate, so no
generator is claimed; the missing 40% is per-cell prediction quality, since
revealing the true patches after every pass changes nothing. Those are the
numbers later steps have to beat.

## What this is not

No claim of a new architecture. The pieces -- message passing, RBF edge
features, angular harmonics, U-Net-style pooling -- are standard; the point is
that they were chosen from the drawings, and the sweep then checks whether the
sketch topology earns its keep. Half of it does: symmetry-aware attention and
the pyramid clearly pay. The hand-drawn *lattice* does not, at this task scale,
which is a more useful thing to know than a demo that only shows the good run.

## Repo map

```
mandalanet/     the model, in torch only (no torch_geometric in the critical path)
  lattices.py    14 meshes: the hand-read 2D lattices, the 3D ones, and the controls
  data.py        drawings -> patches on a lattice; the train/val/wedge split
  graph.py       Graph, spatial pooling, RBF + harmonic edge geometry
  pyramid.py     the chaos pyramid and its gated climb
  model.py       MandalaNet: reconstruction head, classification head, --loop
  train.py       one run -> metrics.json, recon.png, model.pt
  ablate.py      one axis at a time, n seeds, a report the docs quote
  serve.py       the cockpit the film was recorded from
tools/          prep_art.py (crops + provenance), circuit_video.py (the film),
                check_pages.py (CI guard on docs/), build_pages.sh
tests/          smoke.py: the forward pass, the pooling, the loop, the 3D lattices
drawings/       the artwork, plus art.json with source ids and crop provenance
runs/           metrics for every published table; small files only
docs/           the published site: index.html, results, paper, film contract
scripts/        reproduce.sh: every table in this file, in order
```

## Lattices

| mesh | nodes | directed edges | geometry |
|---|---|---|---|
| `hex` | 203 | 2092 | 2D |
| `hex_near` | 203 | 1104 | 2D |
| `hex3d` | 203 | 2092 | 3D |
| `rings` | 61 | 192 | 2D |
| `rings8` | 41 | 128 | 2D |
| `chart` | 25 | 64 | 2D |
| `shells` | 203 | 1548 | 3D |
| `shells_rewired` | 203 | 2380 | 3D |
| `shells_sym` | 200 | 592 | 3D |
| `rewired` | 203 | 2380 | 2D |
| `random` | 203 | 1322 | 2D |
| `jitter` | 203 | 1358 | 2D |
| `grid` | 196 | 702 | 2D |
| `none` | 196 | 0 | 2D |

`hex3d`, `shells` and `shells_sym` are the 3D attempts; `docs/results.md` has
their numbers and why they are not the model's default. `rewired`, `random`,
`jitter` and `none` exist to be beaten, not to be used.

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python tests/smoke.py            # the suite CI runs
python example.py                # one run, one drawing, numbers out
bash scripts/reproduce.sh        # every table, about 25 min on 2 cores
bash run.sh                      # the live cockpit on :8000
```

## Citation

```bibtex
@misc{{mandala-gnn,
  title  = {{Mandala-GNN: masked-patch reconstruction on hand-drawn lattices}},
  author = {{BoogerCheeseOnRye}},
  year   = {{2026}},
  url    = {{https://github.com/BoogerCheeseOnRye/mandala-gnn}},
  note   = {{405k-parameter geometric GNN; ablations, controls and negative
            results are part of the artefact}}
}}
```

## License

MIT -- see [LICENSE](LICENSE). The drawings are the author's own.
