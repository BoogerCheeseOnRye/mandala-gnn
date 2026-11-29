# Promo style

The spec for the mandala-gnn promo cuts, taken from the 15-second piece that is
in the repo (`docs/img/mandala-gnn-promo.mp4`, generated on opencode, streamed
by the project page). Every number
below was measured from that file, so the next cuts can match it instead of
re-inventing it. Frames were sampled every 0.5 s with ffmpeg; palettes are
sampled from the decoded frames and composited, so a value marked *composited*
is what the viewer sees, not what the bar was authored as.

## Delivery

| | |
|---|---|
| frame | 1920 x 1080, 60 fps, 16:9 |
| codec | H.264 High, yuv420p, ~11.6 Mb/s |
| duration | 15.00 s |
| audio | AAC-LC, 48 kHz stereo, 200 kb/s |
| size | 21.8 MB |

A 60 s cut at this bitrate is ~87 MB, which is where GitHub refuses a single
file. For longer cuts drop to 30 fps and CRF 20 (typically 3-5 Mb/s, so a minute
lands near 25-40 MB), or keep the 1080p60 master out of git and link a release
asset or the Hugging Face repo. The Pages site can only stream files under
`docs/`, so that is where this one lives and where the README points: one copy,
served by Pages and by the repo.

## Palette

| role | value | where |
|---|---|---|
| field | `#010003` | corner sample: near-black with a trace of blue; no vignette needed, the core glow does it |
| gold deep | `#483018` | quantised dominant: edge glow, shadowed line work |
| gold mid | `#604830` | quantised dominant: the graph's edge mesh |
| gold light | `#f0d8c0` | quantised dominant: node cores, the warm highlight on the wordmark |
| cream | `#f2f0e6`, blooming to `#ffffff` | numerals, `MANDALA-`, the stat strip |
| gold accent | `#b69a23` body, `#fffa6a` bloom | `GNN` in the wordmark, the wedge r figure on the title card |
| cool accent | `#aed6df` | the MSE figure and the repo URL -- the only two cool things on screen |
| head meter, gold | `#886613` *composited* | the attention bars are translucent, ~60% over the field |
| head meter, crimson | `#8e415a` *composited* | |
| labels | cream at ~55% | letterspaced caps above every figure |
| footnote | grey, sentence case | the one-sentence description, not spaced caps |

Rule of thumb from the cut: gold is the drawing and the headline number, cream
is every other claim, the cool accent marks the second measurement and the
address, and nothing else gets a hue. Both text colours bloom: glyphs are drawn
at their body value and carry a wide glow a few stops brighter, which is why the
brightest-pixel sample (`#fffa6a`, `#ffffff`) is not the fill.

## Type

* Wordmark: heavy condensed grotesque, all caps, near-flat terminals (Archivo
  Black / Anton territory), tracking ~+0.04em. `MANDALA-` in cream, `GNN` in
  the gold accent.
* Labels: light neutral grotesque, all caps, ~10-11 px at 1080p, tracking
  ~+0.18em, ~55% opacity.
* Figures: same light grotesque, tabular, no tracking. Large figures are the
  only text that moves.
* Sentences: sentence case, ~22 px, grey, never letterspaced.

The exact faces are not recoverable from the render; these three roles are what
have to stay consistent.

## Layout at 1080p

* Safe margin 90 px. Persistent watermark top-left (`MANDALA-GNN`, small) and
  attribution top-right (`AARKANUM DESIGNS`).
* Centre motif: the mandala graph, diameter ~54% of frame height, glow centred
  on the hub. It is the same topology the model sees -- nodes and edges only,
  no image underneath.
* Right rail (x ~1480-1860): stacked metric blocks, label above the figure,
  left-aligned, one hairline between blocks. This cut carries wedge r, wedge
  MSE with its floor, then parameters and training time side by side.
* Title card: wordmark centred, ~120 px cap height, one sentence beneath, then
  a four-cell stat strip across the bottom third with hairline dividers. Every
  cell keeps its label in spaced caps under the figure (`WEDGE R`, `WEDGE MSE`,
  `PARAMETERS`, `CPU TRAINING`) -- the strip only reads on a first watch because
  of them, so they are not optional. The repo URL sits under the strip in the
  cool accent, and one more spaced-caps row closes the card:
  `ON-DEVICE · ONE DRAWING · ONE THREAD · NO CLOUD`.

## Beat sheet

Sampled at 0.5 s, so +/- half a second.

| t | beat | what moves |
|---|---|---|
| 0.0-1.4 | build | empty ring, then the node field, then the edges draw outward; the hub ignites |
| 1.5-3.8 | wordmark | `MANDALA` resolves under the motif, breathes once, one-line caption fades in |
| 4.0-7.3 | cockpit | cut to the cockpit framing: one 45 deg wedge visibly empty, head meters fill (41%, 27%, ...) |
| 7.5-11.3 | measurement | wedge fills; wedge r counts 0.273 -> 0.872 -> 0.904 and settles; MSE 0.00268 and its floor arrive |
| 11.5-15.0 | title card | `MANDALA-GNN` + one sentence + `0.904 · 0.00268 · 405,342 · 88 s`, each with its label, then the URL and the tagline row |

Audio: one continuous bed, no silence, no downbeat on the cut. Mean level rises
from -20.9 dB in the first two seconds to -14.7 dB over the title card, so the
build is in the mix as well as the picture.

## Numbers come from the run files, not from the edit

This cut quotes `runs/main-hex/metrics.json` exactly:

| on screen | file |
|---|---|
| 0.904 | `wedge_corr` 0.9036 |
| 0.00268 | `wedge_mse` 0.002679 |
| 0.01536 | `mean_baseline_wedge_mse` 0.015359 |
| 405,342 | `params` |
| 88 s | `seconds` 88.4 |
| 26 cells | the wedge mask's node count |

Any new cut should read those fields rather than retyping them, and if a
different drawing or mesh is the subject, every figure has to move together --
including the cell count and the floor.

## Fixes for the next cut

* The rail reads `PATCH FLOOR 0:01536`: a colon where the decimal point belongs.
* Figure/label pairs are the only place the viewer learns what a number is; if a
  block gains a third line (e.g. seed spread), it needs its own label rather than
  free-floating grey text.
* Size discipline above, before a minute-long cut goes into git.

## What "more detailed" can mean, using what the repo already has

* The second drawing set: `hex-lattice` (0.538), `star-8-mandala` (0.964),
  `diamond-mandala` (0.993) -- three more motifs, and the 8-fold `rings8` mesh
  is a different lattice shape to animate.
* The control beat that makes this repo unusual: honeycomb 0.896 against
  `rewired` 0.878 at the same 203 points, and the three negative transfer runs
  (R0, R1, R2). A confident promo that also says what did not work is on-brand
  here.
* Cockpit native motion, which the current cut fakes with a rail overlay: the
  hop-distance halo wave and head-coloured edges are already computed per pass
  (`POST /api/redraw` returns `hop`, `headEdge`, `heads`).
