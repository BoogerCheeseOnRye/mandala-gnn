# Paper

`main.tex` is the manuscript; `main.pdf` is the built copy (377 lines of source, 3 figures). Figures come from `figures.py`, which reads `runs/*/metrics.json` and fails if a
run it needs is missing — no number in the paper is typed in from memory except the ones
quoted in prose, and those are checked against the same files.

## Build

The repo needs no TeX installation; the source builds with [Tectonic](https://tectonic-typesetting.github.io),
a single static binary that fetches only the packages it needs:

```bash
# once
curl -sL https://github.com/tectonic-typesetting/tectonic/releases/latest \
  | grep -o 'https://[^"]*x86_64-unknown-linux-musl.tar.gz' | head -1 \
  | xargs curl -sL -o /tmp/tectonic.tar.gz
tar xzf /tmp/tectonic.tar.gz -C ~/.local/bin

# every time
.venv/bin/python paper/figures.py      # regenerate fig/*.pdf from runs/
cd paper && ~/.local/bin/tectonic -X compile main.tex
```

With a normal TeX Live install, `pdflatex main.tex` works too. The source uses only
`geometry`, `graphicx`, `booktabs`, `amsmath`, `amssymb`, `hyperref`, `microtype` and
`caption`, and a hand-written `thebibliography`, so no BibTeX run is needed.

## What is in it

| section | claim |
|---|---|
| Results 4.1 | validation is saturated; the held-out sector is the metric that separates architectures |
| Results 4.2 | the graph's worth scales with the hole: 0.449 at 1/8, 0.831 at 1/2 |
| Results 4.3 | shape is nothing (rewired 0.981 vs 0.987), existence is everything (0.538), locality is a cheap prior (all-pairs ties at 400, lags at 650, 6.5× cost) |
| Results 4.4 | the advantage transfers to unseen drawings (+0.145); the competence does not (0.655 vs 0.987) |
| Section 5 | four things that did not work, with numbers |
| Section 6 | limitations, including no external baselines and the retired cross-layout comparison |

## arXiv submission checklist

**Primary category:** `cs.LG`. **Cross-list:** `cs.CV` (image reconstruction) or `cs.GR`
if the reviewers are graphics people. A first submission to cs.LG needs an endorsement
from an established submitter.

**Upload:** `main.tex` plus `fig/hole.pdf`, `fig/graphkind.pdf`, `fig/transfer.pdf`. arXiv
compiles LaTeX itself, so `main.pdf` is not required, but uploading it in the same archive
is harmless. Do not upload the `.png` files or `figures.py` — they are for the repository.

**Title:** What a graph is worth, and when: symmetry extrapolation in hand-drawn mandalas
with a 405k-parameter geometric network

**Abstract** (plain text, for the submission form):

> We ask a narrow question with a clean control: in a small graph network that reconstructs a
> hand-drawn mandala from the parts it can see, what is the graph actually contributing? On a
> 405,342-parameter geometric GNN we find that a local lattice reaches r = 0.9871 +- 0.0007 on
> a contiguous sector of the drawing that is never optimised, while the same nodes and the
> same patches with the edges deleted reach 0.5378 +- 0.0006, and that the gap is a
> dose-response in the size of the hole: 0.449 at one eighth held out, 0.831 at one half,
> where the full model degrades gracefully (0.987 to 0.944) and the edge-less model collapses
> (0.538 to 0.114). Three further ablations locate the contribution precisely. Randomly
> rewiring the edges onto the same positions costs nothing (0.9812 against 0.9871), so the
> lattice's shape is not the asset. Replacing the lattice with all-pairs attention ties it at
> 400 steps (0.910 against 0.919) and falls behind at 650 (0.938 against 0.966) at 6.5x the
> cost per step, so relational mixing is necessary and locality is a cheap prior. On
> procedurally drawn mandalas the same advantage survives to unseen drawings (+0.145 sector r)
> but the model's absolute competence does not: 0.655 at 9000 steps against 0.987
> in-distribution, with sublinear returns to budget and no gain from 3.8x the parameters or
> from three layouts per update. We report these as measured, including an earlier version of
> the headline that a longer budget reversed, and we release the repository in which every
> number in this paper is a file.

**Comments field:** `8 pages, 3 figures. Code, weights and all run metrics:
https://github.com/BoogerCheeseOnRye/mandala-gnn`

**License:** the code is MIT. Pick CC BY 4.0 for the paper text if you want it reusable;
arXiv's default licence is more restrictive but allows arXiv-only distribution.

## Honest status

This is a workshop-shaped paper, not a main-conference one: one architecture, one drawing
family, no external baselines, and absolute numbers that are not competitive with anything.
Its claim is a *controlled measurement of what a graph contributes*, and that claim is
supported by a matched control, three ablations, two drawing families, and every underlying
run in the repository. The limitations section says all of this in the paper itself, which is
better than having a reviewer say it.
