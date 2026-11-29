# Contributing

This repo is a measurement log with code attached. The rule for a change is
that a number moves or a claim gets weaker, and both are fine outcomes.

## What a change needs

1. **A run behind it.** Numbers come from `runs/*/metrics.json`, written by
   `mandalanet/train.py` or `mandalanet/ablate.py`. Nothing is quoted from
   memory, including in the README.
2. **A control.** The interesting comparisons here are `hex` vs `rewired` vs
   `none`, `gate` on vs off, and two seeds rather than one. A single run is an
   anecdote; say so if that is all there is.
3. **The negative result, kept.** If an idea lost, it goes in `ROADMAP.md` or
   `docs/results.md` with its numbers. The rules in `ROADMAP.md` came from
   results that failed; deleting them is how the same work gets redone.
4. **A smoke test** if the change touches the forward pass:
   `python tests/smoke.py` has to stay green.

## Style

* `mandalanet/` is torch-only on purpose. `torch_geometric` is an optional
  extra, never a dependency of the critical path.
* `runs/` holds small artefacts (metrics, `recon.png`, `model.pt`); nothing
  larger than a few MB, and no videos (`runs/**/*.mp4` is ignored — the
  published copies live in `docs/img/`).
* Docs date their sections. `2026-11-29` in a heading means the numbers under
  it were measured that day.

## Reproducing

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # CPU wheels are enough
python tests/smoke.py
bash scripts/reproduce.sh                # the runs behind the published tables
```

The video needs ffmpeg and three OFL fonts; see `docs/circuit-video.md`.
