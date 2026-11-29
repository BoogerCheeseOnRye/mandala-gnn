#!/usr/bin/env bash
# Every number in README.md / docs/results.md, in the order it was measured.
#
#   bash scripts/reproduce.sh            # everything (about 25 min on 2 cores)
#   bash scripts/reproduce.sh quick      # the smoke-sized subset (about 2 min)
#
# Runs write into runs/<name>/ with metrics.json, recon.png and model.pt, which
# is what the docs quote. Nothing here is required to read the repo.
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")/.."
PY="${PY:-.venv/bin/python}"
QUICK="${1:-}"

run() { echo "+ $*"; "$@"; }

if [ ! -x "$PY" ]; then
  echo "no $PY; python -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

# --- 1. the three published geometries, single seed, with recon images ------
for spec in "hex drawings/hex-tessellation.jpg runs/main-hex" \
            "rings drawings/star-mandala.jpg runs/main-rings" \
            "chart drawings/hub-chart.jpg runs/main-chart"; do
  set -- $spec
  run "$PY" -m mandalanet.train --mesh "$1" --drawing "$2" --steps 400 \
      --seed 0 --out "$3"
done

# --- 2. the second drawing set (2 seeds each) ------------------------------
for spec in "hex drawings/hex-lattice.png runs/art-hex" \
            "rings8 drawings/star-8-mandala.png runs/art-star8" \
            "chart drawings/diamond-mandala.png runs/art-diamond"; do
  set -- $spec
  run "$PY" -m mandalanet.ablate --axis mesh --only "$1" --drawing "$2" \
      --steps 400 --seeds 2 --workers 2 --out "$3"
done

# --- 3. topology controls: rewired and none -------------------------------
run "$PY" -m mandalanet.ablate --axis mesh --only hex rewired none \
    --drawing drawings/hex-tessellation.jpg --steps 400 --seeds 2 \
    --workers 2 --out runs/mesh-controls

# --- 4. the circuit loop ---------------------------------------------------
run "$PY" -m mandalanet.ablate --axis loop --only 1 2 3 \
    --drawing drawings/hex-tessellation.jpg --steps 400 --seeds 2 \
    --workers 2 --out runs/loop-hex
for L in 1 2 3; do
  run "$PY" -m mandalanet.train --mesh chart --drawing drawings/diamond-mandala.png \
      --steps 400 --loop "$L" --seed 0 --out "runs/loop-diamond/loop${L}-s0"
done

# --- 5. the 3D lattices (the negative result) ------------------------------
for m in hex hex3d shells shells_rewired shells_sym; do
  for s in 0 1; do
    run "$PY" -m mandalanet.train --mesh "$m" \
        --drawing drawings/hex-tessellation.jpg --steps 400 --seed "$s" \
        --out "runs/shells-hex/${m}-s${s}"
  done
done

if [ "$QUICK" = "quick" ]; then
  echo "quick subset done (steps 1 and the smoke suite)"
  run "$PY" tests/smoke.py
  exit 0
fi

# --- 6. the film (needs ffmpeg + the three OFL fonts) ---------------------
# See docs/circuit-video.md; the bed is muxed from the promo in a second pass.
if [ -f /tmp/bed.wav ]; then
  run "$PY" tools/circuit_video.py --out runs/circuit-explode.mp4 --fps 60
else
  echo "skip film: no /tmp/bed.wav (docs/circuit-video.md, 'Audio')"
fi

run "$PY" tools/check_pages.py
echo "done"
