#!/usr/bin/env bash
# Regenerate the headline table: the graph's worth scales with the size of the hole.
#
#   held-out sector | with the graph        | same nodes, no edges
#   1/8             | 0.9871 +- 0.0007     | 0.5378 +- 0.0006
#   1/2             | 0.9444               | 0.1138 +- 0.006
#
# 12 runs at 1600 steps. One run is ~50-100 s on 2 threads, so budget ~20 min; run it in
# the background and read runs/headline/ when it is done. Results land in runs/headline-*.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
DRAW=${DRAW:-drawings/hex-tessellation.jpg}
STEPS=${STEPS:-1600}
THREADS=${THREADS:-2}

run() {  # run <tag> <n_seeds> <extra flags...>
  local tag=$1 seeds=$2; shift 2
  for s in $(seq 0 $((seeds - 1))); do
    echo "== $tag seed $s"
    $PY -m mandalanet.train --drawing "$DRAW" --mesh hex "$@" \
        --steps "$STEPS" --dim 64 --threads "$THREADS" --seed "$s" \
        --out "runs/headline-$tag-s$s" >/dev/null
  done
}

run sec8      3
run sec8-drop 2 --drop-edges
run sec2      2 --n-sectors 2
run sec2-drop 2 --n-sectors 2 --drop-edges

$PY - <<'PY'
import glob, json, statistics as st
print()
print("%-22s %6s %10s %10s" % ("arm", "seeds", "held-out", "sd"))
for tag, label in (("sec8", "1/8 held out, graph"),
                   ("sec8-drop", "1/8, same nodes, no edges"),
                   ("sec2", "1/2 held out, graph"),
                   ("sec2-drop", "1/2, same nodes, no edges")):
    rows = [json.load(open(f))["metrics"] for f in
            sorted(glob.glob(f"runs/headline-{tag}-s*/metrics.json"))]
    if not rows:
        print("%-22s %s" % (label, "missing"))
        continue
    w = [r["wedge_corr"] for r in rows]
    print("%-22s %6d %10.4f %10.4f" % (label, len(w), st.mean(w),
                                       st.pstdev(w) if len(w) > 1 else 0.0))
PY
