# The circuit film: an exploded forward pass

`docs/img/circuit-explode.mp4` — 23.9 s, 1920x1080, **60 fps**, 7.0 MB, H.264
High with a stereo AAC bed. `tools/circuit_video.py` writes `runs/circuit-explode.mp4`;
`tools/build_pages.sh` stages that copy into `docs/img/`, the same way it stages
`recon.png`, so the page and the encode cannot drift apart.

The film is not an animation *of* the model. It is the model, drawn: each act
loads that geometry's checkpoint, runs one forward pass with the held-out wedge
masked, and renders what the pass did. Every edge, colour, node count, gate and
metric on screen is read from that pass or from the run's `metrics.json`.

## The exploded stack

The first cut walked the pyramid one level at a time. This one keeps all three
levels on screen together, so a single frame shows the whole circuit:

| plate | on screen | built by | typical hex size |
|---|---|---|---|
| L0 | front, 560 px | the drawing's mesh | 203 cells, 2092 directed edges |
| L1 | raised and back, 330 px | `pool_graph(cell=0.25)` | 64 cells, 458 edges |
| L2 | further and smaller, 190 px | `pool_graph(cell=0.5)` | 16 cells, 84 edges |

Each plate is normalised by its own extent, so every level fills its plate no
matter how hard pooling shrank it. Thin teal **struts** run from every cell to
the coarse cell it feeds (`assign` from `pool_graph`, the same map the model
uses), which is what makes the explosion read as one stack rather than three
graphs. Each plate names itself (`L0 203 cells`), and a dotted gold axis links
the three centres.

Because the plates are separate, attention can be shown on **all levels at the
same moment**: `level_alphas` gives per-level, per-head attention, so L0, L1 and
L2 light up together, edge colour = the head carrying it, brightness = that
edge's weight relative to the strongest edge on its own level.

## Beat sheet (24 s, 60 fps)

| time | beat |
|---|---|
| 0.0–2.2 | title: *The circuit loop — every layer, on screen at once* |
| 2.2–7.4 | honeycomb: plates assemble, attention on all levels, pooling struts, the gated climb, the patch head |
| 7.4–12.6 | 12 spokes x 5 rings: same five beats |
| 12.6–17.8 | hub + 4 arms: same five beats |
| 17.8–21.6 | the loop: one checkpoint run three times, error inside the wedge on one shared scale |
| 21.6–23.9 | end card: 405,342 parameters, wedge r per geometry |

Inside each 5.2 s act the beats are continuous, not cut: assemble (0–20%),
attention on every level (20–44%), pooling (44–60%), the gated climb (60–78%),
the patch head (78–100%). Motion is derived from the frame index, so nothing is
keyframed by hand.

## The loop act, and what it may and may not claim

Three tiles, one checkpoint (`runs/loop-hex/loop3-s0`), three passes through the
same weights. The tiles show |prediction − target| inside the held-out wedge on
**one scale across all three**, which is why they are directly comparable:

| pass | wedge r | peak error in the wedge |
|---|---|---|
| 1 | 0.701 | 0.373 |
| 2 | 0.885 | 0.299 |
| 3 | 0.930 | 0.237 |

That head was trained with three passes, so this shows the circuit refining its
own answer — not what a one-pass model would do. The separate claim, from fresh
training runs, is the caption underneath: loop 1 → 0.896, loop 2 → 0.936, loop 3
→ 0.931 (two seeds, 400 steps, honeycomb), with the note that the 25-cell
diamond is already at 0.99 and looping has nothing to win there. Numbers and the
caveats: [results.md](results.md).

## Audio

The bed is the promo's own track, so the two pieces share an ear. It is a 15 s
track stretched to this cut's length rather than looped:

```
ffmpeg -i docs/img/mandala-gnn-promo.mp4 -vn -ac 2 -ar 48000 /tmp/promo.wav
ffmpeg -i /tmp/promo.wav \
  -filter:a "atempo=0.625,afade=t=in:st=0:d=0.8,afade=t=out:st=22.4:d=1.6" \
  -t 24 /tmp/bed.wav
ffmpeg -i runs/circuit-explode.mp4 -i /tmp/bed.wav \
  -c:v copy -c:a aac -b:a 192k -shortest -movflags +faststart out.mp4
```

`atempo=0.625` = 15/24, one stage (0.5–2.0 is safe). Measured on the muxed file:
mean −16.7 dB, peak −1.5 dB. The film itself is silent until the bed is muxed,
so a re-render never touches the audio.

## Rendering

```bash
python tools/circuit_video.py --out runs/circuit-explode.mp4        # full cut
python tools/circuit_video.py --only loop --out /tmp/loop.mp4       # one segment
python tools/circuit_video.py --preview 4.0,9.6,20.4                # PNGs, no encode
python tools/circuit_video.py --frames 240 --out /tmp/probe.mp4     # smoke test
```

`--only <segment>` exists because a 1,440-frame render takes ~3.5 min on two
cores and a single act is 20 s of it; the loop act in the shipped cut was
re-shot this way and spliced back with the concat demuxer (all segments encode
with the same settings, so `-c copy` concatenates cleanly).

Fonts are not bundled. Pass `--font-dir` (or `MANDALA_FONTS`) with Archivo Black,
Inter and Space Mono; without them Pillow's default face is used. The bloom is
accumulated at quarter resolution and blurred once per frame, which is what
keeps 1,440 frames affordable.

## Known limits

- 23.9 s, not 24.0: the end card lost 0.06 s to the audio `-shortest`.
- No captions or subtitle track; the rail carries the numbers on screen instead.
- The loop act's error scale is normalised per film (`max` over the three
  passes), so it compares passes within this film, not across films.
- Opacity and width encode attention weight, which is honest at a glance but
  not quantitative; the rail's r/MSE and the edge counts are.
