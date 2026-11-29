# The cockpit

The recorded clip on the project page is this panel; Pages cannot run it.

```bash
./run.sh            # start if needed, then open localhost:8000
./run.sh status
./run.sh stop
```

`run.sh` is on PATH as `mandala-gnn` and installed as a Linux app
(`~/.local/share/applications/mandala-gnn.desktop`), so it opens from the app
drawer without a terminal.

## Cold start

The page answers in about a second, before torch or a checkpoint is in memory:
the drawing, mesh and metrics are served from `demo.json` next to the weights.
The **launch the model** button imports torch, builds the network and loads
`model.pt` (about 4.5 s cold on the phone this was built on, 0.3 s of it the
weights), then runs the held-out-wedge demo. `tools/dump_demo_state.py`
regenerates the cache after retraining.

## Layout

One fixed, no-scroll cockpit in landscape: topology | chat | live rail. Portrait
phones get a stacked, scrollable fallback, and a fullscreen button tries to lock
orientation there. The **Paper** and **Data** buttons open full-screen sheets
instead of stretching the live view.

## Chat

Chat is the only control surface: say anything and it runs one real forward pass.
`hide sector 4`, `held-out wedge`, `hide 24 random cells`, `clear`, `results` and
`heads` are understood; any other sentence is deterministically mapped to a
sector, masked and reconstructed, and the reply reports what it masked and the
measured r / MSE / latency. A tap on the drawing masks the cells under the finger.
Every gate, hop count, latency and predicted patch on the canvas comes from that
pass, not a recording.

The right rail shows the four attention heads: each meter is that head's share of
the attention routed in the pass just run. (The edge gate is a function of edge
geometry, so it does not change between passes; the attention does.) The canvas
colours each edge by the head carrying the most attention over it, a halo wave
follows the BFS hop distance from visible cells, and head-coloured pulses travel
along the strongest edges.

One caveat worth knowing when reading the rail: a "share" from summing attention
is always 25 %, because the softmax normalises per destination. The number shown
is the per-edge distribution averaged over heads, which is why it moves.

## Endpoints

`GET /api/state`, `POST /api/load`, `POST /api/redraw` (returns `gates`,
`headEdge`, `heads`, `hop`, `top`, `nodeErr`, and composite/prediction PNGs),
`GET /recon.png`. The page is plain HTML/CSS/JS with no build step; files in
`web/`, `docs/index.html` is the separate static project page.
