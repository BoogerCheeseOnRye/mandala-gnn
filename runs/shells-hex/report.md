# Ablations

2 seeds x 400 steps, drawing `drawings/hex-tessellation.jpg`, mean +- sd over seeds.

`val` = held-out cells, `wedge` = one 45 deg sector never trained on. The do-nothing mean-patch predictor scores val 0.0890, wedge 0.0148 MSE.

## mesh

| value | val_mse | wedge_mse | wedge_corr | params | nodes | gate |
|---|---|---|---|---|---|---|
| hex | 0.00189 +- 0.00020 | 0.00228 +- 0.00054 | 0.921 +- 0.010 | 405342 | 203 | 0.274 |

## How to read this

- `mesh=none` is the same network with every edge deleted: an MLP.
- `jitter`/`random` keep node count and degree but break the honeycomb.
- `harmonics=0` removes the angular symmetry bias, `edge_gate=False`
  removes topology adaptation, `depth=1` removes the pyramid.
