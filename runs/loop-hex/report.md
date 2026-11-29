# Ablations

2 seeds x 400 steps, drawing `drawings/hex-tessellation.jpg`, mean +- sd over seeds.

`val` = held-out cells, `wedge` = one 45 deg sector never trained on. The do-nothing mean-patch predictor scores val 0.0890, wedge 0.0148 MSE.

## loop

| value | val_mse | wedge_mse | wedge_corr | params | nodes | gate |
|---|---|---|---|---|---|---|
| 1 | 0.00184 +- 0.00005 | 0.00281 +- 0.00015 | 0.896 +- 0.010 | 405342 | 203 | 0.284 |
| 2 | 0.00255 +- 0.00060 | 0.00182 +- 0.00025 | 0.936 +- 0.016 | 405342 | 203 | 0.269 |
| 3 | 0.00216 +- 0.00126 | 0.00184 +- 0.00011 | 0.931 +- 0.004 | 405342 | 203 | 0.252 |

## How to read this

- `mesh=none` is the same network with every edge deleted: an MLP.
- `jitter`/`random` keep node count and degree but break the honeycomb.
- `harmonics=0` removes the angular symmetry bias, `edge_gate=False`
  removes topology adaptation, `depth=1` removes the pyramid.
