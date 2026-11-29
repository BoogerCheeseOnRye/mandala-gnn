# Ablations

2 seeds x 400 steps, drawing `drawings/star-8-mandala.png`, mean +- sd over seeds.

`val` = held-out cells, `wedge` = one 45 deg sector never trained on. The do-nothing mean-patch predictor scores val 0.0300, wedge 0.0325 MSE.

## mesh

| value | val_mse | wedge_mse | wedge_corr | params | nodes | gate |
|---|---|---|---|---|---|---|
| rings8 | 0.01670 +- 0.00375 | 0.00164 +- 0.00149 | 0.964 +- 0.032 | 405342 | 41 | 0.212 |
| none | 0.02055 +- 0.00214 | 0.02907 +- 0.00081 | 0.516 +- 0.019 | 405342 | 196 | 0.000 |

## How to read this

- `mesh=none` is the same network with every edge deleted: an MLP.
- `jitter`/`random` keep node count and degree but break the honeycomb.
- `harmonics=0` removes the angular symmetry bias, `edge_gate=False`
  removes topology adaptation, `depth=1` removes the pyramid.
