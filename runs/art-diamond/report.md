# Ablations

2 seeds x 400 steps, drawing `drawings/diamond-mandala.png`, mean +- sd over seeds.

`val` = held-out cells, `wedge` = one 45 deg sector never trained on. The do-nothing mean-patch predictor scores val 0.0643, wedge 0.0478 MSE.

## mesh

| value | val_mse | wedge_mse | wedge_corr | params | nodes | gate |
|---|---|---|---|---|---|---|
| chart | 0.03077 +- 0.01935 | 0.00032 +- 0.00007 | 0.993 +- 0.002 | 405342 | 25 | 0.271 |
| none | 0.03195 +- 0.00298 | 0.02786 +- 0.00120 | 0.656 +- 0.004 | 405342 | 196 | 0.000 |

## How to read this

- `mesh=none` is the same network with every edge deleted: an MLP.
- `jitter`/`random` keep node count and degree but break the honeycomb.
- `harmonics=0` removes the angular symmetry bias, `edge_gate=False`
  removes topology adaptation, `depth=1` removes the pyramid.
