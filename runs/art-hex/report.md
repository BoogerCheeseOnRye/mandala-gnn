# Ablations

2 seeds x 400 steps, drawing `drawings/hex-lattice.png`, mean +- sd over seeds.

`val` = held-out cells, `wedge` = one 45 deg sector never trained on. The do-nothing mean-patch predictor scores val 0.0344, wedge 0.0370 MSE.

## mesh

| value | val_mse | wedge_mse | wedge_corr | params | nodes | gate |
|---|---|---|---|---|---|---|
| hex | 0.03339 +- 0.00154 | 0.02668 +- 0.00247 | 0.538 +- 0.064 | 405342 | 203 | 0.206 |
| rewired | 0.03467 +- 0.00153 | 0.02398 +- 0.00339 | 0.603 +- 0.070 | 405342 | 203 | 0.183 |
| none | 0.03277 +- 0.00167 | 0.03470 +- 0.00073 | 0.178 +- 0.053 | 405342 | 196 | 0.000 |

## How to read this

- `mesh=none` is the same network with every edge deleted: an MLP.
- `jitter`/`random` keep node count and degree but break the honeycomb.
- `harmonics=0` removes the angular symmetry bias, `edge_gate=False`
  removes topology adaptation, `depth=1` removes the pyramid.
