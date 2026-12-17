# Deep Belief initial evidence — 2026-12-17

Actual pilot: https://github.com/1998x-stack/ddz-rl-lab/actions/runs/49968711332
Two independent run IDs 33126 and 33127. All 200 training and 48 evaluation games complete. 5,448 / 5,328 training decisions, 35 / 35 matched-policy evaluation observations and 36 / 35 shifted-policy observations. Eight epochs. 96 prior particles, exact support threshold 128, uniform shrinkage 0.1, ESS < 8 fallback.

## Free-rank count Brier (lower is better)
| Run | Evaluation | Uniform | Learned | Known synthetic policy |
|---|---|---:|---:|---:|
| 33126 | Matched | .538196 | .477742 | .481156 |
| 33127 | Matched | .512963 | .457720 | .466109 |
| 33126 | Shift | .553345 | .504324 | .497694 |
| 33127 | Shift | .552898 | .520021 | .515373 |

## Deal-weighted paired learned minus uniform Brier
| Run | Evaluation | Delta | Exploratory 95% bootstrap interval |
|---|---|---:|---|
| 33126 | Matched | -.058645 | [-.084257,-.031982] |
| 33127 | Matched | -.053471 | [-.093703,-.016943] |
| 33126 | Shift | -.049021 | [-.083794,-.014955] |
| 33127 | Shift | -.032099 | [-.067786,+.000131] |

12 independent evaluation seeds per row; intervals conditional on checkpoints, not adjusted for multiplicity. Exact-support subset: 45 observations; learned exact-subset NLL 2.6143/2.0614/2.8936/2.8135 vs uniform 3.7137/3.0994/3.6668/3.7616 respectively. 96 particle-mode observations; learned mean ESS 59.65–66.25, two uniform fallbacks. Training action NLL fell .9705 to .8721 and .9673 to .8761. Known-policy diagnostic is not an oracle for hands. Finite particles, shrinkage and noise can make learned scores better than known-policy estimates; this does not mean the learner knows the true policy better.

## Limits and decision
Positive controlled evidence only: same feature family synthetic generator, tiny dev cohorts, two trained seeds, default rank abstraction, no real frozen RL opponent, no same-fixture comparison with the direct posterior learner, no holdout, no decision-value or competitive evaluation. Do not promote. Next gate: diverse frozen-policy populations, matched direct posterior control, larger independent deal cohorts, policy-shift tests, predeclared calibration/ESS ablation, then untouched holdout and actual decision-value experiments.
