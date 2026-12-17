# S03.03 initial evidence — 2026-12-17

Research CI: https://github.com/1998x-stack/ddz-rl-lab/actions/runs/49967680503
Independent run IDs 33026/33027; 100 training games each, five epochs, 30 in-mixture development games and 30 reasonable-policy shift games each. All games completed. Training observations 4577/4770; development 1518/1446; shift 982/967. Observations within a deal are correlated.

## Observation-weighted joint negative log likelihood (lower is better)
| Run | Evaluation | Uniform | State-only | History |
|---|---|---:|---:|---:|
| 33026 | Development | 5.9914 | 5.9509 | 6.0346 |
| 33027 | Development | 6.5343 | 6.8394 | 6.9689 |
| 33026 | Policy shift | 6.9976 | 6.9919 | 7.0696 |
| 33027 | Policy shift | 6.9681 | 6.8941 | 7.0158 |

## Deal-weighted paired history minus uniform NLL
| Run | Evaluation | Delta | 95% bootstrap interval |
|---|---|---:|---|
| 33026 | Development | -0.0439 | [-0.2906, 0.2268] |
| 33027 | Development | +0.2992 | [0.0134, 0.6030] |
| 33026 | Policy shift | +0.1137 | [-0.2246, 0.5064] |
| 33027 | Policy shift | +0.0332 | [-0.2448, 0.3036] |

Positive differences favor uniform. History is worse than state-only in point estimate on both splits for both runs. One development interval excludes zero in the unfavorable direction; exploratory intervals are not adjusted for multiple comparisons and conditional on each checkpoint. No robust prediction improvement. No holdout accessed, no competitive strength measured. Preserve uniform as default; history predictor and counterfactual integration remain opt-in.

## Next research gates
Increase independent deal count rather than only collecting additional correlated decisions. Evaluate stronger opponent policies and mixed policy populations, use deal-balanced loss and prior shrinkage candidates in a predeclared ablation, report probability calibration by role and game phase, then independently confirm any gain on untouched holdout. Only afterward evaluate the decision value of posterior sampling against uniform. Do not promote this neural belief on the current pilot.
