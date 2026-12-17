# Deep Belief Intelligence — behavior likelihood baseline

Previous S03.03 learned count tilt did not robustly outperform uniform. This stage isolates a different hypothesis: infer hidden hands by modeling the probability of observed actions conditional on a hypothetical hand, rather than directly predicting the hand.

## Algorithm
Reconstruct current-deal rank histories backward from each sampled current allocation, add all publicly played ranks, remove landlord bottom before auction, replay observed rank actions with authoritative legal candidates. For each other player's action multiply the probability from a conditional softmax over legal actions, including PASS and bidding. The observing player's actions cancel under an observation-only policy. A 15-feature conditional linear model is fit by action maximum likelihood. No actor policy sees the true hidden hands of others. Known synthetic teacher is an oracle-policy diagnostic, NOT an oracle for hidden cards.

Posterior proposal is the previous uniform constrained prior. Enumerate rank allocations exactly when support <=128; otherwise use 96 independent prior particles and normalized likelihood weights. Keep 10% uniform mixture and fall back to uniform when importance ESS <8. Exact refers to the modeled rank-level posterior before shrinkage, not true Bayesian inference under every opponent policy. Physical identity selection evidence and cross-player latent policy dependence are not modeled. Uniform particle proposal can miss narrow modes; no particle joint NLL is reported. Marginal Brier/MAE scored on free ranks, exact-subset NLL reported on same subset. Deal-cluster bootstrap is exploratory and conditional on trained policy.

## Pilot
Synthetic stochastic policies with known coefficients, deliberately different shift policy. Two independent run IDs, each 100 training and 12 matched + 12 shifted development deals; up to three public observations per deal. Earlier direct prediction is preserved, not replaced; no same-fixture cross-family comparison yet. No holdout, no real opponent claim, no default policy change. Completed games only; report exclusions. Teacher and learned use same feature family; success on synthetic teacher is an identification check, not external validity.

Run:
```bash
OMP_NUM_THREADS=1 python scripts/s03_deep_belief.py --output runs/deep-belief --train-games 100 --dev-games 12 --particles 96
```

## Follow-up
Learn likelihoods from diverse frozen RL policy populations, reconstruct full histories efficiently, add sequential likelihood and latent opponent identity, compare against direct posterior models on identical deals, test particle budget/ESS and mixture calibration on development, then independent holdout and actual decision-value ablation. Counterfactual integration remains gated; no model promotion.

## Optional offline sampler

Behavior posterior now exposes joint rank counts and physical hand samples. The existing offline sampler bridge accepts it with the same public-context check. No default changes. Stage-specific Brier/MAE are reported for early (more than 24 hidden cards), mid (11–24) and late (up to 10). This is a pilot; no policy-value evaluation yet. Completed-game filtering can induce selection bias. Reconstruction currently assumes the default rules unless an explicit RuleConfig is passed to History.

## Measured evidence

See [S03_DEEP_BELIEF_EVIDENCE.md](S03_DEEP_BELIEF_EVIDENCE.md) for actual controlled-pilot scores and limitations. Uniform remains the default.
