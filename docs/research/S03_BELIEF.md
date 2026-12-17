# S03.03 — Belief Intelligence

## Research question
Can public behavior predict hidden cards better than a uniform allocation conditional on the exact card inventory? This is a supervised belief experiment, not a stronger play claim.

## Contract
Play phase only. Inference receives a PlayerObservation with full uninterrupted public history (only current-deal events enter features). Reconstruct physical played cards and unplayed public bottom, reserve remaining bottom cards to landlord, then allocate free cards between relative next/previous seats subject to rank counts and exact hand sizes. Never use true opponent hands, game seed or future events as input. Simulator truth is an offline label only. Reject missing public history rather than silently using a mismatched posterior.

## Distribution
Let f_r be free cards of rank r, x_r the count assigned to next seat and m its free hand size. p(x|o) is proportional to product binomial(f_r,x_r) exp(theta_r x_r), constrained by sum x=m. Zero theta recovers uniform physical allocation. Polynomial dynamic programming computes exact normalized rank-count marginals and joint samples. Sample physical identities uniformly within each rank, preserving reserved bottom. This is an exponential-tilt family, not an unrestricted Bayesian posterior; interactions across ranks beyond the fixed total are not modeled.

## Controls
Uniform prior, state-only MLP (public inventory/roles), history MLP (additional per-seat bids, play pattern frequencies, pass-on-rival rank/type and teammate pass totals). PASS is soft evidence, not proof of absence. Random/hand-dependent synthetic informed bidder and reasonable play form training mixture. Separate development seeds and an out-of-policy reasonable-bid probe. Informed bidding is a synthetic hypothesis generator, not an expert strategy. Fixed final epoch. Incomplete games are excluded and counts reported; this can induce completion-selection bias. Compare joint NLL, rank-count Brier, count MAE, presence calibration, role/policy breakdown and paired deal-cluster bootstrap. No holdout or promotion. Two run IDs in CI; more training and behavior diversity needed before drawing a robust conclusion.

## Reproduce
```bash
OMP_NUM_THREADS=1 python scripts/s03_belief_train.py --output runs/belief --train-games 100 --dev-games 30 --epochs 5
```

The optional learner supports CPU/CUDA, checkpoints load with weights_only. No changes to current model schema or reward; `ddz_belief.sampler.prepare_sampler` and optional `belief_predictor` in `ddz_quality.counterfactual.compare` now support a verified offline belief-conditioned rollout; existing uniform default unchanged. Learned sampling changes the assumed posterior, not an objective oracle. S03.04 still needs independent preference validation, provenance and learning experiments. Full history must be available; existing actor's truncated 16-event observations are insufficient for this contract.

## Initial measured evidence

See [S03_BELIEF_EVIDENCE.md](S03_BELIEF_EVIDENCE.md). The history model did not consistently improve joint NLL; retain the uniform prior as the default and do not promote.
