# S02: Deep Hand Intelligence & Competitive Learning

## Evidence gates
- S02.01 packed-state solver: reuse root legal moves, exact bitwise feasibility, rare-anchor search. Keep old solver as control. Run 2,000 matched synthetic cases; report both exact coverage and paired timing, never count budget failures as correct solutions.
- S02.02 top-k canonical free-lead partitions, bombs and high singles descriptors. Exact ranking by number of groups, deterministic tie order. Not an optimal play order or a probability of control. Budget exhaustion fails explicitly.
- S02.03 counterfactual paired rollout: sample unseen physical cards subject to public played/bottom and seat sizes; keep actor observation unchanged. Uniform conditional on card constraints only, NOT behavior-conditioned posterior. Reasonable policy is the default continuation; same sampled world and per-seat RNG for both actions. Conservative paired Hoeffding interval, suppress estimate if any pair censored.
- S02.04 run multiple independent IDs and training budgets, retain V2/V3 controls, report development results and between-seed variation. No holdout tuning, no automatic promotion.
- S02.05 DouZero strict rank mapping and full-history InfoSet adapter. Upstream reviewed commit 718a5c920bf3361e34178a38f3b80458e176b351 (https://github.com/kwai/DouZero). Fixed auction isolates play, both roles paired. Refuse ambiguous rank-multiset interpretations and any legal-set mismatch, no silent intersection. Official rules may differ (e.g. double-joker attachments); blocked runs have no score. Upstream revision is caller-declared, not runtime attested. Only locally trusted checkpoints; upstream DeepAgent loader is not safe for untrusted pickle files. Actual parity and model performance need installed upstream and weights.
- S02.06 failure bank: verified replay prefix, observable-case deduplication, source hashes, model/rule provenance, fixed structural alternative before rollouts, familywise Bonferroni interval. Private review data, never automatically train on held-out cases or treat rollout advantage as ground truth.

## Commands
```bash
mkdir -p runs
python -m ddz_hand.solver_benchmark --cases 2000 --max-states 2000 --output runs/s02-solvers.json
python scripts/s02_failure_bank.py --replay-dir runs/s01-selfplay/replays --output runs/s02-failures.json
OMP_NUM_THREADS=1 python scripts/s02_learning_curve.py --output runs/s02-curve --run-ids 82026 82027 82028 --budgets 1000 10000 100000 --deals 200 --workers 4 --device cuda
```

For CPU pilot use --device cpu --budgets 8 32 --deals 10 --hidden 16. Compare training times as well as games. For external evaluation install the reviewed DouZero checkout in an isolated environment and run scripts/s02_douzero.py --help. Report all parity failures; do not promote models on development data.

## Research CI

S02 Research Pilot runs the 2,000-case matched solver benchmark (2,000-state cap), a 3-run-ID CPU pilot at 8/32 training episodes, and a 20-game weight-free DouZero rule parity survey against the pinned upstream checkout. Reports are uploaded as workflow artifacts. The survey reports mismatches rather than excluding them; a strict competitive run still refuses any mismatch.

## Pilot model audits

The research workflow now also audits 5 play-only self-play games for each of two actual 32-episode pilot checkpoints on a separate development seed namespace, including up to five paired counterfactual cases per model. Historical production weights remain external. Fixed bidding is explicitly used to isolate play. Only aggregate summaries are published as CI artifacts.

## Scope
Packed solver and top-k remain offline research modules; V3 feature schema and model behavior intentionally unchanged. No large training or competitive claims based on implementation alone. A future stage should introduce action-conditioned belief models, efficient exact solving in actor paths, control-aware plan valuation and independent confirmation.
