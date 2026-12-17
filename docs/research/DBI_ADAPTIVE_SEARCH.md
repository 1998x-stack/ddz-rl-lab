# DBI-05/06 — adaptive belief and information-set endgame rollout search

DBI-02/03 found pooled likelihood Brier gains primarily in late game, not early. Use pooled rather than latent as the initial search belief. Test whether prediction gains translate to actual decisions.

## Fixed protocol
- Candidate V4, opponent V2 (seen family) or V5 (unseen family), four fresh 32-episode DMC checkpoints per replicate. Same weights across all arms. Behavior likelihood fit to 90 V2/V3/V4 mixed games with 10% exploration wrapper; competition uses greedy policies, a distribution shift. Fixed call/decline auction isolates play; its intervened actions are excluded from behavior likelihood (`condition_on_auction=False`), while public bottom constraints are retained; both farmer seats use the candidate arm in farmer fixtures.
- Root search eligible only if own <=10, other seats combined <=14, 2–8 legal actions, and no immediate finish. All eligible legal actions evaluated (no silent pruning); outside budget keep baseline. Default rules only.
- Uniform search: constrained uniform posterior. Behavior search: likelihood posterior throughout eligible region. Adaptive: behavior only if other seats <=10, otherwise uniform. Exact rank enumeration <=128 support, otherwise 64 prior particles, ESS<8 fallback and 10% uniform shrinkage. This is a fixed stage heuristic, not a learned gate.
- Same sampled worlds and continuation RNG seeds for all root actions within a decision. Each simulated player receives its own redacted observation. Reasonable baseline continuation; no omniscient minimax, no full information action choice, no recursive belief search. Select best mean win return only when gain >=0.125; tie favors baseline. Censored rollout aborts decision and keeps baseline. Actual game state must not mutate. The threshold is not a confidence guarantee.
- Report role-balanced wins, paired deal-cluster bootstrap contrasts, changed decisions, fallback, rollout count, p50/p95 search latency. Different modes can induce different game histories. Uniform-vs-behavior compares whole policies, not isolated same-state causal effects.
- Two independent run IDs, 12 distinct development deals per opponent per arm, both roles. No holdout, no production weights, no strength claim until measured. Results are exploratory; bootstrap intervals are not multiplicity-adjusted.

```bash
OMP_NUM_THREADS=1 python scripts/dbi_endgame.py --output runs/endgame --run-id 33426 --policy-episodes 32 --train-games 90 --deals 12 --samples 12 --particles 64
```

Optional --checkpoint-manifest uses trusted v2..v5 paths; caller confirms seed independence. No default model change. Future work: larger independent evaluation, same-state decision test and calibration, continuation-policy ablation, budget/performance frontier, independent holdout, then distillation. True information-set tree search is separate research; never report rollout search as optimal strategy.

The first implementation accidentally conditioned on the fixed auction. Treat its measurements as preliminary only. Corrected runs explicitly omit auction action likelihood; natural-auction callers may opt in to bidding evidence. With no other-player play evidence, use the exact uniform prior rather than a noisy approximation.
