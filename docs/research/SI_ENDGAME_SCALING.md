# SI-01/02/03 — Fixed endgame benchmark, search budget scaling and continuation ablation

Prior corrected DBI pilot (49985665751) passed both jobs: V4 baseline 41/96, uniform search 55/96, behavior and adaptive 54/96 each. Small exploratory evidence only.

## Benchmark
One first eligible candidate-team decision per independent deal, alternating candidate side; fixed auction, V4 versus V5 frozen pilot weights. All fixtures replayable by offline seed/action-prefix and checked state digest. Seed and cross-seat truth are offline metadata, not search inputs. Public tags: avoidable exact structure gap relative to another legal PLAY, baseline PASS, teammate lead, urgent enemy, certified finish witness, baseline misses witness. These are overlapping signals, not expert error labels. A certificate requires a legal initial play that is unbeatable against the pooled unseen-card superset followed by a complete residual partition with at most one uncertified group. Missing witness is unknown; no claim of complete win detection. First eligible selection may underrepresent other tactical situations; report exclusions.

## Matched experiment
Uniform constrained posterior only (DBI found no additional reliable behavioral-posterior win gain). Search every legal candidate using nested 8/16/32/64 sample prefixes; support 128/256 via CLI. Identical sampled worlds and RNG streams across continuation arms. Reasonable vs frozen V4 continuation; independent 96-world V5 continuation reference (never used for action selection). Reference scores are noisy policy-conditional values, not optimal values or whole-game win rates. Reference regret is max estimated reference score minus selected score, which has winner's-curse bias. Paired gains vs baseline and between arms, one deal per fixture, descriptive bootstrap. Report cumulative CPU latency, candidate rollout cost, decision change, certificate hits. No wall-clock deadline or production deployment. Two independent training runs, each 18 attempted development deals; 32-episode policies are weak pilots. No holdout. Benchmark artifact includes synthetic offline replay prefixes only.

```bash
OMP_NUM_THREADS=1 python scripts/si_search_scaling.py --output runs/si --run-id 33626 --deals 18 --budgets 8 16 32 64 --reference-samples 96
```

Next: larger full-game scaling/continuation ablation, stronger checkpoints, independent reference policies, larger stratified fixtures and independent holdout before promotion. Distinguish sampled root search from genuine information-set tree search.

## Independent whole-game pilot

An additional eight development deals per replicate (offset 300000, distinct from fixed-state offset 200000), both roles vs V5, compare original V4, Reasonable continuation at smallest/largest budget and V4 continuation at smallest/largest budget. Uniform search only; base and opponent weights fixed across arms, fixed auction. All matches must finish; paired deal-cluster intervals. This is exploratory actual win rate, not the fixed-state reference score. Set --match-deals 0 to skip. No holdout.

## Targeted stress corpus

The first eligible fixture per deal can be sparse and miss rare tactical categories. A separate 120-deal Reasonable-policy cohort retains all eligible positions, then selects up to 30 distinct-deal examples per tag, taking the last position for a given deal/tag. Union deduplication and replay digest validation. Overlapping tags and correlated positions are intentional; this is a regression corpus, not a representative sample or new statistical cohort. No hidden truth is used to tag actions. Do not mix its counts with the independent scaling sample.
