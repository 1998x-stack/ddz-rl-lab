# S01.06–S01.08: Hand benchmark, diagnosis and hand-aware DMC

Hypothesis: explicit structural information improves learning beyond V2's hand-shape features. Retain identical V2 inference rules and training targets for V3-hand; the only planned experimental factor is the added representation (network input parameter counts also change).

## 06 Benchmark
`ddz-hand-benchmark --cases 2000 --max-states 20000 --output runs/hand-benchmark.json`
creates stratified synthetic hands of 1..20 cards and six golden cases, exact coverage and per-size timing. It does not guarantee 2,000 solved hands. Run on research hardware; CI executes a tiny sample. Existing S01 oracle checks independent unpruned recursion on small hands.

## 07 Diagnosis
`python scripts/batch_arena_audit.py --games 100 --output runs/s01-selfplay`
then `ddz-hand-audit --replay-dir runs/s01-selfplay/replays --output runs/s01-audit.json`.
Requires trusted active registered weights, or use existing completed replays. Replay verification precedes labels; actual legal alternatives only. Report per-role coverage, chosen structural loss, avoidable loss relative to legal alternatives, affected games and existing tactical flags. These are NOT counterfactual win probabilities. Truncated/incomplete, duplicate-seed and mixed model/rule/bidding cohorts are rejected; reports are private. One state budget is shared by every candidate comparison; incomplete comparisons are excluded from exact counts. No expert labels generated.

## 08 V3-hand
`ddz-train train --model-schema ddz-candidate-mlp-v3-hand --eval-opponent reasonable --episodes 100 --output runs/hand-v3`.
Adds two state and four action features to V2: partition size, exactness, remaining partition size, exactness, exact structural loss and known indicator. For hands <=10 cards use exact solver; for larger hands deterministic greedy legal decomposition upper bound. Unknown loss explicitly masked; no invented exact values. Default house rules only for learned features, no new rule variants. Same DMC targets and V2 action-selection branches, no hard structural penalty. Bidding features zero. Fingerprint includes hand code. Legacy V2 feedback vectors not compatible with V3.

Run matched experiments:
`python scripts/s01_ablation.py --output runs/ablation-62026 --run-id 62026 --episodes 1000 --deals 100 --workers 2`.
Use at least 3 independent run IDs before drawing conclusions. Match training episodes and update settings; compare elapsed and sample counts as costs, not equal-FLOP claims. Pass --opponent trusted frozen checkpoint for stronger testing, --holdout only after freezing experimental protocol. Fixed bidding isolates play. One run cannot establish stability. No promotion without independent evidence.
