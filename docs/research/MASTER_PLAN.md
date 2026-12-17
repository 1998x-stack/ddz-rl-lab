# DDZ RL Lab 2.0 — Scientific research master plan

Goal: improve play intelligence (hand structure, planning, tactics, inference, cooperation, bidding) via scalable self-play, automatic diagnosis and controlled experiments. Training-first; optional search and mathematical features are candidates, not unconditional rules.

| Stage | Work | Evidence |
|---|---|---|
| S01 | Baseline, contracts, exact hand analysis | CI, seed isolation, golden and unpruned crosschecks |
| S02 | Hand benchmark and failure diagnosis | Stratified cases, candidate comparisons, uncertainty |
| S03 | Scalable DMC and hand-aware features | Equal-budget ablations versus legacy and heuristics |
| S04 | History encoders and replay sampling | Independent training replicates |
| S05 | Actor-critic, bidding and cooperation | Paired external opponent tests |
| S06 | Belief, privileged training, search/distillation | Information-safe execution and cost/strength tradeoffs |

Preserve core, ENV, registry, experiment runner and web; selectively refactor models/training/quality. Begin with CPU tests, single-GPU training after correctness; multi-GPU only after profiling. External DouZero adapters must match rules and action semantics before comparisons. No competitive result is claimed by S01.
