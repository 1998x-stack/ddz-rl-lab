# S02 initial evidence — 2026-12-17

These are actual GitHub Actions results, not a model release gate.

- S01 all four CI jobs passed: https://github.com/1998x-stack/ddz-rl-lab/actions/runs/49957235223
- Initial S02 solver and learning pilot: https://github.com/1998x-stack/ddz-rl-lab/actions/runs/49958869946
- Pinned DouZero parity survey: https://github.com/1998x-stack/ddz-rl-lab/actions/runs/49958992094

## Solver
2,000 synthetic hands, 100 per size 1–20, state budget 2,000. Both solvers completed all 2,000 and agreed. Aggregate paired wall times 6.671s legacy vs 0.931s packed. At size 20, median 17.603ms vs 1.492ms. Initial ordering alternated by global case index, so order was confounded with hand size, and core rule cache was shared. Corrected benchmark clears the rule cache and balances order within each size; do not treat initial speedup as actor throughput.

## Learning
Three run IDs (82026, 82027, 82028); independent V2/V3 training for 8 and 32 episodes each, 10 paired development deals per run, random opponent. Mean paired delta 0 at each budget; individual deltas all 0, intervals [0,0], [-.2,.2], [-.15,.15] in both budgets. Degenerate bootstrap interval in tiny sample is not proof of equivalence. No demonstrated strength improvement; no holdout was used.

## DouZero
Pinned upstream revision 718a5c920bf3361e34178a38f3b80458e176b351. 20 completed synthetic reasonable-policy games, 620 play decisions; 619 parity passes and 1 mismatch, 1 affected game. Strict cross-engine competition is blocked pending rule harmonization. No external weights or competitive score used.

## Next gates
Cold-cache corrected benchmark, audit actual pilot checkpoints, then 1k/10k/100k training on at least three independent seeds, frozen stronger opponents, untouched holdout. Do not promote V3 on pilot results.
