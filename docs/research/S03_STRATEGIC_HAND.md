# S03.01–02: exact and control-aware representation

S02 evidence: corrected 2,000-hand solver run 49959273898, 2,000 exact matches, 6.64x aggregate speedup. V2 pilot structural gaps 9/84, V3 4/48; all 9 counterfactual examples inconclusive. Do not interpret unequal self-play trajectories as strength gain.

## Model variants
- V2: existing candidate MLP.
- V3-hand: exact small hand, greedy large hand.
- V4-exact: identical dimensions and policy branches to V3, independent packed root for each distinct residual hand, 2,000-state cap and explicit greedy fallback/masks. Cache stores deterministic results only. No reward shaping.
- V5-control: V4 plus five state and seven action features. Own bomb count, rocket, cards strictly above unseen ranks, guaranteed/uncertified groups in one deterministic structural partition. Action certificate, broken four-of-a-kind count and remaining resources. PASS retains resources. No hidden cards or seed, no new policy overrides. Control certificate includes teammates and enemies; pool is an overapproximation, not a probability. Attachments are deliberately overapproximated, so false negatives possible, not false positives under default rules. A certificate only means no other seat can immediately beat that play, not that it is strategically optimal.

Offline rank_plans reranks structural top-k by turns, certified control groups, bomb groups. Not a globally optimal control plan or actual play sequence. Online V5 does NOT run top-k; uses a single deterministic partition for bounded cost. No new default model.

## Sufficient winning sequence (offline)

For a valid partition with at most one uncertified group, choose a currently legal certified first move, then all remaining certified groups, and the uncertified group last. Since no other seat can beat any nonfinal move, the actor regains free lead and can go out. One legal full-hand group is immediate finish. `finish_witness` checks only structural top-k, returns None if unknown; no negative proof and no new policy override. Not all winning sequences have this form.

## Encoder cost

`python scripts/s03_feature_profile.py --games 10 --output runs/s03-feature-profile.json` uses identical recorded play observations and resets caches between model variants. Reports exact-state/action coverage and encoding-only throughput. It is not total actor/learner throughput.

## Reproduce
```bash
OMP_NUM_THREADS=1 python scripts/s03_ablation.py --output runs/s03-pilot --episodes 32 --deals 20
ddz-train train --model-schema ddz-candidate-mlp-v4-exact --episodes 1000 --output runs/v4
ddz-train train --model-schema ddz-candidate-mlp-v5-control --episodes 1000 --output runs/v5
```

Three adjacent contrasts isolate exact features (V4–V3) and extra control representation (V5–V4); V2 retained. Random seeds match within each experiment; use reasonable or supplied frozen opponent, paired role fixtures on separate development offsets. Compare cost, exact coverage, paired confidence intervals, and between-seed variation. Pilot is not release evidence. S03.03+ behavior-conditioned beliefs, strategic sequence/search, counterfactual learning and throughput optimization remain subsequent tasks.
