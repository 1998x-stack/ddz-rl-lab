# SI-04A / SI-05A / SI-05C

Prior SI final CI passed. Independent full-game 160 fixtures: baseline 17/32, reasonable 8 20/32, reasonable 64 23/32, DMC 8/64 each 19/32. Exploratory weak 32-episode models; no universal scaling claim.

## Proof
A legal nonfinal play must be unbeatable by either other seat, even under pooled unseen counts and maximum seat capacity. After two forced passes regain free lead. Final legal play terminates regardless of control. Bounded memoized residual-hand DFS explores all controlled groups, not just the minimum-turn partition. A sufficient witness is verified before use. Existing conservative certificate supplemented by exact pooled reply generation for <=14 unseen cards. Unknown/budget-exhausted does not prove loss. Default rules only; online proof gate own <=12, unseen <=14, 512 residual states. No hidden hands or teammate assumptions.

## Sequential search
Uniform public posterior and reasonable continuation; nested common worlds at 8/16/32/64. Hoeffding radius sqrt(2 log(2*k*(k-1)*L/alpha)/n) for pairwise differences in [-1,1], union bound over finite looks and ordered pairs. Stop when every alternative upper gain < threshold, or best lower gain >= threshold and best lower pairwise gap >0. At max budget use existing empirical 0.125 threshold by default, optional abstain. Confidence only under fixed simulated distribution and independent draws, not actual match win probability; intentionally conservative. No candidate elimination yet. Censor reverts to baseline.

## Constructed tactical regression
12 rank-level fixtures for straight/pair-chain/airplane/bomb split, high-card/rocket/bomb control, legal follow, teammate lead, urgent enemy, unknown/must-pass. Structural labels compare exact minimum-turn losses; proof labels require witness; no claim that structural labels identify strategic optimal actions. These are local synthetic fixtures, not verified reachable full deals.

## Pilot
Two seeds with fresh V2–V5 checkpoints (32 episodes each), fixed-state development cohort offset 500000, separate V5 96-world reference, compare baseline/fixed64/proof-only/adaptive-only/hybrid. Separate full-game role-paired matches against V5 offset 600000, same frozen weights. No holdout, no promotion. Report coverage, cost, statuses and independent reference value; reference is noisy policy-conditional.

Run: OMP_NUM_THREADS=1 python scripts/si_proof_pilot.py --output runs/proof --run-id 33726

For <=14 unseen cards the verifier independently generates exact pooled replies for every nonfinal action, rather than trusting the fast certificate. A direct legal finish takes precedence over other proofs. Replay-based tests additionally execute witnesses in multiple hypothetical worlds and check that both other seats have only PASS before the terminal move. Constructed teammate-lead example only tests legal reply-to-pair finish; it is not a proof of cooperation strategy. State budget caps residual expansions, not root candidate generation or elapsed wall time.

## Regression on prior targeted stress cohort

`python scripts/si_proof_audit.py --output proof-audit.json` reconstructs the same 120-deal Reasonable corpus (run 33690, development offset 400000, cap 30), checks previous missed witnesses and records new certificates. For each proof, execute the sequence in eight hypothetical worlds using the actual game engine, requiring only PASS responses until terminal victory. This reuses known development cases intentionally, not a holdout or population win-rate estimate.
