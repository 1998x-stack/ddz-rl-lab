# S01 contracts

## Seeds
New runs use ddz-seeds-v2. Each integer run ID 0..1048575 owns three disjoint contiguous 2^30 intervals (train/development/holdout), in the safe JSON integer range. Development is reused for selection, never final test. Distinct IDs guarantee seed separation within this scheme, not unique shuffled decks. Keep holdout unopened until protocol is fixed. External manual seeds are outside the guarantee; preserve manifests across tools. Old checkpoints must explicitly use legacy-offset-v1; no silent migration. Old legacy offsets are not isolation-safe.

## Decision metadata
Selection mode identifies the branch actually used: forced_finish, forced_teammate_pass, uniform_exploration, heuristic_exploration, hybrid_greedy, greedy. explored indicates an exploration branch, not that the selected action necessarily differs from greedy or is stochastic. Uniform epsilon-greedy propensity is the marginal mixture probability; hard override is 1; stochastic heuristic mixture is null unless single candidate. Old replay entries load with unknown/null. This is a compact learner trace, not a full live decision event archive. Historical decision export still uses null; never infer propensity from a replay alone.

## Hand analyzer
Exact free-lead partition minimizes count of legal card groups. It ignores opponent responses, control and cooperation. Uses authoritative generate_plays and RuleConfig, anchor-rank pruning and bounded LRU; explicit budget exhaustion raises, never returns a false optimum. Cache is per instance, intended for serial use. Validate against unpruned recursion and golden examples. Do not directly shape reward with partition loss.
