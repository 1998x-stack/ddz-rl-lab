# Actor feature reuse audit (2026-10-26)

## Finding and change

`RoleBundle.act` already encoded the observation and every legal action to score
candidates. During training, `rollout_actor` encoded the same observation and
selected action again to build an experience. A local `cProfile` run over eight
seeded episodes showed 4,768 observation encodes and 7,684 action encodes for
2,384 decisions. The actor now requests the already computed feature tuples
from `act` when it records a training sample. Other callers retain the same
decision interface and do not retain features.

## Measurements

Both versions used the same host, Python 3.10, one torch thread, one actor,
80 episodes per seed and a v2 network with 32 hidden units. The baseline was
the detached `a262811` worktree. The benchmark's outcome signature covers
seed, decision count, truncation, sample count and sum of targets; matching
signatures are a quick rollout check, not a full sample equality proof.

| Seed | Before decisions/s | After decisions/s | Change | Outcome signature |
|---:|---:|---:|---:|---|
| 314159 | 2217.07 | 2457.51 | +10.85% | equal |
| 271828 | 2094.47 | 2385.61 | +13.90% | equal |

Commands (run once in the baseline checkout and once in the changed checkout):

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 python scripts/benchmark_actor_pool.py \
  --episodes 80 --workers 1 --seed 314159 --output /tmp/actor-314159.json
PYTHONPATH=src OMP_NUM_THREADS=1 python scripts/benchmark_actor_pool.py \
  --episodes 80 --workers 1 --seed 271828 --output /tmp/actor-271828.json
```

The actual training check used both versions with identical CLI arguments:
32 episodes, batches of eight, seed 4242, v2 network, hidden size 32,
128 replay samples per update, one actor, zero history, eight evaluation games
against `reasonable`. After four updates, every tensor in all four role models
and every replay entry matched exactly. Both runs scored 0.375 balanced win
rate on that small evaluation. Training actor throughput was 681 versus 710
decisions/s. This is an efficiency change; it does not establish stronger play.

The full suite passed after the change (`169 passed`, two PettingZoo warnings).
Performance figures are local wall-clock samples, not cross-machine guarantees.
