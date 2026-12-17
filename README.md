# DDZ RL Lab — Research 2.0 (S01 development)

Learning, planning and multi-agent decision-making under imperfect information.

**Current research work:** scientific seed isolation, decision provenance, and exact free-lead hand partition analysis. These changes do not demonstrate stronger play; the historical source is pinned at [legacy baseline](https://github.com/1998x-stack/ddz-rl-lab/tree/legacy/v12-baseline-7156466).

- [Research master plan](docs/research/MASTER_PLAN.md)
- [Frozen baseline](docs/research/BASELINE.md)
- [Data and hand contracts](docs/research/CONTRACTS.md)
- [Experimental protocol](docs/research/EXPERIMENT_PROTOCOL.md)
- [S01 hand benchmark, diagnostics and V3-hand experiments](docs/research/S01_HAND_RESEARCH.md)
- [S02 deep hand intelligence and competitive learning](docs/research/S02_DEEP_HAND.md)
- [S03 exact and control-aware hand representation](docs/research/S03_STRATEGIC_HAND.md)
- [S03 belief intelligence](docs/research/S03_BELIEF.md)
- [Deep belief: behavior likelihood](docs/research/S03_DEEP_BELIEF.md)
- [DBI frozen policy population and opponent modeling](docs/research/DBI_OPPONENTS.md)
- [DBI adaptive belief and endgame search](docs/research/DBI_ADAPTIVE_SEARCH.md)
- [SI endgame benchmark and search scaling](docs/research/SI_ENDGAME_SCALING.md)
- [SI proof-first adaptive search](docs/research/SI_PROOF_ADAPTIVE.md)

```bash
pip install -e '.[dev,rl,train]'
pytest -q
ddz-hand 3 3 4 4 5 5 A 2 --all-actions
ddz-train train --seed 2026 --model-schema ddz-candidate-mlp-v2 --eval-opponent reasonable --output runs/s01-dev
# Only after model selection: explicit holdout namespace
ddz-train evaluate --checkpoint runs/s01-dev/best.weights.pt --seed 2026 --seed-split holdout --eval-opponent reasonable
```

Historical version notes follow for compatibility; their old "latest branch" labels are archival.

---

# DDZ RL Lab v11.0 — crash-safe local RL operations

**Latest branch: `v11.0`.** A no-stakes, independent Dou Dizhu research simulator with a deterministic game core, partial-observation multi-agent ENV, role DMC baseline, historical opponents, model registry, local Web Arena and Loguru.

v11 focuses on **explicit safe retries**, **per-job local resource settings**, **process timeouts**, and **interpretable Cross-Play matrix comparisons**. Previous v1–v10 behavior remains supported. It does not claim that the RL models have converged.

## Install and test (Ubuntu / macOS)

```bash
git clone https://github.com/1998x-stack/ddz-rl-lab.git
cd ddz-rl-lab
git switch v11.0
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,rl,train,web,webtest]'
pytest -q
```

## Submit, supervise, and resume a training job

```bash
# Use a unique experiment ID from the JSON training spec.
ddz-jobs --runs-dir runs --jobs-dir runs/jobs submit \
  --spec examples/v9_smoke.json --cpu-threads 2 --timeout-seconds 3600

# Run explicit local supervisor. --parallel limits simultaneous jobs.
OMP_NUM_THREADS=1 ddz-jobs --runs-dir runs --jobs-dir runs/jobs work --parallel 2 --once

# Inspect job identifiers and states.
ddz-jobs --runs-dir runs --jobs-dir runs/jobs list

# On an interrupted/failed job *with a valid latest.pt*, manually retry.
# Replace JOB_ID with the real ID from the list.
ddz-jobs --runs-dir runs --jobs-dir runs/jobs retry JOB_ID
```

If training has no valid checkpoint, **retry is intentionally refused**. The old worker must be confirmed stopped; an orphan worker can block a supervisor restart until investigated. A retry computes remaining episodes from verified checkpoint metadata, so it cannot silently repeat already checkpointed training episodes. Work after the most recent checkpoint can be replayed. Runs use a private trusted storage directory; never accept untrusted `.pt` files.

For CUDA specs (`"device": "cuda"`), explicitly submit `--gpu-id N`. The supervisor avoids scheduling two running jobs on the same configured GPU slot and sets `CUDA_VISIBLE_DEVICES=N` for the worker; it does **not** enforce GPU VRAM quotas or cross-host exclusivity. CPU thread settings limit numerical library thread counts, **not** OS-level CPU consumption. Resource fields are visible via `ddz-jobs status JOB_ID`. All scheduler state remains local SQLite; no background supervisor starts automatically.

## Cross-Play analysis

```bash
ddz-crossplay-matrix --registry-dir runs/registry \
  --landlords lord-a,lord-b --farmer-ups up-a,up-b --farmer-downs down-a \
  --seed 2026 --deals 200 --draws 2000 \
  --report runs/reports/matrix-v11.json
```

Replace example identifiers with registered model IDs. Reports show *unadjusted descriptive* paired bootstrap intervals, plus family-wise Bonferroni-adjusted intervals when draw resolution permits. A comparison needs at least 30 common completed initial deals to be flagged as adequate. **Cross-Play matrix alone must never promote a checkpoint**; keep using the frozen-opponent and human-reviewed v6 promotion process.

Run the local three-model Arena with `ddz-arena --host 127.0.0.1 --port 8765 --allow-baseline` and open `http://127.0.0.1:8765/`. The baseline flag enables a non-learning random demo if no trained models exist. Internet-facing deployment needs more authentication and protection.

Full technical notes: [docs/V11_RECOVERY_AND_EVALUATION.md](docs/V11_RECOVERY_AND_EVALUATION.md).

---

# DDZ RL Lab — v10.0: Durable Arena + Training Queue + Cross-Play Matrix

**v10.0** adds crash-checked on-disk Arena session journals, paused session recovery,
a bounded SQLite-backed local training job supervisor with ancestry metadata,
a reproducible multi-role Checkpoint matrix, and two read-only dashboard tabs.
The authoritative game rules, hidden-information boundary and manual model
promotion remain unchanged. **No claim of fully converged RL skill.**

## v10.0 quick start

```bash
git clone https://github.com/1998x-stack/ddz-rl-lab.git
cd ddz-rl-lab
git switch v10.0
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev,rl,train,web,webtest]'
pytest -q

# Submit an existing bounded v9 JSON training spec to the persistent job queue.
ddz-jobs --runs-dir runs --jobs-dir runs/jobs submit --spec examples/v9_smoke.json
# Explicitly process queued jobs with at most two subprocesses.
ddz-jobs --runs-dir runs --jobs-dir runs/jobs work --parallel 2 --once

# Start single-worker local Arena: sessions recover paused after process restart.
ddz-arena --host 127.0.0.1 --port 8765 --allow-baseline --jobs-dir runs/jobs
```

To compare registered Checkpoints by role:

```bash
ddz-crossplay-matrix --registry-dir runs/registry \
  --landlords lord-a,lord-b --farmer-ups up-a,up-b --farmer-downs down-a \
  --seed 2026 --deals 50 --draws 500 --report runs/reports/v10-matrix.json
```

Replace example model IDs with actually registered inference bundles. The `Training Jobs`
and `Cross-Play Matrix` Web tabs read existing artifacts; they cannot start
arbitrary training. Durable jobs require running the explicit `ddz-jobs work`
supervisor (optionally managed by the operator's service manager).

**Full architecture, safety and recovery instructions:**
[docs/V10_RESILIENCE_AND_MATRIX.md](docs/V10_RESILIENCE_AND_MATRIX.md).

---

# DDZ RL Lab — v9.0: Experiment Orchestration + Cross-Play + Operator Login

**v9.0** adds reproducible foreground experiment specs and resume safeguards, early stopping,
read-only two-run comparison in the Web console, independent three-role Checkpoint Cross-Play,
and optional signed-cookie authentication for a single operator. Earlier versions' rules,
ENV, DMC training, tournament, registry, Web Arena and Loguru remain supported.

## v9.0 quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,rl,train,web,webtest]'
pytest -q
# JSON-driven foreground training and validated resume:
ddz-experiment run --spec examples/v9_experiment.json --runs-dir runs
ddz-experiment status demo-v9 --runs-dir runs
# Existing registered models can be evaluated as three-role bundles:
ddz-crossplay --registry-dir runs/registry --lineup trial:lord-id,up-id,down-id --deals 30
# Existing loopback Web research console (token optional):
ddz-arena --host 127.0.0.1 --port 8765 --allow-baseline
```

For complete usage, limitations, web security and sample commands, see
[docs/V9_EXPERIMENTS_AND_SECURITY.md](docs/V9_EXPERIMENTS_AND_SECURITY.md).

---

# DDZ RL Lab — v8.0

[![CI](https://github.com/1998x-stack/ddz-rl-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/1998x-stack/ddz-rl-lab/actions/workflows/ci.yml)

**Reproducible, no-stakes three-player Dou Dizhu research environment** for multi-agent reinforcement learning.

- `v1.0`: deterministic authoritative game core, legal rank-multiset action generation, call/rob rules, Loguru, canonical replays and tests.
- `v2.0`: P2 environment specification and safe-forward promotion workflow.
- `v3.0`: runnable multi-agent environment, candidate encodings, terminal team rewards, PettingZoo AEC, and test baselines.
- `v4.0`: runnable PyTorch role-aware candidate-action MLP, synchronous Deep Monte Carlo self-play, Loguru metrics, checkpoint save/resume, deterministic external-random-opponent evaluation, and CI smoke tests.
- `v5.0`: local multi-process actor sampling, bounded replay with restorable snapshots, rolling frozen historical opponents, throughput JSONL metrics, and two-sided tournament against historical checkpoints.**
- **`v8.0`: six-tab local research console with read-only training curves, registry, tournament comparison, public replay timelines, and Loguru summaries.**
- **`v7.0`: local FastAPI + WebSocket three-agent spectator Arena, pinned SHA-validated registered checkpoint inference, deterministic replay downloads, interactive playback controls, Loguru and security tests.**
- **`v6.0`: multi-seed paired tournaments with deal-cluster bootstrap, immutable inference model registry, and evidence-gated manual champion promotion.**
- **Not included:** multi-host distributed actor–learner cluster, production-ready strong models, PPO, internet-facing authentication, multi-node Arena, money, wagers, payments, or Tencent integration.

> This is an independent rules-based educational simulator, not Tencent's proprietary code or a live mini-program replica. Rule divergences and versioned house rules are described in [`docs/RULE_SPEC.md`](docs/RULE_SPEC.md).

## Requirements

- Python **3.10+**, Linux/macOS (Windows should work but is not in CI).
- CPU is sufficient for smoke training; CUDA may accelerate the learner but is not required.
- `loguru` is a base dependency. Install `.[train]` for PyTorch training and `.[rl]` for PettingZoo/Gymnasium.

## Quick start

```bash
git clone https://github.com/1998x-stack/ddz-rl-lab.git
cd ddz-rl-lab
git switch v8.0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,rl]'
python -m pytest -q

# Three seeded non-learning agents play 5 complete games.
ddz-env-demo --episodes 5 --seed 2026 --replay-out replays/example.json

# Original v1 engine CLI remains supported.
ddz-demo --games 3 --seed 2026
```

**Ubuntu 20.04:** use a Python 3.10+ environment; do not overwrite system Python. **Ubuntu 22.04/24.04:** use a supported interpreter. With offline environments without RL extras, install `-e '.[dev]'` and use `DDZEnv` directly; the PettingZoo-specific test file will skip.

## Code map

| Area | Import path | Responsibility |
|---|---|---|
| Rules | `ddz_core.cards` | 54 physical IDs, rank counts (15), selection |
| Patterns | `ddz_core.rules` | Canonical patterns, full legal candidate enumeration |
| Authoritative engine | `ddz_core.engine` | Call/rob/play phases, validity, public events, replay and invariants |
| Multi-agent environment | `ddz_env.environment` | Seat observations, sequential step, per-seat rewards, termination |
| Feature encoding | `ddz_env.encoding` | Normalized fixed-size observation and candidate-action vectors |
| Global catalogue | `ddz_env.catalogue` | Stable global IDs for PettingZoo Discrete action space |
| PettingZoo | `ddz_env.pettingzoo_env` | Optional `AECEnv` adapter with action mask |
| Baseline | `ddz_env.baselines` | Seeded random legal-action rollouts and CLI |
| Training models | `ddz_models` | Role Q(s,a) network, private-safe candidate inference |
| Learner / Checkpoint | `ddz_training` | Spawn actor pool, bounded replay, MC learner, frozen pool, SHA-256 model bundles, resume |
| Evaluation | `ddz_eval` | Frozen random-opponent trials, seeded cross-checkpoint bilateral tournament, paired deal-cluster statistics and selection |
| Model registry | `ddz_registry` | SHA-verified immutable inference models and explicit champion pointer |
| Web Arena + Lab | `ddz_web` | FastAPI/WebSocket Arena plus v8 read-only research dashboard, bounded artifact views and verified public replay |
| Diagnostics | `ddz_core.logging_config` | Loguru rotating logs |
| Tests | `tests/` | Unit, random rollout, replay and PettingZoo API tests |

## Run real RL training (v5.0)

```bash
# Local multi-process actor-learner baseline (CPU compatible).
OMP_NUM_THREADS=1 ddz-train train --episodes 200 --batch-episodes 8 --eval-games 32 \
  --eval-every 40 --seed 2026 --actor-workers 2 --replay-capacity 20000 \
  --replay-sample-size 1024 --output runs/dmc-v5 --log-dir logs

# Load the best integrity-checked inference bundle.
ddz-train evaluate --checkpoint runs/dmc-v5/best.weights.pt \
  --seed 7800 --eval-games 200

# Continue from saved optimizer and RNG states.
ddz-train train --checkpoint runs/dmc-v5/latest.pt --episodes 100 \
  --batch-episodes 8 --eval-every 40 --eval-games 32 --seed 2026 \
  --actor-workers 2 --replay-capacity 20000 --replay-sample-size 1024 \
  --output runs/dmc-v5
```

Run a comparison against frozen checkpoints:

```bash
OMP_NUM_THREADS=1 ddz-train tournament --checkpoint runs/dmc-v5/best.weights.pt \
  --opponent-checkpoint runs/dmc-v5/history/step-000000040.weights.pt \
  --eval-games 500 --seed 80000
```

Read [v5 training, pool, replay and tournament design](docs/V5_TRAINING_AND_TOURNAMENT.md) before comparing models. Training loss is **not** game strength. A 2-episode CI run only proves functionality.


## Web Arena: three independently selected RL agents (v7.0)

The Arena is a **local spectator research interface**, not a connection to Tencent. It runs three independent seats against the SAME authoritative rules as training. Models must be **trained inference-only bundles registered by the operator**; selecting a single bundle for all three seats is supported. During play each policy only receives its own redacted `PlayerObservation`, and the web spectator receives public events and remaining card counts. The replay and shuffle seed are available only after completion.

Install server dependencies:

```bash
python -m pip install -e '.[dev,rl,train,web,webtest]'
# Register a vetted inference checkpoint and select the first active model:
ddz-league --registry-dir runs/registry register \
  --model-id trained-001 --checkpoint runs/dmc-v5/best.weights.pt \
  --trusted-source-dir runs/dmc-v5
ddz-league --registry-dir runs/registry bootstrap --model-id trained-001
# Start local browser interface:
ddz-arena --host 127.0.0.1 --port 8765 --registry-dir runs/registry
```

Open **http://127.0.0.1:8765/** and choose three models. Press **创建对局**, then **播放 / 暂停 / 下一步**; speed is adjustable. To run an explicit **non-learning random baseline demo** when you have no trained model:

```bash
ddz-arena --allow-baseline --port 8765
```

The random baseline is NOT an RL model. Models remain pinned for the full game; registry changes only affect newly created games. Replay is a verified, seed-based action trace compatible with `ddz_core.engine.replay`. Model scores are uncalibrated Q-values, not win probabilities.

**Security and operation:** the CLI binds to loopback only; the API rejects browser cross-origin POST/WebSockets and untrusted Hosts, caps session counts, and never accepts uploaded `.pt` files. This is **not a public multiuser product** and has no login or authorization. Do not expose port 8765 to the internet or bind 0.0.0.0 without adding authentication and a trusted reverse proxy. Completed games persist in `runs/arena-replays/`; session metadata is memory-resident and resets on server restart. Loguru logs can be configured using `--log-dir`.

[Full Arena architecture, REST/WS contracts and safety boundaries](docs/V7_WEB_ARENA.md).

## v8.0 Research Console — Experiments, Models, Tournament, Replay, Loguru

The same local server now includes **six selectable tabs**: `Arena`, `Training`, `Checkpoint Registry`, `Tournament`, `Historical Replay`, and `Loguru`. These use the existing JSONL metrics and versioned Registry rather than inventing sample results. The run viewer shows balanced score and training throughput, the tournament viewer displays deal-clustered confidence intervals, and the replay viewer reconstructs a sequence of public game states after digest verification.

```bash
python -m pip install -e '.[dev,rl,train,web,webtest]'
# Point the read-only dashboard at your actual experiment folders:
ddz-arena --host 127.0.0.1 --port 8765 --allow-baseline \
  --runs-dir runs --reports-dir runs/reports \
  --registry-dir runs/registry --replay-dir runs/arena-replays --log-dir logs
```

To populate **Training**, run `ddz-train train --output runs/experiment-001 ...`; to populate **Tournament**, save a v6 report using `ddz-league evaluate ... --report runs/reports/compare.json`. **The dashboard cannot start training or approve promotions**. A random baseline is never presented as RL. No real wagers, payments or third-party client automation are included.

Safety: lab artifact endpoints are **unauthenticated and local-operator-only**, despite bounded reads and traversal protection. Keep the listener on `127.0.0.1`; do **not** publish port 8765. The historical replay viewer omits seed, hidden hands, and raw game state; existing v7 replay downloads still expose completed trace data to the local operator. For exact schemas, limits, failure handling and tests, see [v8 Research Console documentation](docs/V8_RESEARCH_CONSOLE.md).

## Using the compact environment

The core `DDZEnv` intentionally has **no PettingZoo, Gymnasium or NumPy dependency**. At each decision it exposes the currently acting seat's redacted `PlayerObservation` and an exhaustive local candidate list. `step(index)` takes a **local, zero-based** index in that list.

```python
from ddz_env import DDZEnv, encode_observation, encode_action

env = DDZEnv(seed=2026)
while not env.done:
    actor = env.acting_seat
    obs = env.current_observation()
    features = encode_observation(obs)
    candidates = [encode_action(a) for a in obs.legal_actions]
    action_index = 0  # deterministic baseline, NOT a learned policy
    transition = env.step(action_index)
print(env.rewards(), env.engine.state.winner)
```

For realistic baseline behavior, use `ddz_env.baselines.play_episode` (non-learning randomized choices). Do **not** expose `env.engine.state.hands` to a policy — the engine contains hidden state for validation only. Every `PlayerObservation` deliberately omits opponent unrevealed hands and hidden bottom cards.

The reward convention is **landlord win = (+2, -1, -1)**, **farmer team win = (-2, +1, +1)**, assigned according to the actual landlord seat. Intermediate and truncated rewards are zero. This is non-monetary team utility. Normal completion sets `terminated=True`; a configured redeal safety cap sets `truncated=True`, with no fictitious winner.

## PettingZoo AEC integration

```python
from ddz_env.pettingzoo_env import env

arena = env(seed=2026)
for agent in arena.agent_iter(max_iter=1200):
    observation, reward, terminated, truncated, info = arena.last()
    if terminated or truncated:
        arena.step(None)
    else:
        # In actual training, use the policy to score candidates.
        # This demo selects the first legal global action id.
        arena.step(info["legal_action_ids"][0])
arena.close()
```

**Important action IDs:** compact `DDZEnv.step(local_id)` and PettingZoo `env.step(global_id)` use **different IDs**. The PettingZoo observation contains a standard fixed-size `action_mask`. `infos[agent]['legal_action_ids']` exposes sparse legal global IDs for efficient training; avoid allocating a dense mask in high-throughput actor workers.

The global catalogue has **56,251** semantic actions in the v1 classical ruleset (5 non-PLAY actions + 56,246 rank-multiset PLAY candidates). It is a *superset* of any single 20-card hand and thus has many never-live options. The catalogue is deliberately stable: changes to the action generator or house rules require new catalogue/encoder versions. This is not intended as a claim that all 56k actions are available in any one position.

## Encoding contracts

- **Cards:** 54 distinct physical IDs in the engine, 15 integer rank counts as model-facing semantics.
- **Observation:** normalized fixed-length vector, *only* the observing player's own hand and public data. Includes public per-seat played counts, public bottom cards after landlord assignment, lead, remaining counts, role/phase flags, bid markers, and current trick pass marker. No unexposed future cards.
- **Action:** action kind + count vector + pattern kind + main rank + chain length.
- **Candidate actions:** `obs.legal_actions` is an ordered immutable tuple; candidate order remains deterministic within a rules version.
- **Episodes:** `seed`, rule config, original actions, state digest, finished/truncated flag can be exported and checked with `ddz_core.engine.replay`.

Contracts and known limitations are documented in [`docs/V3_ENV_CONTRACT.md`](docs/V3_ENV_CONTRACT.md).

## Tests and CI

```bash
python -m pytest -q
python -m pytest -q tests/test_env.py
python -m pytest -q tests/test_pettingzoo_adapter.py  # requires .[rl]
```

GitHub Actions runs Python 3.10 / 3.12 / 3.13 with `[dev,rl]`. It runs the test suite and a 3-episode `ddz-env-demo` smoke test. Tests cover invariants, replay, malformed actions, observation secrecy, semantic global IDs, terminal rewards, AEC semantics, training, checkpoint compatibility, and registry selection gates. CI smoke runs do not prove convergence or superior playing strength.

## Logging and reproducibility

The baseline CLI accepts `--log-dir`; Loguru is configured through `ddz_core.logging_config`. Training in later stages should log `run_id`, `episode_id`, `rule_hash`, `policy_version` and latency without logging hidden opponent cards to normal application logs. Full event replay is a separate object and should not be reconstructed from rotated logs.

```bash
ddz-env-demo --episodes 10 --seed 42 --log-dir logs --replay-out replays/last.json
```

**Replay security:** exported offline replays include seed and action history and reveal the final complete game if reconstructed. Treat game seeds as internal state during live competition; do not send them to spectators or policies while a game is in progress.

## Roadmap / branch policy

`v1.0` preserves P0/P1, `v2.0` preserves P2 design, `v3.0` provides the ENV, `v4.0` adds baseline neural DMC, `v5.0` adds local actor parallelism and replay, and **`v6.0` adds multi-seed model selection and a local registry**. Next: multi-host throughput and Web Arena. `main` should only be fast-forward advanced to the **latest tested release branch**. The promotion workflow is included under `.github/workflows/` and must have write permission to work automatically. See [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Troubleshooting

| Symptom | Action |
|---|---|
| `ModuleNotFoundError: pettingzoo` | Install `python -m pip install -e '.[rl]'` or use dependency-light `DDZEnv` |
| `IllegalAction` on step | Use the current legal candidate's **local** index, not its global catalogue ID |
| AEC invalid global action | Check `info['legal_action_ids']` or `observation['action_mask']` |
| No GPU | Expected; v3 is an ENV, not a neural trainer |
| Different replay digest | Match exact RuleSpec / version / seed and action sequence |
| CI checks Pending | Allow CI to complete and inspect Actions before promoting a release |

Licensed under MIT. Contributions should maintain deterministic legal action ordering and include regression tests for rules changes.

## v5.0 performance and history files

- `runs/dmc-v5/throughput.jsonl`: per-collection wall-clock throughput, truncated episodes, replay size, actor count.
- `runs/dmc-v5/evaluations.jsonl`: deterministic random-baseline evaluation history.
- `runs/dmc-v5/history/step-XXXXXXXXX.weights.pt`: rolling policy snapshots used as optional frozen opponents.
- `runs/dmc-v5/latest.pt`: restorable optimizer, model, RNG and bounded replay state.
- `runs/dmc-v5/best.weights.pt`: compact best-on-random-baseline inference policy, **not** a claimed globally strongest agent.

The opponent pool is restricted to play decisions (bidding stays learner self-play). Workers refresh snapshots between batches. See [technical details](docs/V5_TRAINING_AND_TOURNAMENT.md).

## v6.0 — Multi-seed tournament, model registry and promotion

Install training extras: `python -m pip install -e '.[dev,rl,train]'`. Tournament comparisons use **complete initial deals** as the bootstrap sampling units; both roles and all frozen opponents share a deal cluster. `--seed-start` may be repeated for disjoint ranges. Only completed, non-truncated fixtures enter selection. More seeded games reduce uncertainty but cannot prove universal strength. The deterministic seeded bidding policy remains random, so the v6 tournament **evaluates only the play policies**, not learned bidding quality.

```bash
# Candidate and champion must be TRUSTED inference-only .pt checkpoint bundles
# accompanied by their .pt.json sidecars. Run separate training runs to obtain them.
ddz-league evaluate \
  --incumbent champion=runs/runA/best.weights.pt \
  --candidate challenger=runs/runB/best.weights.pt \
  --seed-start 810000 --seed-start 820000 --deals-per-seed 40 \
  --min-deals 50 --draws 2000 --report runs/selection/report.json

# Optional stronger frozen opponent: --opponent history=runs/runA/history/step-000000040.weights.pt
# Registration is an explicit operator action against a trusted source directory.
ddz-league --registry-dir runs/registry register \
  --model-id champion --checkpoint runs/runA/best.weights.pt \
  --trusted-source-dir runs/runA
ddz-league --registry-dir runs/registry register \
  --model-id challenger --checkpoint runs/runB/best.weights.pt \
  --trusted-source-dir runs/runB

# Only the first model can be activated without tournament evidence.
ddz-league --registry-dir runs/registry bootstrap --model-id champion
ddz-league --registry-dir runs/registry list

# Manually review the report. If and only if recommended_id == challenger:
ddz-league --registry-dir runs/registry promote \
  --model-id challenger --report runs/selection/report.json
```

Promotion is **not automatic**. The registry requires an immutable known model, verifies SHA-256 and encoder/schema compatibility, ensures the incumbent has not changed and checks a positive lower paired-confidence bound over `--min-deals`. Otherwise the incumbent remains active. Model ID = versioned registry ID, not Git branch. The evaluation JSON report is **operator-managed evidence**, not cryptographically signed; never expose registration or promotion actions to anonymous clients. No end-user model upload/serving is implemented.

The bootstrap is a 95% percentile interval by default. Initial deals, not seat outcomes, are resampled; when several candidates are selected using one holdout, the reported confidence intervals are exploratory, not multiple-comparison-adjusted. Use a new, untouched confirmation set before making high-stakes claims. Explicitly separated holdout seeds are the operator's responsibility.

See [`docs/V6_MODEL_SELECTION.md`](docs/V6_MODEL_SELECTION.md) for statistical limitations, registry layout, threat boundaries and test gates.

## v12.0 — Long-training quality / multi-seed stability / farmer interaction

Version v12 adds **offline, evidence-based QA** without changing the stable 54-card game rules, observation or action schemas. New code category: `src/ddz_quality/` (analysis, cooperation, retention, CLI).

```bash
# Independent seed runs should use identical evaluation/training settings:
ddz-quality analyze --run runs/seed1 --run runs/seed2 --run runs/seed3 \
  --draws 2000 --min-runs 3 --report runs/reports/quality.json

# SHA-verified archive preview (non-destructive by default):
ddz-quality retention --run runs/seed1 --keep-recent 6 --keep-best 3
# After reviewing the candidates, opt-in to deleting eligible history files:
ddz-quality retention --run runs/seed1 --keep-recent 6 --keep-best 3 --apply

# Trained runs can preserve top-performing historical snapshots:
ddz-train train --episodes 100 --history-capacity 6 --history-keep-top 3 \
  --output runs/seed1

# Fixed-landlord 2x2 farmer-role interaction study (registered models only):
ddz-quality cooperation --registry-dir runs/registry \
  --landlord lord1 --up-base up1 --up-candidate up2 \
  --down-base down1 --down-candidate down2 --deals 200 --draws 2000
```

Cross-seed confidence bounds are provided only for comparable configurations and at least 3 independent training seeds. Alert thresholds are **diagnostic heuristics**, not automatic evidence of regression. Cooperation tests evaluate paired initial deals, not absolute player strength. Archival retention never deletes `latest.pt`, `best.weights.pt`, or the model registry. All changes are covered in [v12 technical notes](docs/V12_TRAINING_QUALITY.md).


### 全手牌分析（显式开启、本机限定）
默认公开 Arena 快照仍隐藏其他玩家手牌。调试规则时可在本机使用 `ddz-arena --host 127.0.0.1 --allow-baseline --allow-debug-hands`，显示排序后的三家手牌与跟牌/自由领牌状态。调试接口不用于 RL Observation、不可在公网开启；公开 WebSocket 和普通对局 API 仍不包含隐藏手牌。

### 真人对局与体验日志

在本机 Arena 的座位 0 选择“我来出牌”，座位 1、2 选择已注册模型，创建牌局后点击“播放”。轮到真人时，页面显示自己的手牌与合法叫牌、抢牌、出牌或不出操作；选择牌点数量后可提交出牌。刷新页面会找回最后一局，服务重启后可从校验过的会话日志恢复为暂停状态，再点击“播放”继续。

真人手牌只通过 `/api/games/{id}/hand` 向本机操作员返回，公开快照和 WebSocket 不含手牌。每一步动作和会话状态写入 `runs/arena-replays/sessions/`，结束时完整可验证回放写入 `runs/arena-replays/{id}.json`，Loguru 动作摘要写入 `logs/`。反馈时请附上页面显示的 Game ID 或回放文件名，便于复现具体牌局。

局域网访问可以运行 `scripts/serve_lan.py`：传入本机局域网 IP、包含该 IP SAN 的 TLS 证书和私钥、以及权限为 `0600` 的操作员令牌文件。脚本在 `IP:8765` 提供 HTTP 跳转，在 `IP:8766` 提供 HTTPS Arena；首次访问自签证书需要在浏览器确认信任，然后用操作员令牌登录。此服务仅用于受信任的局域网，保持回放和令牌文件不对外公开。

Arena 的三模型观战牌局会在三个座位下显示按牌点整理的完整手牌；此画面只供已登录操作员观察。真人对局只显示真人自己的手牌，对手手牌仍保持隐藏。公开状态和 WebSocket 始终不包含未公开的牌。

Arena 最多同时把 12 局保留在内存中。创建新局时，已结束或暂停的旧局会自动归档到会话日志，仍可凭 Game ID 恢复；所有保留在内存里的牌局都正在运行时才会拒绝创建。完成回放仍存放在 `runs/arena-replays/`。

新训练实验可显式选用 v2 观察与出牌策略，并用较强的合法启发式对手做评估：

```bash
OMP_NUM_THREADS=1 ddz-train train --model-schema ddz-candidate-mlp-v2 \
  --eval-opponent reasonable --episodes 1000 --batch-episodes 16 \
  --updates-per-batch 2 --actor-workers 2 --eval-every 100 \
  --eval-games 64 --output runs/new-v2
```

现有 v1 checkpoint 的结构和行为保持原样；不要把 v2 权重用于 v1 网络。对不同训练种子、历史对手和真人反馈的评估仍有必要。

### 完整对局与训练数据审计

`scripts/batch_arena_audit.py` 可让当前活跃模型三席完整对局并逐局校验回放；`ddz-quality play-audit` 标出漏掉一手出完与需要复核的拆牌/危险让牌；`ddz-quality export-decisions` 从已验证回放导出每步的完整合法候选、选择和来源。可加 `--include-incomplete` 纳入受保护的未完成会话，但它们没有终局标签。历史数据没有行为概率或人工专家标签，导出器不会编造。实际 100 局结果、奖励函数及规则版本设计见[深度审计](docs/DEEP_TRAINING_AUDIT_20261023.md)和[训练数据设计](docs/PLAY_DATA_TRAINING_DESIGN.md)。

## Policy/training reliability iteration (2026-10-23)

The optional research additions provide independent policy fingerprints (model
weights, encoder, rule configuration and deployed inference-source hashes), a
conditional urgent teammate-PASS rule, normalized team return targets, a
rule-certified immediate-finish pairwise loss, paired auction diagnostics,
trace-verified human feedback and a deterministic ActorPool benchmark.
This does **not** demonstrate improved competitive performance.

```bash
ddz-quality auction-audit --deals 100 --draws 2000 --report runs/reports/auction.json
ddz-quality feedback --replay-dir runs/arena-replays --game-id GAME_ID --step-index 12 --alternative-index 3 --reason teamwork
ddz-quality approve-feedback --replay-dir runs/arena-replays --feedback-id ID --reviewer operator
ddz-train train --model-schema ddz-candidate-mlp-v2 --reviewed-feedback-dir runs/arena-replays --episodes 100
OMP_NUM_THREADS=1 python scripts/benchmark_actor_pool.py --workers 1 2 --episodes 20 --output runs/reports/actor-bench.json
```

Only independently reviewed feedback enters optional pairwise training. The
new terminal reward target contract intentionally prevents resuming legacy
training checkpoints; old inference-only bundles remain schema-aware.
Consult [the source-backed design and release gates](docs/POLICY_TRAINING_INTEGRITY.md).
The [2026-10-26 ENV/rule/training audit](docs/DEEP_ENV_RULE_TRAINING_AUDIT_20261026.md)
records independent paired outcomes and held-out bidding experiments; the
[actor feature reuse audit](docs/ACTOR_FEATURE_CACHE_AUDIT_20261026.md)
records the measured training throughput change.

Optional matched-bid teacher for **new v2 training experiments only**:
`ddz-train train --model-schema ddz-candidate-mlp-v2 --bid-counterfactual-deals 2 --episodes 200 --output runs/bid-cf-v2`.
It is simulator-supervised initial CALL training, not a proof of optimal bidding;
keep held-out paired evaluations before registering/promoting the checkpoint.
