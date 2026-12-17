# DBI-02/03: Frozen policy population and latent opponent modeling

Research gate after synthetic behavior-likelihood pilot. Four actual DMC models V2–V5 trained with separate seed IDs, frozen by checkpoint SHA-256. In each replicate V2/V3/V4 generate mixed-seat behavior training, V5 is excluded from all belief/behavior training. Randomly ordered factorial blocks of all seat assignments allow the same style at multiple seats; each seat keeps its assigned model across a game; fixed 10% uniform action wrapper ensures support (not the original unmodified greedy policy). Optional trusted checkpoint manifest maps v2..v5 to weights. Historical production weights are not assumed available. Small 32-episode models are real trained pilots, not experts.

Compare uniform prior, direct history-aware constrained neural posterior, pooled action likelihood and latent per-seat population likelihood on identical observed evaluation fixtures. Same training games, direct model uses simulator hand labels only for supervised loss; likelihood models use the acting player's own hand and legal action label. No opponent identity, actual hidden truth or game seed is used as a prediction feature. Known seat assignments used only in fitting per-family components and evaluating style accuracy. Unseen V5 has no true label in the known population; do not report closed-set classification accuracy there.

Latent model marginalizes one hidden style per seat over the entire current deal: product over seats of sum over styles of prior weight times product of action likelihoods. This differs from mixing styles independently every move. Components are low-dimensional conditional softmax approximations, not exact DMC policies. Fixed uniform mixture and ESS gate as in DBI-01. Rank abstraction ignores physical selection evidence; no sequence encoder yet. Style posterior is diagnostic, with prior responsibility in the uniform fallback component. Independent uniform per-seat style prior is an approximation; report style NLL against log(3), not only top-1 accuracy. Incomplete-game filtering can bias the empirical style distribution.

Two independent replicates, 90 behavior-training games and 18 seen plus 18 unseen development games each; one observation per game stage. Both direct and likelihood fit on complete games only, report exclusions. Brier/MAE on active free ranks; joint NLL only on common exact-enumeration subset. Deal-cluster bootstrap descriptive, no multiple-test correction or between-training-seed inference. No holdout or competitive evaluation. Checkpoint training and belief data use distinct seed IDs; external checkpoints require caller to confirm training provenance and separation.

```bash
OMP_NUM_THREADS=1 python scripts/dbi_population.py --output runs/dbi --run-id 33226 --policy-episodes 32 --train-games 90 --dev-games 18
# For substantive evaluation increase policy episodes, independent games and replicates.
```

Do not promote on pilot. Next gates: stronger frozen checkpoint populations, open-set style uncertainty, full sequence likelihood, phase-adaptive budgets, then search and decision-value tests.

## Reusable training data

`behavior-train.jsonl.gz` contains synthetic train-only trajectories grouped by initial seed, with model hash manifest, per-seat assigned family, acting player's rank hand, public context, legal semantic candidates and selected index, greedy index, and exact marginal probability under the explicit 10% uniform wrapper. This assumes frozen epsilon-zero selection is deterministic. No evaluation trajectories or hidden-hand labels are exported. The full training trace includes multiple seats' own hands and seed; never use these as inference inputs. CI artifacts contain generated simulator data only; no raw production/user replays are uploaded. File hash and size are reported. No source repository data commit.
