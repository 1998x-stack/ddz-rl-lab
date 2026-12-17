# Frozen legacy baseline

- Commit: 71564666a589d535564ef29885d7a3060191b466
- Ref: legacy/v12-baseline-7156466
- Historical CI: https://github.com/1998x-stack/ddz-rl-lab/actions/runs/46615700824 (four jobs passed).
- Historical documented audit: 170 tests passed; not a new S01 test run.
- Default historical trainer: v1 MLP, hidden 128, Adam 0.0003, batch 8 games, replay 50,000, sample 2,048, epsilon 0.15, bid epsilon 0.70, history probability 0.35, random evaluation.
- Local weights and raw runs not available in repository; no baseline model performance independently reproduced.
- Use the frozen ref for exact source-based policy fingerprint compatibility. New source bytes change identity even when actions remain identical.
