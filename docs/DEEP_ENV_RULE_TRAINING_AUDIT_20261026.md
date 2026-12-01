# ENV, rules, training and inference audit (2026-10-26)

The pass and auction experiments below use new seed blocks. Reports with
per-deal rows are kept in private, Git-ignored `runs/reports/`; model files
and hidden initial deals must not be published as public game data.

## ENV and play rules

`GameEngine.step()` previously returned the last event emitted by a transition.
A finishing play therefore returned `FINISHED` instead of `PLAYED`; the final
decline before a redeal returned `DEALT` instead of `DECLINE_CALL`. It now
returns the event for the submitted action. Later automatic events remain in
the event log. `tests/test_env.py` covers both boundaries.

Rule checks used 200 random complete games with the default configuration
(12,608 actions), then 200 games across all four combinations of repeated
airplane single wings and repeated four-with-two singles (13,319 actions).
All games ended without truncation, maintained card invariants and reproduced
their exact final digest through canonical replay. This is a sampled check,
not an exhaustive proof of all hands.

## Critical teammate PASS: matched full-game outcomes

The historical variant always passes on a teammate's lead; the current v2
variant allows a legal beat when the landlord has at most two cards. Same
checkpoint and initial deal were used within each pair, with zero exploration.

| Fixture | Deals | Candidate minus historical | Paired 95% interval |
|---|---:|---:|---:|
| Self-play seed 10,260,000 | 300 | +4.33 percentage points farmer wins | [+0.67, +8.0] |
| Independent self-play seed 20,260,000 | 300 | -0.67 percentage points farmer wins | [-4.33, +3.0] |
| Both self-play blocks | 600 | +1.83 percentage points farmer wins | [-0.67, +4.33] |
| Candidate vs frozen v2 step 1800, seed 40,260,000 | 200 | +1.0 percentage point balanced wins | [-0.75, +3.0] |

An unrelated v1 checkpoint produced identical 0.8767 balanced scores for
both variants over 150 deals: that fixture had too little discrimination.
The two independent blocks and the near-peer fixture do not support a robust
strength claim. No inference rule or model promotion was changed.

Reproduce with `scripts/evaluate_pass_variants.py` and
`scripts/evaluate_pass_external.py`, supplying the same checkpoint paths and
the seed/deal counts above. Both scripts save the complete paired rows.

## Counterfactual CALL teacher: actual training and unseen paired deals

Four 200-episode runs used seed 6262, v2 32-hidden network, batch size 8,
replay sample 512, one actor, no historical pool and frozen reasonable
continuations. They differed only in the first-auction teacher: off,
regression on 2 deals per batch, regression on 8, and an *experimental*
pairwise ranking loss on 8. The last candidate was tested locally and
removed from the training code after the result below.

The independent judge consisted of 600 first-bidder deals in two untouched
blocks (seeds 50,260,000 and 60,260,000). Each CALL and DECLINE was rolled
out to completion with the same hidden initial deal and seeded frozen
heuristic continuations. Regret is 0 for the better action, 1 for the worse;
ties contribute 0. Only 238/600 deals distinguished the two actions.

| Training | Calls / 600 | Mean regret | Difference from no teacher, paired 95% interval |
|---|---:|---:|---:|
| No teacher | 596 | 0.1550 | reference |
| Regression, 2 deals/batch | 588 | 0.1550 | 0.0000 [-0.0067, +0.0067] |
| Regression, 8 deals/batch | 600 | 0.1533 | -0.0017 [-0.0067, +0.0033] |
| Experimental pairwise, 8 deals/batch | 555 | 0.1483 | -0.0067 [-0.0200, +0.0067] |
| Always CALL, no training | 600 | 0.1533 | descriptive baseline |

None of the trained candidates has a paired interval excluding zero. The
pairwise candidate was withdrawn. The opt-in regression teacher remains
experimental and should not be assumed to improve bidding. The usual
`balanced_score` freezes random bidding and measures play only; it cannot
judge a bid teacher. The new `scripts/evaluate_bid_policy.py` supplies the
needed held-out first-auction measurement and an always-CALL baseline.

The paired teacher uses a frozen heuristic after the initial decision. These
figures measure performance against that simulator teacher, not unbiased
online auction value or human-level play. Train and evaluation seeds are
disjoint, but this one training seed does not establish cross-seed stability.

Full repository test result after the retained changes: 170 passed, two
PettingZoo representation warnings. Actor feature reuse from the earlier
audit remains a separate measured throughput improvement.
