#!/usr/bin/env python3
"""Paired critical-PASS policy comparison against one frozen external model."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch
from ddz_core.actions import ActionKind
from ddz_core.state import Phase
from ddz_eval.league import compare_bundles, load_frozen
from ddz_eval.statistics import paired_interval


class HistoricalPass:
    """Apply the old unconditional teammate-PASS only to candidate seats."""

    def __init__(self, bundle):
        self.bundle = bundle

    def act(self, obs, rng, epsilon=0.0):
        choice = self.bundle.act(obs, rng, epsilon)
        if (obs.phase == Phase.PLAY and obs.landlord is not None and
                obs.seat != obs.landlord and obs.last_play_seat is not None and
                obs.last_play_seat != obs.landlord and
                obs.remaining_counts[obs.landlord] <= 2):
            passing = next((i for i, action in enumerate(obs.legal_actions)
                            if action.kind == ActionKind.PASS), None)
            if passing is not None and any(action.kind == ActionKind.PLAY
                                           for action in obs.legal_actions):
                return replace(choice, local_index=passing)
        return choice


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--opponent', type=Path, required=True)
    parser.add_argument('--deals', type=int, default=150)
    parser.add_argument('--seed', type=int, default=30260000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.deals < 30 or args.output.exists():
        parser.error('deals must be >=30 and output must be new')
    torch.set_num_threads(1)
    bundle = load_frozen(args.checkpoint)
    opponent = load_frozen(args.opponent)
    baseline = compare_bundles(HistoricalPass(bundle), opponent, games=args.deals,
                               seed=args.seed, record_outcomes=True)
    candidate = compare_bundles(bundle, opponent, games=args.deals,
                                seed=args.seed, record_outcomes=True)
    a = [{**row, 'opponent': 'frozen'} for row in candidate['outcomes']]
    b = [{**row, 'opponent': 'frozen'} for row in baseline['outcomes']]
    paired = paired_interval(a, b, draws=4000, seed=args.seed ^ 0xB007)
    report = {'schema': 'ddz-pass-external-v1', 'seed': args.seed,
              'checkpoint': str(args.checkpoint), 'opponent': str(args.opponent),
              'baseline': baseline, 'candidate': candidate, 'paired': paired}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'baseline': baseline['balanced_score'],
                      'candidate': candidate['balanced_score'],
                      'paired': paired}, indent=2))


if __name__ == '__main__':
    main()
