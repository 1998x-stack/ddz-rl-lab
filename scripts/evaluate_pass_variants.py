#!/usr/bin/env python3
"""Paired self-play audit of v2's critical teammate-lead PASS decision.

Runs both policies from identical independent initial deals. No model changes,
random exploration or policy promotion occur here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import torch
from loguru import logger

from ddz_eval.league import load_frozen
from ablate_urgent_pass import run


def summarize(rows: list[dict], seed: int, draws: int) -> dict:
    differences = [int(row['candidate'] == 'FARMERS') -
                   int(row['historical'] == 'FARMERS') for row in rows]
    rng = random.Random(seed ^ 0xB007)
    n = len(differences)
    bootstrap = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n
                       for _ in range(draws))
    return {
        'deals': n,
        'intervened_deals': sum(row['interventions'] > 0 for row in rows),
        'interventions': sum(row['interventions'] for row in rows),
        'historical_farmer_wins': sum(row['historical'] == 'FARMERS' for row in rows),
        'candidate_farmer_wins': sum(row['candidate'] == 'FARMERS' for row in rows),
        'candidate_minus_historical': sum(differences) / n,
        'ci95': [bootstrap[int(.025 * draws)], bootstrap[min(draws - 1, int(.975 * draws))]],
        'switched_to_farmer': differences.count(1),
        'switched_to_landlord': differences.count(-1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--deals', type=int, default=300)
    parser.add_argument('--seed', type=int, default=10260000)
    parser.add_argument('--draws', type=int, default=4000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.deals < 30 or args.draws < 1000 or args.output.exists():
        parser.error('deals must be >=30, draws >=1000, and output must be new')
    logger.remove()
    torch.set_num_threads(1)
    bundle = load_frozen(args.checkpoint)
    rows = []
    for offset in range(args.deals):
        seed = args.seed + offset
        historical, _ = run(bundle, seed, False)
        candidate, interventions = run(bundle, seed, True)
        rows.append({'seed': seed, 'historical': historical,
                     'candidate': candidate, 'interventions': interventions})
    report = {'schema': 'ddz-pass-paired-v1', 'seed': args.seed,
              'checkpoint': str(args.checkpoint),
              'summary': summarize(rows, args.seed, args.draws), 'rows': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
