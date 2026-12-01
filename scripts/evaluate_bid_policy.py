#!/usr/bin/env python3
"""Held-out initial CALL audit against matched heuristic continuations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import torch
from loguru import logger

from ddz_core.actions import Action, ActionKind
from ddz_core.engine import GameEngine
from ddz_eval.league import load_frozen
from ddz_quality.auction_audit import _continuation, _hand_strength


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--deals', type=int, default=200)
    parser.add_argument('--seed', type=int, default=50260000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.deals < 30 or args.output.exists():
        parser.error('deals must be >=30 and output must be new')
    logger.remove()
    torch.set_num_threads(1)
    bundle = load_frozen(args.checkpoint)
    rows = []
    for offset in range(args.deals):
        seed = args.seed + offset
        engine = GameEngine(seed)
        seat = engine.state.current_seat
        obs = engine.observe(seat, event_limit=16)
        choice = obs.legal_actions[bundle.act(obs, random.Random(seed), 0).local_index].kind
        call = _continuation(seed, Action.simple(ActionKind.CALL), seat)
        decline = _continuation(seed, Action.simple(ActionKind.DECLINE_CALL), seat)
        if call is None or decline is None:
            continue
        chosen = call if choice == ActionKind.CALL else decline
        rows.append({'seed': seed, 'strength': _hand_strength(obs),
                     'choice': choice.value, 'call_reward': call,
                     'decline_reward': decline, 'regret': (max(call, decline)-chosen)/2})
    if not rows:
        raise RuntimeError('no completed matched continuations')
    informative = [row for row in rows if row['call_reward'] != row['decline_reward']]
    summary = {'deals': args.deals, 'completed': len(rows),
               'informative': len(informative),
               'calls': sum(row['choice'] == ActionKind.CALL.value for row in rows),
               'mean_regret': sum(row['regret'] for row in rows) / len(rows),
               'always_call_regret': (sum(max(row['call_reward'], row['decline_reward']) -
                                          row['call_reward'] for row in rows) / (2 * len(rows))),
               'always_decline_regret': (sum(max(row['call_reward'], row['decline_reward']) -
                                             row['decline_reward'] for row in rows) / (2 * len(rows))),
               'informative_accuracy': (sum(row['regret'] == 0 for row in informative) /
                                        len(informative) if informative else None)}
    report = {'schema': 'ddz-first-call-heldout-v1', 'seed': args.seed,
              'checkpoint': str(args.checkpoint), 'summary': summary, 'rows': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
