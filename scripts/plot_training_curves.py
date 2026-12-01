#!/usr/bin/env python3
"""Plot observed learner, evaluation, throughput and retained replay reward curves."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch


LOSS_RE = re.compile(r"'episodes': (\d+)\} \| update=(\d+) samples=(\d+) loss=(\{.*\})$")
ROLES = ('bid', 'landlord', 'farmer_up', 'farmer_down')
COLORS = {'bid': '#8e44ad', 'landlord': '#e67e22',
          'farmer_up': '#2980b9', 'farmer_down': '#16a085'}


def rolling(values: list[float], width: int, *, full_window: bool = False) -> list[float]:
    total = 0.0
    result = []
    for index, value in enumerate(values):
        total += value
        if index >= width:
            total -= values[index - width]
        if full_window:
            result.append(total / width if index + 1 >= width else float('nan'))
        else:
            result.append(total / min(width, index + 1))
    return result


def read_loss(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        match = LOSS_RE.search(line)
        if not match:
            continue
        values = ast.literal_eval(match.group(4))
        rows.append({'episode': int(match.group(1)), 'update': int(match.group(2)),
                     **{role: float(values[role]) for role in ROLES}})
    return rows


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
            if line.strip()]


def retained_rewards(path: Path) -> tuple[list[dict], int]:
    # Checkpoints are local trusted run artifacts. weights_only blocks arbitrary
    # pickle execution, but the snapshot contains only the bounded replay tail.
    payload = torch.load(path, map_location='cpu', weights_only=True)
    first_seed = int(payload['config']['seed']) + 100000
    by_seed: dict[int, list[tuple[int, str, float]]] = {}
    for entry in payload['trainer_state']['replay']['entries']:
        if len(entry) != 8 or not entry[7]:
            continue
        seed, deal = map(int, entry[7].split(':'))
        by_seed.setdefault(seed, []).append((deal, entry[0], float(entry[4])))
    rows = []
    for seed, samples in sorted(by_seed.items()):
        final_deal = max(sample[0] for sample in samples)
        implied = {value if role == 'landlord' else -value
                   for deal, role, value in samples if deal == final_deal and
                   role in ('landlord', 'farmer_up', 'farmer_down')}
        if len(implied) == 1:
            reward = implied.pop()
            if reward not in (-1.0, 1.0):
                raise ValueError(f'nonterminal reward for seed {seed}')
            rows.append({'episode': seed - first_seed + 1, 'landlord_reward': reward})
        elif len(implied) > 1:
            raise ValueError(f'inconsistent terminal team rewards for seed {seed}')
    # The first retained seed may have lost its earliest samples at the
    # capacity boundary. Exclude it from the episode-reward reconstruction.
    return rows[1:], int(payload['episodes_seen'])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    loss = read_loss(args.log)
    evaluations = read_jsonl(args.run / 'evaluations.jsonl')
    throughput = read_jsonl(args.run / 'throughput.jsonl')
    rewards, episodes_seen = retained_rewards(args.run / 'latest.pt')
    if not loss or not evaluations or not throughput:
        raise ValueError('run lacks loss, evaluation or throughput records')
    args.output.mkdir(parents=True, exist_ok=True)

    figure = make_subplots(rows=2, cols=2,
                           subplot_titles=('Training loss by role (25-update mean)',
                                           'Retained episode landlord reward (128-game mean)',
                                           'Frozen-opponent evaluation (64 deals per side)',
                                           'Cumulative training throughput'))
    for role in ROLES:
        figure.add_trace(go.Scatter(x=[x['episode'] for x in loss],
                                    y=rolling([x[role] for x in loss], 25),
                                    name=role, line=dict(color=COLORS[role])), row=1, col=1)
    if rewards:
        figure.add_trace(go.Scatter(x=[x['episode'] for x in rewards],
                                    y=rolling([x['landlord_reward'] for x in rewards], 128,
                                              full_window=True),
                                    name='landlord reward, replay tail',
                                    line=dict(color='#34495e')), row=1, col=2)
        figure.add_vrect(x0=0, x1=rewards[0]['episode'] - 1, fillcolor='#bdc3c7',
                         opacity=.2, line_width=0, row=1, col=2)
        figure.add_hline(y=0, line_dash='dot', line_color='#95a5a6', row=1, col=2)
    for name, color in [('balanced_score', '#2c3e50'),
                        ('landlord_rate', '#e67e22'), ('farmer_rate', '#16a085')]:
        figure.add_trace(go.Scatter(x=[x['episodes_seen'] for x in evaluations],
                                    y=[x[name] for x in evaluations],
                                    name=name, mode='lines+markers',
                                    line=dict(color=color)), row=2, col=1)
    figure.add_trace(go.Scatter(x=[x['episodes_seen'] for x in throughput],
                                y=[x['episodes_per_s'] for x in throughput],
                                name='episodes/s', line=dict(color='#c0392b')),
                     row=2, col=2)
    figure.update_xaxes(title_text='Training episode', row=1, col=1)
    figure.update_xaxes(title_text='Training episode', row=1, col=2)
    figure.update_xaxes(title_text='Training episode', row=2, col=1)
    figure.update_xaxes(title_text='Training episode', row=2, col=2)
    figure.update_yaxes(title_text='Huber + optional finish rank loss', row=1, col=1)
    figure.update_yaxes(title_text='Normalized team return', range=[-1, 1], row=1, col=2)
    figure.update_yaxes(title_text='Win rate', range=[0, 1], row=2, col=1)
    figure.update_yaxes(title_text='Episodes per second', row=2, col=2)
    figure.update_layout(title=f'Training run: {args.run.name}', height=850,
                         legend=dict(orientation='h', y=-0.12), template='plotly_white')
    figure.add_annotation(text='Reward exists only for episodes retained in the bounded replay. '
                          'Training reward is not an external strength score.',
                          xref='paper', yref='paper', x=.5, y=-.18, showarrow=False)
    html = args.output / 'training-curves.html'
    figure.write_html(html, include_plotlyjs=True)

    fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    for role in ROLES:
        axes[0, 0].plot([x['episode'] for x in loss],
                        rolling([x[role] for x in loss], 25),
                        label=role, color=COLORS[role])
    axes[0, 0].set(title='Training loss (25-update mean)', ylabel='Loss')
    axes[0, 0].legend(fontsize=8)
    if rewards:
        axes[0, 1].plot([x['episode'] for x in rewards],
                        rolling([x['landlord_reward'] for x in rewards], 128,
                                full_window=True),
                        color='#34495e', label='landlord team')
        axes[0, 1].axvspan(0, rewards[0]['episode'] - 1,
                           color='#bdc3c7', alpha=.2, label='not retained')
    axes[0, 1].axhline(0, color='#95a5a6', linestyle=':')
    axes[0, 1].set(title='Retained episode reward (128-game mean)',
                   ylabel='Normalized landlord reward', ylim=(-1, 1),
                   xlim=(0, episodes_seen))
    for name, color in [('balanced_score', '#2c3e50'),
                        ('landlord_rate', '#e67e22'), ('farmer_rate', '#16a085')]:
        axes[1, 0].plot([x['episodes_seen'] for x in evaluations],
                        [x[name] for x in evaluations], marker='o', markersize=3,
                        label=name, color=color)
    axes[1, 0].set(title='Frozen reasonable opponent (64 deals per side)',
                   ylabel='Win rate', ylim=(0, 1))
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].plot([x['episodes_seen'] for x in throughput],
                    [x['episodes_per_s'] for x in throughput], color='#c0392b')
    axes[1, 1].set(title='Cumulative training throughput', ylabel='Episodes/s')
    for ax in axes.flat:
        ax.set_xlabel('Training episode')
        ax.grid(alpha=.2)
    fig.suptitle(args.run.name)
    png = args.output / 'training-curves.png'
    fig.savefig(png, dpi=160)
    plt.close(fig)

    summary = {'episodes_seen': episodes_seen, 'loss_updates': len(loss),
               'evaluations': len(evaluations),
               'retained_reward_episodes': len(rewards),
               'retained_reward_first_episode': rewards[0]['episode'] if rewards else None,
               'best_eval': max(({'episode': x['episodes_seen'],
                                  'balanced_score': x['balanced_score']}
                                 for x in evaluations), key=lambda x: x['balanced_score']),
               'final_eval': {'episode': evaluations[-1]['episodes_seen'],
                              'balanced_score': evaluations[-1]['balanced_score']},
               'final_loss': {role: loss[-1][role] for role in ROLES},
               'reward_note': 'Only the bounded replay tail can be reconstructed; '
                              'the earlier per-episode rewards were not logged.'}
    (args.output / 'training-curves-summary.json').write_text(
        json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
