"""Inspect hand partitions and lead-action impact, offline."""
import argparse
import json
from dataclasses import asdict

from ddz_core.cards import counts_from_ranks
from ddz_core.rules import generate_plays
from .partition import HandAnalyzer

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranks", nargs="+", help="3 4 ... 10 J Q K A 2 SJ BJ")
    parser.add_argument("--max-states", type=int, default=100000)
    parser.add_argument("--all-actions", action="store_true")
    args = parser.parse_args()
    hand = counts_from_ranks(*args.ranks)
    analyzer = HandAnalyzer(max_states=args.max_states)
    plan = analyzer.optimal_partition(hand)
    result = {"min_turns": len(plan), "partition": [a.to_dict() for a in plan],
              "note": "Free-lead structural optimum, not a win-rate estimate"}
    if args.all_actions:
        result["actions"] = [{"action": a.to_dict(), **asdict(analyzer.action_impact(hand, a))}
                             for a in generate_plays(hand, config=analyzer.rules)]
        result["actions"].sort(key=lambda x: x["extra_turns"])
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
