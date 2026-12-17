"""Offline structural diagnostics on verified completed replays.

Signals, not expert labels: a costly split can win control or help a teammate.
Only missed immediate finishes are certified local errors. PASS is not a
partition action; never compare its structural cost to a PLAY.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
import os
from pathlib import Path
from ddz_core.actions import Action, ActionKind
from ddz_core.engine import GameEngine, replay
from ddz_core.roles import role_for_observation
from ddz_core.state import Phase
from ddz_hand import HandAnalyzer, PartitionBudgetExceeded
from .play_audit import audit_replay, MAX_REPLAY_BYTES

def audit_hand_replay(record, *, game_id="unknown", max_states=20000, example_limit=30):
    verified = replay(record)
    if record.get("terminated") is not True or record.get("truncated") is not False or verified.state.winner is None or record.get("winner") != verified.state.winner.value:
        raise ValueError("requires verified complete replay")
    engine = GameEngine(record["seed"], verified.rules)
    analyzer = HandAnalyzer(verified.rules, max_states=max_states)
    roles = defaultdict(Counter)
    examples = []
    for step, data in enumerate(record["actions"]):
        action = Action.from_dict(data)
        obs = engine.observe(engine.state.current_seat, event_limit=16)
        if obs.phase == Phase.PLAY:
            role = role_for_observation(obs)
            c = roles[role]
            c["decisions"] += 1
            plays = [a for a in obs.legal_actions if a.kind == ActionKind.PLAY]
            if action.kind == ActionKind.PLAY:
                c["play_actions"] += 1
                try:
                    # A single shared state budget for ALL currently legal plays.
                    impacts = analyzer.compare_actions(obs.own_counts, plays)
                    alternatives = list(zip(plays, impacts))
                    chosen = impacts[plays.index(action)]
                    best, impact = min(alternatives,key=lambda pair: pair[1].extra_turns)
                except PartitionBudgetExceeded:
                    c["budget_exceeded"] += 1
                else:
                    c["exact_compared"] += 1
                    c["extra_turns_sum"] += chosen.extra_turns
                    gap = chosen.extra_turns - impact.extra_turns
                    if chosen.extra_turns:
                        c["structure_loss_review"] += 1
                    if gap > 0:
                        c["avoidable_structure_loss_review"] += 1
                        if len(examples) < example_limit:
                            examples.append({"game_id":game_id,"step":step,"role":role,
                                "hand":obs.own_counts,"chosen":action.to_dict(),
                                "alternative":best.to_dict(),"chosen_impact":asdict(chosen),
                                "alternative_impact":asdict(impact),"gap":gap,
                                "opponent_remaining":list(obs.remaining_counts),
                                "label":"structural_signal_only"})
        engine.step(action)
    if engine.state_digest() != verified.state_digest():
        raise ValueError("reconstruction mismatch")
    tactical = audit_replay(record,game_id=game_id,example_limit=example_limit)
    return {"game_id":game_id,"winner":verified.state.winner.value,
            "model_ids":record.get("model_ids"),"model_sha256":record.get("model_sha256"),
            "rules":asdict(verified.rules),"roles":{k:dict(v) for k,v in roles.items()},
            "structural_examples":examples,"tactical":tactical}

def audit_directory(directory, *, max_states=20000, example_limit=30):
    directory = Path(directory)
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError("unsafe or missing replay directory")
    paths = sorted(directory.glob("*.json"))
    if not paths or len(paths)>10000:
        raise ValueError("requires 1..10000 replay files")
    rows=[]
    aggregate=defaultdict(Counter)
    affected=Counter()
    tactical=Counter()
    seen=set()
    cohort=None
    for p in paths:
        if p.is_symlink() or p.stat().st_size>MAX_REPLAY_BYTES:
            raise ValueError(f"unsafe replay {p.name}")
        record=json.loads(p.read_text())
        key=(record["seed"],json.dumps(record["rules"],sort_keys=True))
        if key in seen:
            raise ValueError("duplicate initial seed/rules in audit cohort")
        seen.add(key)
        identity = (key[1], json.dumps(record.get("model_ids")), json.dumps(record.get("model_sha256")), record.get("random_bidding"))
        if cohort is None:
            cohort = identity
        elif cohort != identity:
            raise ValueError("mixed rules/model/bidding cohort; audit separately")
        r=audit_hand_replay(record,game_id=p.stem,max_states=max_states,example_limit=example_limit)
        rows.append(r)
        for role, counts in r["roles"].items():
            aggregate[role].update(counts)
            if counts.get("avoidable_structure_loss_review",0):
                affected[role]+=1
        tactical.update(r["tactical"]["flags"])
    return {"schema":"ddz-hand-audit-v1","completed_games":len(rows),
            "roles":{k:dict(v) for k,v in aggregate.items()},"affected_games_by_role":dict(affected),
            "tactical_flags":dict(tactical),"games":rows,
            "max_states_per_comparison":max_states,
            "note":"Structural findings are not strategic errors; exact coverage denominator excludes budget failures."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay-dir",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--max-states",type=int,default=20000)
    p.add_argument("--example-limit",type=int,default=30)
    args=p.parse_args()
    if args.example_limit<0:
        p.error("example limit must be nonnegative")
    report=audit_directory(args.replay_dir,max_states=args.max_states,example_limit=args.example_limit)
    fd=os.open(args.output,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,"w") as f:
        json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!="games"}))

if __name__=="__main__":
    main()
