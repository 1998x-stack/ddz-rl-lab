"""Reproducible stratified synthetic hands; report exact coverage and latency."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
import random
from time import perf_counter
from ddz_core.cards import cards_to_counts, counts_from_ranks
from ddz_core.rules import generate_plays, RuleConfig
from .partition import HandAnalyzer, PartitionBudgetExceeded

GOLDEN = [
    (("3","3","4","4","5","5","A","2"), 3),
    (("3","4","5","6","7"), 1),
    (("3","3","3","4","4","4","5","6"), 1),
    (("SJ","BJ"), 1),
    (("3","5","7","9","J"), 5),
    (("3","3","3","3","4","5"), 1),
]

def generate_cases(count, seed):
    if type(count) is not int or count < 1:
        raise ValueError("positive case count required")
    rng = random.Random(seed)
    # Round-robin sizes, uniform physical deals conditional on size.
    for i in range(count):
        size = 1 + i % 20
        yield {"case_id": f"synthetic-{i:06d}", "size": size,
               "hand": cards_to_counts(rng.sample(range(54), size))}

def run_benchmark(count=2000, seed=62026, max_states=20000):
    rules = RuleConfig()
    a = HandAnalyzer(rules, max_states=max_states)
    golden = []
    for ranks, expected in GOLDEN:
        actual = a.min_turns(counts_from_ranks(*ranks))
        golden.append({"ranks": ranks, "expected": expected, "actual": actual,
                       "passed": actual == expected})
    rows = []
    for case in generate_cases(count, seed):
        h = case["hand"]
        a.clear_cache()  # cold per-hand solver cache; core generator has its own cache
        start = perf_counter()
        try:
            plan = a.optimal_partition(h)
            turns = len(plan)
            status = "exact"
            # Every returned plan must consume the hand exactly.
            rest = h
            for action in plan:
                assert action in generate_plays(rest, config=rules)
                rest = tuple(x-y for x,y in zip(rest,action.counts))
            assert not any(rest)
        except PartitionBudgetExceeded:
            turns, status = None, "budget_exceeded"
        rows.append({**case,"turns": turns,"status":status,
                     "elapsed_ms": (perf_counter()-start)*1000})
    by_size = {}
    for size in range(1,21):
        group = [r for r in rows if r["size"] == size]
        if group:
            times = sorted(r["elapsed_ms"] for r in group)
            by_size[str(size)] = {"count":len(group),"exact":sum(r["status"]=="exact" for r in group),
                                  "p50_ms":times[len(times)//2],"max_ms":times[-1]}
    return {"schema":"ddz-hand-benchmark-v1","seed":seed,"rules":asdict(rules),
            "max_states":max_states,"golden":golden,"counts":dict(Counter(r["status"] for r in rows)),
            "by_size":by_size,"cases":rows,
            "note":"Synthetic hands; coverage is not competitive strength. Latency includes plan validation."}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases",type=int,default=2000)
    p.add_argument("--seed",type=int,default=62026)
    p.add_argument("--max-states",type=int,default=20000)
    p.add_argument("--output",required=True)
    args = p.parse_args()
    report = run_benchmark(args.cases,args.seed,args.max_states)
    with open(args.output,"x",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!="cases"}))
    if not all(g["passed"] for g in report["golden"]):
        raise SystemExit(1)

if __name__ == "__main__":
    main()
