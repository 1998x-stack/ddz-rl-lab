"""Matched legacy/packed solver benchmark with correctness and coverage."""
import argparse
import json
from collections import defaultdict
from time import perf_counter
from ddz_core.rules import generate_plays, _all_plays
from .benchmark import generate_cases
from .partition import HandAnalyzer, PartitionBudgetExceeded
from .fast_partition import PackedPartition

def benchmark(count=2000,seed=62026,max_states=2000):
    buckets=defaultdict(list)
    for case in generate_cases(count,seed):
        h=case["hand"]
        row={}
        # Alternate order to reduce systematic warm-cache bias.
        order=("legacy","packed") if (int(case["case_id"].split("-")[-1])//20)%2==0 else ("packed","legacy")
        for name in order:
            _all_plays.cache_clear()  # isolate each solver from the other's cache
            start=perf_counter()
            try:
                if name=="legacy":
                    plan=HandAnalyzer(max_states=max_states).optimal_partition(h)
                else:
                    plan=PackedPartition(h,max_states=max_states).solve()
                rest=h
                for a in plan:
                    assert a in generate_plays(rest)
                    rest=tuple(x-y for x,y in zip(rest,a.counts))
                assert not any(rest)
                turns=len(plan)
            except PartitionBudgetExceeded:
                turns=None
            row[name]={"turns":turns,"ms":(perf_counter()-start)*1000}
        if all(v["turns"] is not None for v in row.values()):
            assert row["legacy"]["turns"]==row["packed"]["turns"]
        buckets[case["size"]].append(row)
    summary={}
    for size,rows in sorted(buckets.items()):
        paired=[r for r in rows if all(v["turns"] is not None for v in r.values())]
        summary[str(size)]={"cases":len(rows),"paired_exact":len(paired)}
        for name in ("legacy","packed"):
            times=sorted(r[name]["ms"] for r in rows)
            summary[str(size)][name]={"exact":sum(r[name]["turns"] is not None for r in rows),
                "p50_ms":times[len(times)//2],"max_ms":times[-1],
                "paired_total_ms":sum(r[name]["ms"] for r in paired)}
    return {"schema":"ddz-s02-solver-benchmark-v1","seed":seed,"cases":count,
            "max_states":max_states,"by_size":summary,
            "note":"Cold solver and core rule caches before each case/solver; order balanced within hand size; timing includes validation."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases",type=int,default=2000)
    p.add_argument("--seed",type=int,default=62026)
    p.add_argument("--max-states",type=int,default=2000)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    r=benchmark(a.cases,a.seed,a.max_states)
    with open(a.output,"x") as f:
        json.dump(r,f,indent=2)
    print(json.dumps(r))

if __name__=="__main__":
    main()
