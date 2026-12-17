"""Proper scoring and deal-clustered descriptive comparisons."""
from collections import defaultdict
from statistics import mean
import random
import numpy as np
from .distribution import Belief

def evaluate(rows,model=None):
    if model is not None:
        import torch
        from .features import BASE_DIM
        x=np.array([r.x for r in rows],dtype=np.float32)
        if not model.history:
            x[:,BASE_DIM:]=0
        with torch.inference_mode():
            logits=model(torch.from_numpy(x).to(next(model.parameters()).device)).cpu().numpy()
    else:
        logits=[None]*len(rows)
    groups=defaultdict(list)
    calibration=np.zeros((10,3))
    for row,l in zip(rows,logits):
        b=Belief(row.context,l)
        p=b.marginals()[0]
        y=np.array(row.label)
        onehot=np.eye(5)[y]
        # Both seats are complements; score left once to avoid duplicate counts.
        active=np.array(row.context.free)>0
        target=(y>0).astype(float)
        present=1-p[:,0]
        brier=float(np.mean((present[active]-target[active])**2)) if active.any() else 0.
        for prob,truth in zip(present[active],target[active]):
            bucket=min(9,int(max(0.,prob)*10))
            calibration[bucket]+=(1,prob,truth)
        expected=p@np.arange(5)
        item={"nll":b.nll(row.label),"rank_count_brier":float(np.mean(np.sum((p-onehot)**2,axis=1))),
              "count_mae":float(np.mean(np.abs(expected-y))),"presence_brier":brier}
        groups["all"].append((row.deal,item))
        groups[row.role].append((row.deal,item))
        groups[row.policy].append((row.deal,item))
    def summary(vals):
        return {"observations":len(vals),"deals":len(set(d for d,_ in vals)),
                **{k:mean(v[k] for _,v in vals) for k in vals[0][1]}}
    by_deal=defaultdict(list)
    for d,v in groups["all"]:
        by_deal[d].append(v["nll"])
    return {"groups":{k:summary(v) for k,v in groups.items()},
            "calibration":[{"count":int(n),"mean_predicted":float(p/n),"observed":float(y/n)} if n else {"count":0}
                           for n,p,y in calibration],
            "deal_nll":{str(d):mean(v) for d,v in by_deal.items()}}

def paired_nll(a,b,seed=1,draws=2000):
    keys=sorted(a["deal_nll"])
    if keys!=sorted(b["deal_nll"]) or len(keys)<2:
        raise ValueError("matched distinct deals required")
    differences=[a["deal_nll"][k]-b["deal_nll"][k] for k in keys]
    rng=random.Random(seed)
    vals=sorted(mean(rng.choices(differences,k=len(keys))) for _ in range(draws))
    return {"delta":mean(differences),"ci":[vals[int(.025*draws)],vals[min(draws-1,int(.975*draws))]],
            "deals":len(keys),"note":"negative favors first model; conditional on trained checkpoint; deal-weighted bootstrap"}
