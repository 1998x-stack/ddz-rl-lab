"""Train public-only belief models; compare uniform, state-only and history."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import torch
from ddz_belief.dataset import generate
from ddz_belief.features import BASE_DIM
from ddz_belief.model import BeliefNet,conditional_nll
from ddz_belief.evaluate import evaluate,paired_nll
from ddz_data.seeds import SeedManifest

def tensors(rows,history,device):
    x=torch.tensor([r.x for r in rows],dtype=torch.float32,device=device)
    if not history:
        x[:,BASE_DIM:]=0
    return (x,torch.tensor([r.context.free for r in rows],device=device),
            torch.tensor([r.context.target for r in rows],device=device),
            torch.tensor([[n-b for n,b in zip(r.label,r.context.fixed_left)] for r in rows],device=device))

def run(output,run_id=33026,train_games=100,dev_games=30,epochs=5,hidden=64,batch=128,device="cpu"):
    if min(train_games,dev_games,epochs,hidden,batch)<1 or dev_games<2:
        raise ValueError("positive budgets, >=2 development games")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    train,tm=generate(run_id,"train",train_games)
    dev,dm=generate(run_id,"development",dev_games)
    # Out-of-policy probe: reasonable uses random bids, unlike informed.
    shift,sm=generate(run_id,"development",dev_games,policies=("reasonable",),offset=100000)
    assert not ({r.deal for r in train}&{r.deal for r in dev+shift})
    metrics={"uniform":{"development":evaluate(dev),"policy_shift":evaluate(shift)}}
    for name,history in (("state",False),("history",True)):
        torch.manual_seed(run_id)
        model=BeliefNet(hidden,history).to(device)
        opt=torch.optim.Adam(model.parameters(),lr=.001)
        x,f,m,y=tensors(train,history,device)
        losses=[]
        start=perf_counter()
        for _ in range(epochs):
            total=0.
            for idx in torch.randperm(len(x),device=device).split(batch):
                loss=conditional_nll(model(x[idx]),f[idx],m[idx],y[idx]).mean()
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("nonfinite belief loss")
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                opt.step()
                total+=float(loss.detach())*len(idx)
            losses.append(total/len(x))
        path=output/(name+".pt")
        model.eval()
        model.save(path)
        metrics[name]={"train_nll":losses,"seconds":perf_counter()-start,
            "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "development":evaluate(dev,model),"policy_shift":evaluate(shift,model)}
    contrasts={}
    for split in ("development","policy_shift"):
        contrasts[split]={f"{a}-{b}":paired_nll(metrics[a][split],metrics[b][split],seed=run_id)
                          for a,b in (("state","uniform"),("history","uniform"),("history","state"))}
    report={"schema":"ddz-belief-pilot-v1","manifest":SeedManifest(run_id).describe(),
            "training":tm,"development":dm,"policy_shift":sm,"metrics":metrics,"contrasts":contrasts,
            "config":{"epochs":epochs,"hidden":hidden,"batch":batch,"device":device},
            "note":"One training seed; final epoch fixed in advance; development only, no competitive claim."}
    with (output/"report.json").open("x") as f:
        json.dump(report,f,indent=2)
    print(json.dumps({"schema":report["schema"],"training":tm,"development":dm,"policy_shift":sm,
        "scores":{k:{s:v[s]["groups"]["all"] for s in ("development","policy_shift")} for k,v in metrics.items()},
        "contrasts":contrasts}))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True)
    p.add_argument("--run-id",type=int,default=33026)
    p.add_argument("--train-games",type=int,default=100)
    p.add_argument("--dev-games",type=int,default=30)
    p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--hidden",type=int,default=64)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    run(a.output,a.run_id,a.train_games,a.dev_games,a.epochs,a.hidden,a.batch,a.device)
if __name__=="__main__":
    main()
