"""Optional torch learner for a normalized joint rank-count posterior."""
import math
from pathlib import Path
import torch
from torch import nn
from .features import DIM,encode
from .constraints import context
from .distribution import Belief

SCHEMA="ddz-belief-tilt-v1"

class BeliefNet(nn.Module):
    def __init__(self,hidden=64,history=True):
        super().__init__()
        self.hidden=hidden
        self.history=history
        self.net=nn.Sequential(nn.Linear(DIM,hidden),nn.ReLU(),nn.Linear(hidden,hidden),
                               nn.ReLU(),nn.Linear(hidden,15))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        return 4*torch.tanh(self.net(x))

    def predict(self,obs):
        c=context(obs)
        device=next(self.parameters()).device
        with torch.inference_mode():
            logits=self(torch.tensor(encode(obs,c,history=self.history),dtype=torch.float32,device=device))
        return Belief(c,logits.cpu().tolist())

    def save(self,path):
        torch.save({"schema":SCHEMA,"hidden":self.hidden,"history":self.history,
                    "state_dict":self.state_dict()},path)

    @classmethod
    def load(cls,path,device="cpu"):
        data=torch.load(Path(path),map_location=device,weights_only=True)
        if data["schema"]!=SCHEMA:
            raise ValueError("unsupported belief schema")
        model=cls(data["hidden"],data["history"]).to(device)
        model.load_state_dict(data["state_dict"],strict=True)
        return model.eval()

def conditional_nll(logits,free,target,chosen):
    """Exact differentiable log partition; batched 0..20 left-card totals."""
    if logits.ndim!=2 or logits.shape[1]!=15 or free.shape!=logits.shape or chosen.shape!=logits.shape:
        raise ValueError("bad batch shapes")
    if not bool(((free>=0)&(free<=4)&(chosen>=0)&(chosen<=free)).all()) or not bool((chosen.sum(1)==target).all()) or not bool(((target>=0)&(target<=20)).all()):
        raise ValueError("infeasible labels")
    # Finite sentinel avoids NaN gradients from logsumexp(-inf,...,-inf).
    sentinel=-1e9
    table=logits.new_full((5,5),sentinel)
    for f in range(5):
        for k in range(f+1):
            table[f,k]=math.log(math.comb(f,k))
    logw=table[free]+logits.unsqueeze(-1)*torch.arange(5,device=logits.device)
    dp=logits.new_full((logits.shape[0],21),sentinel)
    dp[:,0]=0.
    for i in range(15):
        shifted=[dp+logw[:,i,0,None]]
        for k in range(1,5):
            shifted.append(torch.cat([dp.new_full((dp.shape[0],k),sentinel),
                                      dp[:,:21-k]+logw[:,i,k,None]],1))
        dp=torch.logsumexp(torch.stack(shifted,dim=0),dim=0)
    z=dp.gather(1,target[:,None]).squeeze(1)
    score=logw.gather(2,chosen.unsqueeze(-1)).squeeze(-1).sum(1)
    return z-score
