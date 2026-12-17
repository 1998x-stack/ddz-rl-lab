import random
import pytest
torch=pytest.importorskip("torch")
import numpy as np
from ddz_belief.dataset import generate
from ddz_belief.distribution import Belief
from ddz_belief.model import BeliefNet,conditional_nll
from ddz_belief.evaluate import evaluate,paired_nll

def test_torch_joint_matches_numpy_and_gradients(tmp_path):
    rows,_=generate(33099,"train",3,policies=("informed",))
    rows=rows[:8]
    model=BeliefNet(16)
    x=torch.tensor([r.x for r in rows])
    f=torch.tensor([r.context.free for r in rows])
    m=torch.tensor([r.context.target for r in rows])
    y=torch.tensor([[n-b for n,b in zip(r.label,r.context.fixed_left)] for r in rows])
    l=model(x)+torch.linspace(-1.,1.,15)
    loss=conditional_nll(l,f,m,y)
    expected=[Belief(r.context,v.tolist()).nll(r.label) for r,v in zip(rows,l.detach())]
    assert np.allclose(loss.detach().numpy(),expected,atol=1e-4)
    loss.mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    path=tmp_path/"model.pt"
    model.save(path)
    assert torch.equal(model(x),BeliefNet.load(path)(x))
