"""Synthetic scheduler, objective and exact optimizer-state continuation checks."""
import sys
from pathlib import Path
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from run_mlp_lbfgs_benchmark import adaptive_step,ideal_loss,atomic_checkpoint

CFG={"patience":10,"factor":.5,"min_lr":1e-6,"relative_improvement":1e-6,"absolute_improvement":1e-10}
LOSS={"rmse_bounds":[3.990160802946053,4.39098639574109],
      "gap_bounds":[.2104175516106297,.5978220586269356]}

def test_plateau_halves_lr_only_after_ten_steps():
    state={"best":1.,"bad_steps":0}
    lr=1.
    for i in range(9):
        state,lr,reduced=adaptive_step(state,1.,lr,CFG)
        assert lr==1. and not reduced
    state,lr,reduced=adaptive_step(state,1.,lr,CFG)
    assert lr==.5 and reduced and state["bad_steps"]==0
    state,lr,reduced=adaptive_step(state,.9,lr,CFG)
    assert state=={"best":.9,"bad_steps":0} and lr==.5 and not reduced
    for i in range(210):
        state,lr,reduced=adaptive_step(state,.9,lr,CFG)
    assert lr==CFG["min_lr"]

def test_objective_gradients_and_guard():
    t=torch.tensor(3.75,dtype=torch.float64,requires_grad=True)
    p=torch.tensor(4.08,dtype=torch.float64,requires_grad=True)
    loss=ideal_loss(t,p,3.75,LOSS)
    loss.backward()
    assert loss.item()>0 and p.grad.item()>0 and t.grad.item()<0
    assert ideal_loss(torch.tensor(3.75),torch.tensor(3.9),3.75,LOSS).item()==0
    assert ideal_loss(torch.tensor(4.1),torch.tensor(3.9),3.75,LOSS).item()>0

def test_lbfgs_checkpoint_exact_continuation(tmp_path):
    def build():
        m=torch.nn.Linear(2,1,dtype=torch.float64)
        with torch.no_grad():
            m.weight.copy_(torch.tensor([[.3,.1]],dtype=torch.float64))
            m.bias.fill_(.2)
        o=torch.optim.LBFGS(m.parameters(),lr=.5,max_iter=1,max_eval=25,history_size=5,
                           line_search_fn="strong_wolfe",tolerance_grad=0,tolerance_change=0)
        return m,o
    x=torch.tensor([[1.,2.],[2.,-1.],[.5,.3]],dtype=torch.float64)
    y=torch.tensor([[2.],[.5],[1.]],dtype=torch.float64)
    def step(m,o):
        def closure():
            o.zero_grad(set_to_none=True)
            loss=(m(x)-y).square().mean()
            loss.backward()
            return loss
        o.step(closure)
    m,o=build()
    for _ in range(3):
        step(m,o)
    path=tmp_path/"saved.pt"
    atomic_checkpoint(path,{"model":m.state_dict(),"optimizer":o.state_dict()})
    saved=torch.load(path,map_location="cpu",weights_only=True)
    n,p=build()
    n.load_state_dict(saved["model"]); p.load_state_dict(saved["optimizer"])
    for _ in range(3):
        step(m,o);step(n,p)
    for a,b in zip(m.parameters(),n.parameters()):
        assert torch.equal(a,b)
