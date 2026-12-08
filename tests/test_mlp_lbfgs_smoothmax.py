"""Synthetic checks for train-only groups and active smoothmax gradient."""
import sys
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from run_mlp_lbfgs_smoothmax import make_groups,smoothmax,gradient_check

def test_groups_cover_only_original_training():
    tr=np.arange(100); cv=np.arange(100,120)
    g=make_groups(tr,cv)
    assert sorted(np.concatenate(g).tolist())==tr.tolist()
    assert [len(x) for x in g]==[34,33,33]
    assert all(np.array_equal(a,b) for a,b in zip(g,make_groups(tr,cv)))
    with pytest.raises(ValueError):
        make_groups(tr,np.arange(99,120))

def test_smoothmax_baseline_positive_derivatives():
    baseline=torch.tensor([14.,15.,16.],dtype=torch.float64)
    mse=baseline.clone().requires_grad_()
    loss=smoothmax(mse,baseline,5)
    loss.backward()
    assert loss.item()==pytest.approx(1.)
    assert torch.allclose(mse.grad,1/(3*baseline))
    worse=torch.tensor([14.,30.,16.],dtype=torch.float64,requires_grad=True)
    smoothmax(worse,baseline,5).backward()
    assert (worse.grad*baseline).argmax().item()==1

def test_gradient_gate_and_active_lbfgs_step():
    net=torch.nn.Linear(1,1,dtype=torch.float64)
    with torch.no_grad():
        net.weight.fill_(.2);net.bias.fill_(.1)
    x=torch.tensor([[1.],[2.],[3.],[4.],[5.],[6.]],dtype=torch.float64)
    y=2*x+1
    def risks():
        return torch.stack([(net(a)-b).square().mean() for a,b in zip(x.chunk(3),y.chunk(3))])
    initial=risks().detach()
    def objective(): return smoothmax(risks(),initial,5)
    before=torch.nn.utils.parameters_to_vector(net.parameters()).detach().clone()
    report=gradient_check(net,objective,{"min_norm":1e-10,"central_difference_steps":[1e-5,1e-6,1e-7],"relative_tolerance":1e-3,"absolute_tolerance":1e-7})
    assert report["weights_restored"]
    assert torch.equal(before,torch.nn.utils.parameters_to_vector(net.parameters()).detach())
    opt=torch.optim.LBFGS(net.parameters(),lr=1,max_iter=1,max_eval=25,line_search_fn="strong_wolfe",tolerance_grad=0,tolerance_change=0)
    def closure():
        opt.zero_grad(set_to_none=True)
        loss=objective(); loss.backward(); return loss
    opt.step(closure)
    assert objective().item()<1.
    assert not torch.equal(before,torch.nn.utils.parameters_to_vector(net.parameters()).detach())
