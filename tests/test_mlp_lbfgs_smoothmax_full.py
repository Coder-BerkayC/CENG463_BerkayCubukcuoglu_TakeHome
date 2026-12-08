"""Synthetic continuation-state and training-only tensor checks."""
import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from run_mlp_lbfgs_smoothmax_full import tensors, identical
from run_mlp_lbfgs_smoothmax import smoothmax, make_groups
from run_mlp_lbfgs_benchmark import adaptive_step, atomic_checkpoint


def test_full_tensors_only_selected_indices():
    X=np.arange(24,dtype=float).reshape(6,4);y=np.arange(6,dtype=float)
    value={"feature_mean":[0.,1.,2.,3.],"feature_scale":[2.,2.,2.,2.],
           "target_mean":1.,"target_scale":2.}
    xx,yy=tensors(X,y,value,np.array([0,3,4]))
    assert torch.equal(xx,torch.tensor([[0.]*4,[6.]*4,[8.]*4],dtype=torch.float64))
    assert torch.equal(yy,torch.tensor([-.5,1.,1.5],dtype=torch.float64))


def test_smoothmax_resume_preserves_curvature_and_schedule(tmp_path):
    x=torch.arange(1,10,dtype=torch.float64).reshape(-1,1)/9
    y=2*x+1
    groups=make_groups(np.arange(9),np.arange(9,12))
    cfg={"patience":10,"factor":.5,"min_lr":1e-6,"relative_improvement":1e-6,"absolute_improvement":1e-10}
    def build():
        net=torch.nn.Linear(1,1,dtype=torch.float64)
        with torch.no_grad():
            net.weight.fill_(.2);net.bias.fill_(.1)
        opt=torch.optim.LBFGS(net.parameters(),lr=1,max_iter=1,max_eval=25,history_size=5,
            line_search_fn="strong_wolfe",tolerance_grad=0,tolerance_change=0)
        return net,opt
    m,o=build()
    def risks(net):
        return torch.stack([(net(x[g])-y[g]).square().mean() for g in groups])
    initial=risks(m).detach().clone()
    def advance(net,opt,state,n):
        for _ in range(n):
            def closure():
                opt.zero_grad(set_to_none=True)
                loss=smoothmax(risks(net),initial,5);loss.backward();return loss
            opt.step(closure)
            state,lr,_=adaptive_step(state,float(smoothmax(risks(net),initial,5).detach()),
                                        opt.param_groups[0]["lr"],cfg)
            opt.param_groups[0]["lr"]=lr
        return state
    state=advance(m,o,{"best":1.,"bad_steps":0},5)
    p=tmp_path/"resume.pt"
    atomic_checkpoint(p,{"net":m.state_dict(),"optimizer":o.state_dict(),"scheduler":state})
    saved=torch.load(p,map_location="cpu",weights_only=True)
    n,q=build();n.load_state_dict(saved["net"]);q.load_state_dict(saved["optimizer"])
    assert identical(o.state_dict(),q.state_dict())
    s1=advance(m,o,state,15);s2=advance(n,q,saved["scheduler"],15)
    assert identical(m.state_dict(),n.state_dict())
    assert identical(o.state_dict(),q.state_dict()) and s1==s2
