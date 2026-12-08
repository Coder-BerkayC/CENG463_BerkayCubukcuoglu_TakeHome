"""Synthetic tests for frozen-weight diagnostics."""
import sys
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from run_mlp_landscape_diagnostics import vector,assign,perturbation,lanczos_extremes,aggregate

def test_vector_assignment_and_relative_perturbation():
    net=torch.nn.Linear(2,1,dtype=torch.float64)
    with torch.no_grad():
        net.weight.fill_(2.);net.bias.fill_(1.)
    a=vector(net);d=perturbation(net,42)
    assert torch.equal(d,perturbation(net,42))
    assert torch.linalg.vector_norm(d[:2]).item()==pytest.approx(torch.linalg.vector_norm(a[:2]).item())
    assert abs(d[-1].item())==pytest.approx(abs(a[-1].item()))
    assign(net,a+.01*d)
    assert torch.equal(vector(net),a+.01*d)
    assign(net,a)
    assert torch.equal(vector(net),a)

def test_lanczos_indefinite_quadratic():
    net=torch.nn.Linear(2,1,bias=False,dtype=torch.float64)
    def loss():
        w=net.weight.reshape(-1)
        return -.5*w[0]**2+1.5*w[1]**2
    before=vector(net)
    r=lanczos_extremes(net,loss,12,42)
    assert r["ritz_min"]==pytest.approx(-1.)
    assert r["ritz_max"]==pytest.approx(3.)
    assert r["hvp_count"]==2
    assert torch.equal(before,vector(net))

def test_aggregate_preserves_distinct_steps():
    r=aggregate([{"recipe":"a","step":0,"x":1.},{"recipe":"a","step":0,"x":3.},
                 {"recipe":"a","step":100,"x":5.}],["recipe","step"],["x"])
    assert len(r)==2 and r[0]["n"]==2 and r[0]["x_mean"]==2.
    assert r[0]["x_sd"]==pytest.approx(np.sqrt(2.))
    assert r[1]["x_mean"]==5.
