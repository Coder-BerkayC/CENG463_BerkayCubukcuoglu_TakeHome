"""Synthetic tests only; no access to actual prepared data or real ledger."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from cv_engine import digest,folds
from experiment_control import PreflightError
from fit_ledger import FitLedger
from grid_controller import audit_existing,GridPaused
from model_factory import specs
from round2_factory import make_round2_pipeline
from mlp_epoch_engine import train_monitor as historical_monitor,inner_indices
from mlp_sensitivity_engine import (load_sensitivity_plan,partitions,build_sensitivity_index,
    make_network,weight_square,train_monitor,evaluate_sensitivity_fold,read_model,model_path,predict_snapshot)
from mlp_sensitivity_controller import audit_models,run_sensitivity_study
from mlp_split_audit import split_audit

SPECS=specs(ROOT)


def fixture():
    _,entries=load_sensitivity_plan(ROOT)
    rng=np.random.default_rng(42)
    X=rng.normal(size=(40,4))
    y=2*X[:,0]+X[:,1]+rng.normal(0,.1,40)
    return entries,{"ccpp":(X,y,np.arange(40))},{"ccpp":{"fixture":"sensitivity"}}


def short(stages):
    return {k:{**c,"epoch_policy":{**c["epoch_policy"],"max_epochs":2,"patience":1}}
            for k,c in stages.items()}


def test_plan_one_factor_and_560_unique_fit_keys():
    entries,pools,prov=fixture()
    counts={}
    for stages in entries.values():
        c=stages["monitor"];q=c["sensitivity"];axis=q["axis"]
        counts[axis]=counts.get(axis,0)+1
        changes=[q["l2_lambda"]!=0,q["dropout"]!=0,c["params"]["weight_decay"]!=0,
                 q["fraction"]!=1.,q["outer_seed"]!=42 or q["inner_seed"]!=42]
        assert sum(changes)==1
        assert c["params"]["lr"]==.003 and c["params"]["batch_size"]==64
    assert counts=={"explicit_L2":8,"dropout":8,"AdamW_weight_decay":4,
                    "available_training_data":4,"split_seed_diagnostic":4}
    index=build_sensitivity_index([c for s in entries.values() for c in s.values()],SPECS,pools,prov)
    assert len(index)==len(set(index.values()))==560


def test_split_seeds_nested_subsets_and_baseline_order():
    entries,pools,_=fixture()
    X,y,_=pools["ccpp"]
    c=entries["SENS_01"]["monitor"]
    original,cv=folds(X,y,False)[0]
    opt,mon=inner_indices(original,cv)
    tr,va,a,b=partitions(c,X,y,0)
    for p,q in [(tr,original),(va,cv),(a,opt),(b,mon)]:
        assert np.array_equal(p,q)
    sub=[]
    for fraction in (.5,.75,1.):
        q={**c,"sensitivity":{**c["sensitivity"],"fraction":fraction}}
        t,v,o,m=partitions(q,X,y,0)
        assert np.array_equal(v,cv)
        assert not(set(t)&set(v)) and set(o)|set(m)==set(t)
        sub.append(set(t))
    assert sub[0]<sub[1]<sub[2]
    q={**c,"sensitivity":{**c["sensitivity"],"inner_seed":123}}
    t,v,o,m=partitions(q,X,y,0)
    assert np.array_equal(v,cv) and not np.array_equal(m,mon)
    q={**c,"sensitivity":{**c["sensitivity"],"outer_seed":123}}
    assert not np.array_equal(partitions(q,X,y,0)[1],cv)


def test_l2_excludes_bias_and_dropout_eval_is_deterministic():
    entries,_,_=fixture()
    c=entries["SENS_09"]["monitor"]
    model=make_round2_pipeline(c,SPECS).named_steps["model"]
    torch.manual_seed(42)
    net=make_network(model,c,torch)
    assert len([m for m in net.modules() if isinstance(m,torch.nn.Dropout)])==2
    norm=weight_square(net).item()
    with torch.no_grad():
        for layer in net.modules():
            if isinstance(layer,torch.nn.Linear):layer.bias.add_(100.)
    assert weight_square(net).item()==norm
    x=torch.ones((20,4),dtype=torch.float64)
    net.train()
    assert not torch.equal(net(x),net(x))
    net.eval()
    assert torch.equal(net(x),net(x))


def test_zero_penalty_control_matches_original_epoch_monitor():
    entries,pools,_=fixture()
    c=short(entries["SENS_01"])["monitor"]
    c={**c,"sensitivity":{**c["sensitivity"],"l2_lambda":0.}}
    X,y,ids=pools["ccpp"]
    _,_,opt,mon=partitions(c,X,y,0)
    a,diag=train_monitor(c,SPECS,X,y,opt,mon,ids,emit=lambda _:None)
    b,old=historical_monitor({k:v for k,v in c.items() if k!="sensitivity"},SPECS,X,y,opt,mon,ids,emit=lambda _:None)
    assert a["state_dict"]==b["state_dict"]
    assert diag["best_epoch"]==old["best_epoch"]
    assert [h["monitor_mse"] for h in diag["history"]]==[h["monitor_mse"] for h in old["history"]]


def test_every_recipe_monitor_refit_replay(tmp_path):
    entries,pools,prov=fixture()
    ledger=FitLedger(tmp_path/"ledger.json",cap=None)
    X,y,ids=pools["ccpp"]
    for stages in entries.values():
        stages=short(stages)
        m=evaluate_sensitivity_fold(stages["monitor"],SPECS,X,y,ids,0,ledger,tmp_path/"folds",provenance=prov["ccpp"])
        r=evaluate_sensitivity_fold(stages["refit"],SPECS,X,y,ids,0,ledger,tmp_path/"folds",provenance=prov["ccpp"])
        assert m["score_scope"]=="inner_monitor" and r["score_scope"]=="outer_cv"
        assert not(set(m["score_row_ids"])&set(r["score_row_ids"]))
        assert r["epoch_diagnostics"]["best_epoch"]==m["epoch_diagnostics"]["best_epoch"]
        val=read_model(model_path(tmp_path/"folds",r["key"]),r["model_checksum"])
        assert np.array_equal(predict_snapshot(val,X[r["score_row_ids"]],SPECS),np.asarray(r["predictions"]))
        assert evaluate_sensitivity_fold(stages["refit"],SPECS,X,y,ids,0,ledger,tmp_path/"folds",provenance=prov["ccpp"])==r
    assert ledger.summary()["attempts"]==56


def test_parallel_resume_and_split_audit(tmp_path):
    entries,pools,prov=fixture()
    stages=short(entries["SENS_01"])
    index=build_sensitivity_index(list(stages.values()),SPECS,pools,prov)
    paused=False
    def emit(line):
        nonlocal paused
        if line.startswith("SENS_PROGRESS "):paused=True
    with pytest.raises(GridPaused):
        run_sensitivity_study({"SENS_01":stages},SPECS,pools,prov,tmp_path,index,set(),
                              workers=2,should_stop=lambda:paused,emit=emit)
    done=audit_existing(tmp_path,index,cap=None)
    assert len(done)==2
    audit_models(tmp_path,done)
    result=run_sensitivity_study({"SENS_01":stages},SPECS,pools,prov,tmp_path,index,done,workers=2,emit=lambda _:None)
    assert result["new_fits"]==20
    done=audit_existing(tmp_path,index,cap=None)
    audit_models(tmp_path,done)
    assert FitLedger(tmp_path/"ledger.json",cap=None).summary()["attempts"]==20
    audit=split_audit(tmp_path,pools["ccpp"],[])
    assert audit["n"]==40 and len(audit["folds"])==30
    assert audit["duplicate_predictor_groups"]==0
