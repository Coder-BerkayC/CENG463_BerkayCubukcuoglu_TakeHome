"""Synthetic round-2 checks. No real datasets or local real ledger are used."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.base import clone
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from cv_engine import digest
from experiment_control import PreflightError
from fit_ledger import FitLedger
from grid_controller import audit_existing,build_index,GridPaused
from model_factory import specs
from round2_factory import load_round2,make_round2_pipeline,parameter_count
from round2_engine import evaluate_round2_fold
from round2_controller import path_decision,run_round2,summarize

SPECS=specs(ROOT)


def data():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(60,41))
    x[:,1]=x[:,0]
    y=np.where(np.arange(60)%2==0,"RB","NRB")
    z=rng.normal(size=(60,4))
    target=2*z[:,0]-z[:,1]+rng.normal(0,.1,60)
    return {"qsar":(x,y,np.arange(60)),"ccpp":(z,target,np.arange(60))}


def score(t,v):
    return {"objective":"accuracy","mean":v,
            "train_scalar_metrics":{"accuracy":{"mean":t}},
            "candidate_id":"anchor","fold_scores":[v]*10}


def test_round2_recipes_and_shapes():
    cfg,entries=load_round2(ROOT)
    assert len(entries)==103
    assert sum(c["dataset"]=="qsar" for c in entries.values())==60
    assert sum(c["dataset"]=="ccpp" for c in entries.values())==43
    for row in cfg["fixed_neuron_shape_experiment"]["new_shapes"]:
        assert sum(row["architecture"])==96
        assert parameter_count(row["architecture"])==row["parameters"]


def test_all_recipes_fit_synthetic_with_short_mlp_training():
    _,entries=load_round2(ROOT)
    pools=data()
    with threadpool_limits(limits=4):
        for c in entries.values():
            x,y,_=pools[c["dataset"]]
            pipe=clone(make_round2_pipeline(c,SPECS))
            if c["model"]=="mlp_regressor":
                model=pipe.named_steps["model"]
                p=c["params"]
                assert list(model.hidden_architecture)==p["hidden_architectures"]
                assert model.lr==p["lr"]
                assert model.weight_decay==p.get("weight_decay",0)
                if model.optimizer=="AdamW":
                    assert model.epochs==p.get("epochs",300)
                    assert model.batch_size==p["batch_size"]
                    model.set_params(epochs=2)
                else:
                    assert model.max_iter==200
                    model.set_params(max_iter=3)
            pipe.fit(x[:50],y[:50])
            if c["dataset"]=="qsar":
                assert np.isfinite(pipe.predict_proba(x[50:])).all()
            else:
                assert np.isfinite(pipe.predict(x[50:])).all()
            if c["model"]=="mlp_regressor":
                m=pipe.named_steps["model"]
                assert sum(p.numel() for p in m.model_.parameters())==parameter_count(
                    c["params"]["hidden_architectures"])
            if c.get("preprocessing",{}).get("kind")=="polynomial":
                recipe=c["preprocessing"]
                n=pipe.named_steps["poly"].n_output_features_
                assert n==({2:14,3:34}[recipe["degree"]] if c["dataset"]=="ccpp"
                           else 861 if recipe["interaction_only"] else 902)


@pytest.mark.parametrize("train,cv,stop,promote,reason",[
    (.94,.88,False,True,"GAP_NARROWED"),
    (.94,.87,False,True,"GAP_NARROWED"),
    (.94,.86,True,False,"JOINT_DECLINE"),
    (.86,.88,True,True,"GAP_CROSSING"),
    (.99,.86,False,False,"CONTINUE_NO_PROMOTION"),
])
def test_path_decision(train,cv,stop,promote,reason):
    anchor=score(.98,.87)
    d=path_decision(anchor,score(train,cv),anchor)
    assert (d["stop"],d["promote"],d["reason"])==(stop,promote,reason)


def test_round2_mlp_fold_and_replay(tmp_path):
    _,entries=load_round2(ROOT)
    c=entries["mlp_regressor","decay_001_epoch150"]
    # Deliberately synthetic shortened recipe, never an approved real key.
    c={**c,"params":{**c["params"],"epochs":2}}
    pools={"ccpp":data()["ccpp"]}
    prov={"ccpp":{"fixture":"round2-mlp"}}
    idx=build_index([c],SPECS,pools,prov)
    ledger=FitLedger(tmp_path/"ledger.json",cap=None)
    row=evaluate_round2_fold(c,SPECS,*pools["ccpp"],0,ledger,tmp_path/"folds",
                             provenance=prov["ccpp"])
    assert row["key"]==idx[digest(c),0]
    assert row["optimizer_diagnostics"]["epochs"]==2
    assert row["optimizer_diagnostics"]["weight_decay"]==.001
    assert row["optimizer_diagnostics"]["trainable_parameters"]==2433
    assert len(row["optimizer_diagnostics"]["loss_history_standardized"])==2
    assert evaluate_round2_fold(c,SPECS,*pools["ccpp"],0,ledger,tmp_path/"folds",
                               provenance=prov["ccpp"])==row
    assert ledger.summary()["attempts"]==1


def test_parallel_pause_resume_and_ordered_skip(tmp_path):
    # Deliberately high synthetic anchor guarantees joint decline for a
    # shallow tree on alternating labels, without touching real data.
    _,all_entries=load_round2(ROOT)
    a=all_entries["decision_tree","depth_4"]
    b=all_entries["decision_tree","depth_5"]
    entries={("decision_tree","first"):a,("decision_tree","second"):b}
    cfg={"rules":{"ordered_regularization":{"paths":[
        {"family":"decision_tree","axis":"synthetic","steps":["first","second"]}]}}}
    pools={"qsar":data()["qsar"]}
    prov={"qsar":{"fixture":"round2-stop"}}
    index=build_index(list(entries.values()),SPECS,pools,prov)
    prior={"decision_tree":score(1.,1.)}
    ledger=FitLedger(tmp_path/"ledger.json",cap=None)
    stopped=False
    def pause(line):
        nonlocal stopped
        if line.startswith("ROUND2_PROGRESS "):
            stopped=True
    with pytest.raises(GridPaused):
        run_round2(cfg,entries,SPECS,pools,prov,tmp_path,index,set(),prior,
                   workers=2,should_stop=lambda:stopped,emit=pause)
    done=audit_existing(tmp_path,index,cap=None)
    assert len(done)==2
    result=run_round2(cfg,entries,SPECS,pools,prov,tmp_path,index,done,prior,
                      workers=2,emit=lambda _:None)
    assert result["candidate_count"]==1
    assert result["skipped_candidate_count"]==1
    assert result["completed_cv_fits"]==10
    assert ledger.summary()["attempts"]==10
    done=audit_existing(tmp_path,index,cap=None)
    assert run_round2(cfg,entries,SPECS,pools,prov,tmp_path,index,done,prior,
                      workers=2,emit=lambda _:None)==result
    assert ledger.summary()["attempts"]==10
