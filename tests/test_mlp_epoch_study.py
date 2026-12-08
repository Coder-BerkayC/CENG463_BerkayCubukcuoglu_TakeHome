"""Synthetic epoch-study checks; no real datasets, ledger, or models touched."""
import json
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from cv_engine import digest,folds
from experiment_control import PreflightError
from fit_ledger import FitLedger
from grid_controller import audit_existing,build_index,GridPaused
from model_factory import specs
from mlp_epoch_engine import (load_epoch_plan,StopTracker,inner_indices,
    evaluate_epoch_fold,model_path,read_model,predict_snapshot)
from mlp_epoch_controller import run_epoch_study,audit_models,aligned_curves

SPECS=specs(ROOT)


def fixture():
    _,entries=load_epoch_plan(ROOT)
    rid="ES_01"
    stages={k:{**c,"epoch_policy":{**c["epoch_policy"],"max_epochs":2,
                                   "patience":1}} for k,c in entries[rid].items()}
    rng=np.random.default_rng(42)
    x=rng.normal(size=(40,4))
    y=2*x[:,0]-x[:,1]+rng.normal(0,.1,40)
    pools={"ccpp":(x,y,np.arange(40))}
    prov={"ccpp":{"fixture":"epoch-study-synthetic"}}
    index=build_index(list(stages.values()),SPECS,pools,prov)
    return {rid:stages},pools,prov,index


def test_epoch_plan_covers_29_recipes_and_deduplicates_epochs():
    cfg,entries=load_epoch_plan(ROOT)
    assert len(entries)==29
    assert len({digest(c) for stages in entries.values() for c in stages.values()})==58
    assert cfg["accounting"]["new_total"]==580
    assert all("epochs" not in c["params"] for s in entries.values() for c in s.values())


def test_patience_separate_from_absolute_best():
    t=StopTracker(3,.1)
    assert t.update(1,1.)==(True,False)
    assert t.update(2,.95)==(True,False)
    assert t.update(3,.94)==(True,False)
    assert t.update(4,.93)==(True,True)
    assert t.best_epoch==4 and t.last_significant==1
    assert t.update(5,.93)[0] is False


def test_inner_split_reproducible_and_disjoint():
    _,pools,_,_=fixture()
    x,y,ids=pools["ccpp"]
    tr,va=folds(x,y,False)[0]
    opt,mon=inner_indices(tr,va)
    again=inner_indices(tr,va)
    assert np.array_equal(opt,again[0]) and np.array_equal(mon,again[1])
    assert not(set(opt)&set(mon))
    assert set(opt)|set(mon)==set(tr)
    assert not((set(opt)|set(mon))&set(va))


def test_monitor_refit_persistence_and_no_refit_inference(tmp_path):
    entries,pools,prov,index=fixture()
    stages=entries["ES_01"]
    ledger=FitLedger(tmp_path/"ledger.json",cap=None)
    args=(SPECS,*pools["ccpp"],0,ledger,tmp_path/"folds")
    with pytest.raises(PreflightError,match="must complete first"):
        evaluate_epoch_fold(stages["refit"],*args,provenance=prov["ccpp"])
    m=evaluate_epoch_fold(stages["monitor"],*args,provenance=prov["ccpp"])
    r=evaluate_epoch_fold(stages["refit"],*args,provenance=prov["ccpp"])
    assert m["key"]==index[digest(stages["monitor"]),0]
    assert r["key"]==index[digest(stages["refit"]),0]
    assert m["score_scope"]=="inner_monitor" and r["score_scope"]=="outer_cv"
    assert not(set(m["score_row_ids"])&set(r["score_row_ids"]))
    assert r["epoch_diagnostics"]["best_epoch"]==m["epoch_diagnostics"]["best_epoch"]
    x,y,ids=pools["ccpp"]
    value=read_model(model_path(tmp_path/"folds",r["key"]),r["model_checksum"])
    pred=predict_snapshot(value,x[r["score_row_ids"]],SPECS)
    assert np.array_equal(pred,np.asarray(r["predictions"]))
    assert evaluate_epoch_fold(stages["refit"],*args,provenance=prov["ccpp"])==r
    assert ledger.summary()["attempts"]==2
    audit_models(tmp_path,{m["key"],r["key"]})


def test_model_tampering_is_detected(tmp_path):
    entries,pools,prov,_=fixture()
    c=entries["ES_01"]["monitor"]
    ledger=FitLedger(tmp_path/"ledger.json",cap=None)
    r=evaluate_epoch_fold(c,SPECS,*pools["ccpp"],0,ledger,tmp_path/"folds",
                          provenance=prov["ccpp"])
    path=model_path(tmp_path/"folds",r["key"])
    data=json.loads(path.read_text())
    data["target_mean"]+=1
    path.write_text(json.dumps(data))
    with pytest.raises(PreflightError,match="checksum mismatch"):
        audit_models(tmp_path,{r["key"]})
    assert ledger.summary()["attempts"]==1


def test_parallel_pause_resume_and_no_duplicate_fits(tmp_path):
    entries,pools,prov,index=fixture()
    ledger=FitLedger(tmp_path/"ledger.json",cap=None)
    paused=False
    def pause(line):
        nonlocal paused
        if line.startswith("ES_PROGRESS "):
            paused=True
    with pytest.raises(GridPaused):
        run_epoch_study(entries,SPECS,pools,prov,tmp_path,index,set(),
            workers=2,should_stop=lambda:paused,emit=pause)
    done=audit_existing(tmp_path,index,cap=None)
    assert len(done)==2
    audit_models(tmp_path,done)
    result=run_epoch_study(entries,SPECS,pools,prov,tmp_path,index,done,
                           workers=2,emit=lambda _:None)
    assert result["candidate_count"]==1 and result["new_fits"]==20
    done=audit_existing(tmp_path,index,cap=None)
    audit_models(tmp_path,done)
    assert run_epoch_study(entries,SPECS,pools,prov,tmp_path,index,done,
                           workers=2,emit=lambda _:None)==result
    assert ledger.summary()["attempts"]==20
    curves=json.loads((tmp_path/"mlp_early_stopping/curves/ES_01.json").read_text())
    assert curves[0]["n"]==10 and all(1<=x["n"]<=10 for x in curves)
