"""Authorized 100-step warm-start benchmark; no validation/test access."""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import time
import tempfile

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from cv_engine import canonical,digest,folds
from grid_controller import read_checkpoint
from model_factory import specs
from round2_factory import make_round2_pipeline
from mlp_sensitivity_engine import make_network
from mlp_tradeoff_engine import model_path,read_model,predict_snapshot
from run_cv_pilot import load_train,sha
from run_mlp_holdout_inference import git,require,write_csv

WORK=ROOT/"scratch/real_cv"
PLAN=ROOT/"configs/mlp_lbfgs_ideal_proposal.json"
PRIOR="0d13856e8fd40855b613c58f6e489265d0f98ed3"
REL="results/validation/mlp_tradeoff_refinement/"
RECIPE="TRADE_05"
FOLD=0
STEPS=100
PASS="LBFGS_BENCH_PASS; 100 STEPS; PARTIAL FIT SAVED; FINAL TEST LOCKED"


def ideal_loss(train_rmse,proxy_rmse,initial_train,loss_cfg):
    rlo,rhi=loss_cfg["rmse_bounds"]
    glo,ghi=loss_cfg["gap_bounds"]
    x=(proxy_rmse-rlo)/(rhi-rlo)
    y=(proxy_rmse-train_rmse-glo)/(ghi-glo)
    guard=(train_rmse-initial_train)/(rhi-rlo)
    return .5*torch.relu(x).square()+.5*torch.relu(y).square()+torch.relu(guard).square()


def adaptive_step(state,loss,lr,cfg):
    """Monitor significant improvement relative to best reference; no stopping."""
    if not math.isfinite(loss) or loss<0 or not math.isfinite(lr) or lr<=0:
        raise FloatingPointError("Invalid scheduler input")
    best=float(state["best"])
    threshold=max(cfg["absolute_improvement"],cfg["relative_improvement"]*abs(best))
    if best-loss>threshold:
        return {"best":loss,"bad_steps":0},lr,False
    bad=state["bad_steps"]+1
    if bad>=cfg["patience"]:
        next_lr=max(cfg["min_lr"],lr*cfg["factor"])
        return {"best":best,"bad_steps":0},next_lr,next_lr<lr
    return {"best":best,"bad_steps":bad},lr,False


def prior_bytes(name):
    rel=REL+name
    prefix=git("rev-parse","--show-prefix").decode().strip()
    raw=(ROOT/rel).read_bytes()
    require(raw==git("show",PRIOR+":"+prefix+rel),"Prior evidence changed: "+rel)
    return raw


def prepare():
    manifest=json.loads(prior_bytes("manifest.json"))
    raw=prior_bytes("fold_metrics.csv")
    require(sha(ROOT/REL/"fold_metrics.csv")==manifest["files"]["fold_metrics.csv"],
            "Prior CSV checksum mismatch")
    ledger=WORK/"ledger.json"
    require(sha(ledger)==manifest["ledger_sha256"] and manifest["total_fits"]==10820
            and manifest["final_test"]=="LOCKED","Historical ledger changed")
    state=json.loads(ledger.read_text())
    attempts=state["attempts"]
    completed={a["key"] for a in attempts if a["status"]=="completed" and a["partition"]=="train"}
    require(state["cap"] is None and not state["active"] and len(attempts)==len(completed)==10820,
            "Historical ledger incomplete")
    rows=[r for r in csv.DictReader(raw.decode().splitlines())
          if r["recipe"]==RECIPE and int(r["fold"])==FOLD]
    require(len(rows)==1,"Benchmark scope mismatch")
    r=rows[0]; key=r["fit_key"]
    require(key in completed,"Missing completed fit")
    row=read_checkpoint(WORK/"folds",key)
    value=read_model(model_path(WORK/"folds",key),r["model_checksum"])
    X,y,ids,prov=load_train("ccpp")
    X=np.asarray(X,dtype=np.float64); y=np.asarray(y,dtype=np.float64); ids=np.asarray(ids)
    tr,va=folds(X,y,False)[FOLD]
    ident=row["identity"]; candidate=ident["candidate"]; model_specs=specs(ROOT)
    require(len(ids)==6630 and len(set(ids.tolist()))==6630
            and set(tr).isdisjoint(va) and len(tr)+len(va)==len(ids)
            and row["score_scope"]=="outer_cv" and ident["fold"]==FOLD
            and ident["provenance"]["data"]==prov
            and ident["spec"]==model_specs["mlp_regressor"]
            and candidate==value["candidate"] and candidate["epoch_stage"]=="refit"
            and candidate["params"]["hidden_architectures"]==[96,48]
            and candidate["sensitivity"]["dropout"]==.125
            and candidate["sensitivity"]["fraction"]==1
            and ident["train_ids"]==row["fit_row_ids"]==ids[tr].tolist()
            and ident["cv_ids"]==row["score_row_ids"]==ids[va].tolist()
            and value["training_ids_sha256"]==digest(ids[tr].tolist())
            and value["epoch"]==int(r["epoch"])==row["epoch_diagnostics"]["best_epoch"]
            and row["model_checksum"]==value["checksum"]==r["model_checksum"]
            and np.array_equal(y[va],row["actual"]),"Original refit identity mismatch")
    pred=predict_snapshot(value,X[va],model_specs)
    require(np.allclose(pred,row["predictions"],rtol=1e-10,atol=1e-8),"Original CV replay failed")
    err=float(np.max(np.abs(pred-np.asarray(row["predictions"]))))
    print("LBFGS_ORIGINAL_REPLAY "+canonical({"recipe":RECIPE,"fold":FOLD,
          "key":key,"checksum":value["checksum"],"max_abs_MW":err}),flush=True)
    return X,y,ids,tr,va,value,row,model_specs,prov,err


def atomic_checkpoint(path,payload):
    require(not path.exists(),"Checkpoint already exists")
    fd,tmp=tempfile.mkstemp(prefix=".checkpoint_",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            torch.save(payload,f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return sha(path)


def identical(a,b):
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(identical(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        return type(a) is type(b) and len(a)==len(b) and all(identical(x,y) for x,y in zip(a,b))
    return a==b


def run(out):
    cfg=json.loads(PLAN.read_text()); b=cfg["benchmark"]; oc=cfg["optimizer"]; lc=cfg["loss"]
    ac=oc["adaptive_lr"]
    require(cfg["approval"]["approved"] is True and cfg["approval"]["scope"]=="100-step benchmark only"
            and cfg["approval"]["full_run_approved"] is False
            and (b["recipe"],b["fold"],b["steps"])==(RECIPE,FOLD,STEPS)
            and not b["validation_access"] and not b["final_test_access"]
            and oc["external_steps"]==3000 and not oc["early_stopping"]
            and oc["max_iter"]==1 and oc["tolerance_grad"]==oc["tolerance_change"]==0
            and ac["patience"]==10 and ac["factor"]==.5 and ac["min_lr"]>0,
            "Approved benchmark configuration mismatch")
    work=WORK/"mlp_lbfgs_ideal"/"TRADE_05_fold00"
    require(not work.exists() and not out.exists(),"Existing benchmark state; review, never overwrite")
    ledger_hash=sha(WORK/"ledger.json")
    X,y,ids,tr,va,value,row,model_specs,prov,replay_error=prepare()
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    model=make_round2_pipeline(value["candidate"],model_specs).named_steps["model"]
    net=make_network(model,value["candidate"],torch)
    net.load_state_dict({k:torch.tensor(v,dtype=torch.float64)
                         for k,v in value["state_dict"].items()},strict=True)
    net.eval()
    scale=float(value["target_scale"]); center=float(value["target_mean"])
    z=(X-np.asarray(value["feature_mean"]))/np.asarray(value["feature_scale"])
    t=(y-center)/scale
    x=torch.as_tensor(np.ascontiguousarray(z),dtype=torch.float64)
    target=torch.as_tensor(np.ascontiguousarray(t),dtype=torch.float64)
    tx,px=x[tr],x[va]; ty,py=target[tr],target[va]
    def rmse(xx,yy):
        return torch.sqrt((net(xx).reshape(-1)-yy).square().mean()*scale**2+lc["epsilon_MW2"])
    with torch.no_grad():
        initial_train=float(rmse(tx,ty))
        initial_proxy=float(rmse(px,py))
    require(np.isclose(initial_train,row["train_metrics"]["rmse"],rtol=1e-10,atol=1e-8)
            and np.isclose(initial_proxy,row["metrics"]["rmse"],rtol=1e-10,atol=1e-8),
            "Initial metric replay failed")
    optimizer=torch.optim.LBFGS(net.parameters(),lr=oc["lr"],max_iter=oc["max_iter"],
        max_eval=oc["max_eval"],history_size=oc["history_size"],
        line_search_fn=oc["line_search_fn"],tolerance_grad=oc["tolerance_grad"],
        tolerance_change=oc["tolerance_change"])
    params=list(net.parameters())
    def evaluate():
        a=rmse(tx,ty); b=rmse(px,py)
        return a,b,ideal_loss(a,b,initial_train,lc)
    def grad_norm():
        return float(torch.sqrt(sum(p.grad.detach().square().sum() for p in params)))
    def vector():
        return torch.nn.utils.parameters_to_vector(params).detach().clone()
    def diagnose(step,delta,closures,lr_used,seconds):
        optimizer.zero_grad(set_to_none=True)
        a,b,loss=evaluate()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite objective")
        loss.backward()
        g=grad_norm()
        if not math.isfinite(g) or not math.isfinite(delta) or not torch.isfinite(vector()).all():
            raise FloatingPointError("Nonfinite gradient or weights")
        optimizer.zero_grad(set_to_none=True)
        rlo,rhi=lc["rmse_bounds"]; glo,ghi=lc["gap_bounds"]
        av,bv,lv=float(a.detach()),float(b.detach()),float(loss.detach())
        gap=bv-av
        return {"step":step,"train_rmse_MW":av,"proxy_rmse_MW":bv,"gap_MW":gap,
                "objective":lv,"historical_proxy_distance":math.sqrt(.5*((bv-rlo)/(rhi-rlo))**2+.5*((gap-glo)/(ghi-glo))**2),
                "gradient_norm":g,"weight_delta_l2":delta,"closure_evals":closures,
                "lr_used":lr_used,"seconds":seconds}
    initial=diagnose(0,0.,0,float(oc["lr"]),0.)
    schedule={"best":initial["objective"],"bad_steps":0}
    initial.update(lr_next=float(oc["lr"]),lr_reduced=False,bad_steps=0)
    history=[initial]
    identity={"recipe":RECIPE,"fold":FOLD,"original_fit_key":row["key"],
              "initial_checksum":value["checksum"],"train_provenance":prov,
              "original_train_ids_sha256":digest(ids[tr].tolist()),
              "proxy_ids_sha256":digest(ids[va].tolist()),
              "objective_config":lc,"optimizer_config":oc}
    work.mkdir(parents=True,exist_ok=False)
    def checkpoint(step):
        p=work/f"checkpoint_{step:04d}.pt"
        payload={"format":1,"identity":identity,"step":step,"model_state":net.state_dict(),
                 "optimizer_state":optimizer.state_dict(),"scheduler_state":dict(schedule),
                 "original_snapshot":value,"history":history}
        h=atomic_checkpoint(p,payload)
        saved=torch.load(p,map_location="cpu",weights_only=True)
        require(saved["identity"]==identity and saved["step"]==step and saved["history"]==history
                and saved["scheduler_state"]==schedule
                and all(torch.equal(v,saved["model_state"][k]) for k,v in net.state_dict().items())
                and identical(saved["optimizer_state"],optimizer.state_dict()),
                "Checkpoint readback mismatch")
        print("LBFGS_CHECKPOINT "+canonical({"step":step,"sha256":h,"file":str(p.relative_to(ROOT))}),flush=True)
        return h
    checkpoint(0)
    print("LBFGS_STEP "+canonical(initial),flush=True)
    start=time.perf_counter()
    last_hash=None
    for step in range(1,STEPS+1):
        if (WORK/"STOP").exists():
            raise RuntimeError("STOP requested; review last checkpoint; no automatic retry")
        before=vector()
        lr=float(optimizer.param_groups[0]["lr"])
        count=0
        def closure():
            nonlocal count
            count+=1
            optimizer.zero_grad(set_to_none=True)
            _,_,loss=evaluate()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite closure")
            loss.backward()
            if not math.isfinite(grad_norm()):
                raise FloatingPointError("Nonfinite closure gradient")
            return loss
        tick=time.perf_counter()
        optimizer.step(closure)
        delta=float(torch.linalg.vector_norm(vector()-before))
        d=diagnose(step,delta,count,lr,0.)
        d["seconds"]=time.perf_counter()-tick
        schedule,next_lr,reduced=adaptive_step(schedule,d["objective"],lr,ac)
        optimizer.param_groups[0]["lr"]=next_lr
        d.update(lr_next=next_lr,lr_reduced=reduced,bad_steps=schedule["bad_steps"])
        history.append(d)
        print("LBFGS_STEP "+canonical(d),flush=True)
        if step%b["checkpoint_interval"]==0 or step==STEPS:
            last_hash=checkpoint(step)
    elapsed=time.perf_counter()-start
    require(sha(WORK/"ledger.json")==ledger_hash,"Historical ledger changed during benchmark")
    require(len(history)==101 and last_hash is not None,"Incomplete benchmark")
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/"history.csv",history)
    manifest={"source_commit":git("rev-parse","HEAD").decode().strip(),
              "plan_sha256":sha(PLAN),"prior_commit":PRIOR,"recipe":RECIPE,"fold":FOLD,
              "original_fit_key":row["key"],"initial_checksum":value["checksum"],
              "checkpoint_sha256":last_hash,"checkpoint_step":STEPS,
              "checkpoint_local_path":str((work/"checkpoint_0100.pt").relative_to(ROOT)),
              "historical_ledger_sha256":ledger_hash,"historical_completed_fits":10820,
              "partial_continuation_fits":1,"new_completed_fits":0,
              "steps":STEPS,"closure_evals":sum(r["closure_evals"] for r in history),
              "diagnostic_backward_evals":len(history),"effective_weight_updates":sum(r["weight_delta_l2"]>0 for r in history),
              "lr_reductions":sum(r["lr_reduced"] for r in history),
              "elapsed_seconds":elapsed,"replay_max_abs_MW":replay_error,
              "initial":history[0],"endpoint":history[-1],
              "gradient_rows":len(ids),"proxy_rows":len(va),
              "development_validation":"NOT_ACCESSED","final_test":"LOCKED",
              "files":{"history.csv":sha(out/"history.csv")}}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    print("LBFGS_BENCH_SUMMARY "+canonical(manifest),flush=True)
    print(PASS,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--authorize-benchmark",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    out=a.output.resolve()
    require(a.authorize_benchmark and out.name=="publish"
            and out.parent.parent==(ROOT/"scratch").resolve(),"Benchmark authorization/output required")
    with (WORK/"controller.lock").open("a+b") as control:
        fcntl.flock(control.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (WORK/"workers.lock").open("a+b") as guard:
            fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(out)

if __name__=="__main__":
    main()
