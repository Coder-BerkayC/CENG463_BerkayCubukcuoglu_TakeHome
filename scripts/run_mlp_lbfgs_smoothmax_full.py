"""Approved fixed 3000-step continuation, training-only gradients, endpoint scoring."""
import argparse
import csv
import fcntl
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from run_mlp_lbfgs_benchmark import (
    ROOT, WORK, adaptive_step, atomic_checkpoint, identical, make_round2_pipeline,
    make_network, canonical, digest, sha, git, require, write_csv,
    read_checkpoint, specs, load_train, folds,
)
from run_mlp_lbfgs_smoothmax import make_groups, smoothmax, gradient_check
from run_mlp_holdout_inference import load_validation, summarize
from fit_ledger import FitLedger, fit_key
import mlp_sensitivity_engine as sens
import mlp_tradeoff_engine as trade

PLAN=ROOT/"configs/mlp_lbfgs_smoothmax_full.json"
BENCH="7bc3858a08ace1d03f8e269f14c4a0f85d42b410"
BENCH_REL="results/diagnostics/mlp_lbfgs_smoothmax/"
SOURCES={
    "TRADE_05":("0d13856e8fd40855b613c58f6e489265d0f98ed3",
                "results/validation/mlp_tradeoff_refinement/",trade),
    "SENS_11":("bf96980b3bd80648619e690db1d478d014efd82f",
               "results/validation/mlp_holdout_inference/",sens),
}
PASS="SMOOTHMAX_FULL_PASS; 20 FITS; 59900 NEW STEPS; 10840 CUMULATIVE; FINAL TEST LOCKED"


def pinned(commit,rel):
    prefix=git("rev-parse","--show-prefix").decode().strip()
    data=(ROOT/rel).read_bytes()
    require(data==git("show",commit+":"+prefix+rel),"Published evidence changed: "+rel)
    return data


def load_sources():
    result={}
    for rid,(commit,rel,engine) in SOURCES.items():
        manifest=json.loads(pinned(commit,rel+"manifest.json"))
        raw=pinned(commit,rel+"fold_metrics.csv")
        require(sha(ROOT/rel/"fold_metrics.csv")==manifest["files"]["fold_metrics.csv"]
                and manifest["final_test"]=="LOCKED" and manifest["validation_rows"]==1421,
                "Previous fold evidence mismatch")
        rows={int(r["fold"]):r for r in csv.DictReader(raw.decode().splitlines())
              if r["recipe"]==rid}
        require(set(rows)==set(range(10)),"Missing source folds")
        result[rid]=(manifest,rows,engine)
    a=result["TRADE_05"][0]; b=result["SENS_11"][0]
    require(a["total_fits"]==10820 and a["validation_sha256"]==b["validation_sha256"]
            and a["validation_ids_sha256"]==b["validation_ids_sha256"],"Validation identity changed")
    return result


def original(rid,fold,source,X,y,ids,prov,model_specs,completed):
    _,rows,engine=source; r=rows[fold]; key=r["fit_key"]
    require(key in completed,"Source fit not completed")
    row=read_checkpoint(WORK/"folds",key)
    value=engine.read_model(engine.model_path(WORK/"folds",key),r["model_checksum"])
    tr,va=folds(X,y,False)[fold]
    ident=row["identity"]; candidate=ident["candidate"]
    require(row["score_scope"]=="outer_cv" and ident["fold"]==fold
            and ident["provenance"]["data"]==prov
            and ident["spec"]==model_specs["mlp_regressor"]
            and candidate==value["candidate"] and candidate["epoch_stage"]=="refit"
            and candidate["params"]["hidden_architectures"]==[96,48]
            and candidate["sensitivity"]["dropout"]==(.125 if rid=="TRADE_05" else .2)
            and candidate["sensitivity"]["fraction"]==1
            and ident["train_ids"]==row["fit_row_ids"]==ids[tr].tolist()
            and ident["cv_ids"]==row["score_row_ids"]==ids[va].tolist()
            and value["training_ids_sha256"]==digest(ids[tr].tolist())
            and value["epoch"]==int(r["epoch"])==row["epoch_diagnostics"]["best_epoch"]
            and row["model_checksum"]==value["checksum"]==r["model_checksum"]
            and np.array_equal(y[va],row["actual"]),"Source identity mismatch")
    pred=engine.predict_snapshot(value,X[va],model_specs)
    require(np.allclose(pred,row["predictions"],rtol=1e-10,atol=1e-8),"Original CV replay failed")
    return row,value,tr,va,r


def new_net(value,model_specs):
    model=make_round2_pipeline(value["candidate"],model_specs).named_steps["model"]
    net=make_network(model,value["candidate"],torch)
    net.load_state_dict({k:torch.tensor(v,dtype=torch.float64) for k,v in value["state_dict"].items()},strict=True)
    net.eval()
    return net


def tensors(X,y,value,indices):
    z=(X[indices]-np.asarray(value["feature_mean"]))/np.asarray(value["feature_scale"])
    t=(y[indices]-value["target_mean"])/value["target_scale"]
    return torch.as_tensor(np.ascontiguousarray(z),dtype=torch.float64),torch.as_tensor(np.ascontiguousarray(t),dtype=torch.float64)


def train_one(rid,fold,orig,X,y,ids,prov,model_specs,cfg,base,bench,workspace):
    row,value,tr,va,oldval=orig
    lc=base["loss"]; gc=base["groups"]; oc=base["optimizer"]; ac=oc["adaptive_lr"]
    groups=make_groups(tr,va,gc["count"],gc["seed"])
    net=new_net(value,model_specs)
    scale=float(value["target_scale"])
    train_groups=[tensors(X,y,value,g) for g in groups]
    def risks():
        return torch.stack([(net(xx).reshape(-1)-yy).square().mean()*scale**2 for xx,yy in train_groups])
    with torch.no_grad():
        initial=risks().detach().clone()
    require(torch.isfinite(initial).all() and (initial>0).all(),"Invalid baseline risks")
    def objective():
        return smoothmax(risks(),initial,lc["beta"])
    group_sizes=torch.tensor([len(g) for g in groups],dtype=torch.float64)
    def train_rmse(m):
        return float(torch.sqrt((m.detach()*group_sizes).sum()/group_sizes.sum()))
    require(np.isclose(train_rmse(initial),row["train_metrics"]["rmse"],rtol=1e-10,atol=1e-8),
            "Baseline train RMSE mismatch")
    preflight=gradient_check(net,objective,lc["gradient_preflight"])
    optimizer=torch.optim.LBFGS(net.parameters(),lr=oc["lr"],max_iter=oc["max_iter"],
        max_eval=oc["max_eval"],history_size=oc["history_size"],line_search_fn=oc["line_search_fn"],
        tolerance_grad=oc["tolerance_grad"],tolerance_change=oc["tolerance_change"])
    ps=list(net.parameters())
    def vector():
        return torch.nn.utils.parameters_to_vector(ps).detach().clone()
    def grad_norm():
        return float(torch.sqrt(sum(p.grad.detach().square().sum() for p in ps)))
    def diagnose(step,delta,closures,lr,seconds):
        optimizer.zero_grad(set_to_none=True)
        m=risks(); loss=smoothmax(m,initial,lc["beta"])
        require(torch.isfinite(loss),"Nonfinite objective")
        loss.backward(); gn=grad_norm()
        require(math.isfinite(gn) and math.isfinite(delta) and torch.isfinite(vector()).all(),"Nonfinite state")
        optimizer.zero_grad(set_to_none=True)
        ratios=m.detach()/initial; weights=torch.softmax(lc["beta"]*ratios,dim=0)
        d={"step":step,"train_rmse_MW":train_rmse(m),"objective":float(loss.detach()),
           "gradient_norm":gn,"weight_delta_l2":delta,"closure_evals":closures,
           "lr_used":lr,"seconds":seconds}
        for i in range(len(groups)):
            d.update({f"group_{i+1}_mse":float(m[i].detach()),f"group_{i+1}_ratio":float(ratios[i]),
                      f"group_{i+1}_weight":float(weights[i])})
        return d
    identity={"recipe":rid,"fold":fold,"original_fit_key":row["key"],
        "initial_checksum":value["checksum"],"train_provenance":prov,
        "original_train_ids_sha256":digest(ids[tr].tolist()),
        "excluded_cv_ids_sha256":digest(ids[va].tolist()),
        "group_ids_sha256":[digest(ids[g].tolist()) for g in groups],
        "group_sizes":[len(g) for g in groups],"baseline_group_mse":initial.tolist(),
        "objective_config":lc,"optimizer_config":oc}
    resumed=rid=="TRADE_05" and fold==0
    if resumed:
        path=ROOT/cfg["resume"]["path"]
        require(sha(path)==cfg["resume"]["checkpoint_sha256"]==bench["checkpoint_sha256"],"Resume checksum mismatch")
        saved=torch.load(path,map_location="cpu",weights_only=True)
        require(saved["step"]==100 and saved["identity"]==identity
                and saved["original_snapshot"]==value and len(saved["history"])==101
                and saved["history"][0]==bench["initial"] and saved["history"][-1]==bench["endpoint"],
                "Benchmark checkpoint identity/history mismatch")
        net.load_state_dict(saved["model_state"],strict=True)
        optimizer.load_state_dict(saved["optimizer_state"])
        schedule=saved["scheduler_state"]; history=saved["history"]
        require(identical(optimizer.state_dict(),saved["optimizer_state"]),"Optimizer restoration mismatch")
        now=diagnose(100,0.,0,float(optimizer.param_groups[0]["lr"]),0.)
        require(np.isclose(now["objective"],history[-1]["objective"],rtol=1e-12,atol=1e-12)
                and np.isclose(now["gradient_norm"],history[-1]["gradient_norm"],rtol=1e-10,atol=1e-12)
                and float(optimizer.param_groups[0]["lr"])==history[-1]["lr_next"],"Resume metric mismatch")
        start_step=100
    else:
        d=diagnose(0,0.,0,float(oc["lr"]),0.)
        require(abs(d["objective"]-1.)<1e-12,"Invalid normalized baseline")
        schedule={"best":d["objective"],"bad_steps":0}
        d.update(lr_next=float(oc["lr"]),lr_reduced=False,bad_steps=0)
        history=[d]; start_step=0
    local=workspace/f"{rid}_fold{fold:02d}"
    local.mkdir(exist_ok=False)
    def checkpoint(step):
        path=local/f"checkpoint_{step:04d}.pt"
        payload={"format":1,"identity":identity,"step":step,"model_state":net.state_dict(),
                 "optimizer_state":optimizer.state_dict(),"scheduler_state":dict(schedule),
                 "original_snapshot":value,"history":history,"gradient_preflight":preflight}
        h=atomic_checkpoint(path,payload)
        require(identical(payload,torch.load(path,map_location="cpu",weights_only=True)),"Checkpoint readback mismatch")
        return h
    checkpoint(start_step)
    print("SMOOTHMAX_FULL_START "+canonical({"recipe":rid,"fold":fold,"start_step":start_step,
          "gradient_preflight":preflight,"original_fit_key":row["key"]}),flush=True)
    start=time.perf_counter(); terminal_hash=None
    for step in range(start_step+1,cfg["steps_per_snapshot"]+1):
        require(not (WORK/"STOP").exists(),"STOP requested; review retained checkpoint")
        before=vector(); lr=float(optimizer.param_groups[0]["lr"]); count=0
        def closure():
            nonlocal count
            count+=1
            optimizer.zero_grad(set_to_none=True)
            loss=objective()
            require(torch.isfinite(loss),"Nonfinite closure")
            loss.backward(); require(math.isfinite(grad_norm()),"Nonfinite closure gradient")
            return loss
        tick=time.perf_counter(); optimizer.step(closure)
        d=diagnose(step,float(torch.linalg.vector_norm(vector()-before)),count,lr,0.)
        d["seconds"]=time.perf_counter()-tick
        schedule,next_lr,reduced=adaptive_step(schedule,d["objective"],lr,ac)
        optimizer.param_groups[0]["lr"]=next_lr
        d.update(lr_next=next_lr,lr_reduced=reduced,bad_steps=schedule["bad_steps"])
        history.append(d)
        if step%cfg["execution"]["checkpoint_interval"]==0 or step==cfg["steps_per_snapshot"]:
            terminal_hash=checkpoint(step)
            print("SMOOTHMAX_FULL_PROGRESS "+canonical({"recipe":rid,"fold":fold,"step":step,
                  "objective":d["objective"],"train_rmse_MW":d["train_rmse_MW"],"lr_next":next_lr,
                  "gradient_norm":d["gradient_norm"],"elapsed_seconds":time.perf_counter()-start}),flush=True)
    require(len(history)==3001 and [r["step"] for r in history]==list(range(3001)) and terminal_hash,
            "Incomplete fixed-step history")
    write_csv(local/"history.csv",history)
    # Endpoint scoring occurs only after the terminal state is immutable.
    with torch.no_grad():
        cvx,cvy=tensors(X,y,value,va)
        cv_pred=net(cvx).numpy().reshape(-1)*scale+value["target_mean"]
    cv=summarize(y[va],cv_pred,scale)
    end=history[-1]
    result={"recipe":rid,"fold":fold,"original_fit_key":row["key"],"initial_checksum":value["checksum"],
            "terminal_checkpoint":str((local/"checkpoint_3000.pt").relative_to(ROOT)),
            "terminal_sha256":terminal_hash,"start_step":start_step,"new_steps":3000-start_step,
            "total_steps":3000,"new_elapsed_seconds":time.perf_counter()-start,
            "initial_train_rmse":history[0]["train_rmse_MW"],"final_train_rmse":end["train_rmse_MW"],
            "initial_cv_rmse":row["metrics"]["rmse"],"final_cv_rmse":cv["rmse"],
            "initial_validation_rmse":float(oldval["rmse"]),
            "initial_objective":history[0]["objective"],"final_objective":end["objective"],
            "initial_gradient_norm":history[0]["gradient_norm"],"final_gradient_norm":end["gradient_norm"],
            "final_lr":end["lr_next"],"lr_reductions":sum(r["lr_reduced"] for r in history),
            "effective_updates":sum(r["weight_delta_l2"]>0 for r in history),
            "closure_evals":sum(r["closure_evals"] for r in history),
            "new_closure_evals":sum(r["closure_evals"] for r in history[start_step+1:]),
            "gradient_rows":len(tr),"excluded_cv_rows":len(va)}
    return result,history,identity


def run(out):
    cfg=json.loads(PLAN.read_text())
    basepath=ROOT/cfg["benchmark_plan"]
    require(sha(basepath)==cfg["benchmark_plan_sha256"],"Original objective plan changed")
    base=json.loads(basepath.read_text())
    require(cfg["approval"]["approved"] is True and cfg["anchors"]==list(SOURCES)
            and cfg["folds"]==10 and cfg["steps_per_snapshot"]==3000
            and cfg["execution"]["workers"]==1 and not cfg["execution"]["early_stopping"]
            and cfg["execution"]["same_objective_and_scheduler"],"Approved scope mismatch")
    bench=json.loads(pinned(BENCH,BENCH_REL+"manifest.json"))
    require(bench["steps"]==bench["effective_weight_updates"]==100
            and bench["gradient_preflight"]["weights_restored"]
            and bench["final_test"]=="LOCKED" and not bench["cv_gradient_access"],"Benchmark evidence failed")
    history_hash=sha(WORK/"ledger.json")
    sources=load_sources()
    require(history_hash==sources["TRADE_05"][0]["ledger_sha256"]==bench["historical_ledger_sha256"],
            "Historical ledger changed")
    s=json.loads((WORK/"ledger.json").read_text())
    completed={a["key"] for a in s["attempts"] if a["status"]=="completed" and a["partition"]=="train"}
    require(s["cap"] is None and not s["active"] and len(completed)==len(s["attempts"])==10820,
            "Historical ledger incomplete")
    workspace=WORK/"mlp_lbfgs_smoothmax_full"
    require(not workspace.exists() and not out.exists(),"Existing continuation evidence; review before proceeding")
    require(shutil.disk_usage(WORK).free>4*1024**3,"At least 4 GiB free required for retained optimizer checkpoints")
    X,y,ids,prov=load_train("ccpp")
    X=np.asarray(X,dtype=np.float64); y=np.asarray(y,dtype=np.float64); ids=np.asarray(ids)
    require(len(ids)==6630 and len(set(ids.tolist()))==6630,"Training pool mismatch")
    torch.set_num_threads(cfg["execution"]["threads"]);torch.use_deterministic_algorithms(True);torch.manual_seed(42)
    model_specs=specs(ROOT)
    originals={(rid,f):original(rid,f,sources[rid],X,y,ids,prov,model_specs,completed)
               for rid in cfg["anchors"] for f in range(10)}
    workspace.mkdir(exist_ok=False)
    ledger=FitLedger(workspace/"continuation_ledger.json",cap=None)
    results=[]; histories={rid:[] for rid in cfg["anchors"]}; identities={}
    start=time.perf_counter()
    for (rid,f),orig in originals.items():
        key=fit_key(dataset="ccpp",model="mlp_regressor",scaler=orig[1]["candidate"]["scaler"],
            candidate={"phase":"smoothmax_full","original_fit_key":orig[0]["key"],"plan_sha256":sha(PLAN)},fold=f)
        ledger.reserve(key)
        try:
            result,history,identity=train_one(rid,f,orig,X,y,ids,prov,model_specs,cfg,base,bench,workspace)
            result["continuation_fit_key"]=key
            results.append(result); histories[rid].append(history); identities[(rid,f)]=identity
            ledger.finish(key,success=True)
        except Exception as exc:
            ledger.finish(key,success=False,error=str(exc))
            raise
    require(ledger.summary()["completed"]==20 and sum(r["new_steps"] for r in results)==59900
            and sum(r["total_steps"] for r in results)==60000 and sha(WORK/"ledger.json")==history_hash,
            "Continuation accounting mismatch")
    # Only now open the development validation data; never load the final test.
    vx,vy,vids,vhash=load_validation(ids,prov["features"])
    prior=sources["TRADE_05"][0]
    require(vhash==prior["validation_sha256"] and digest(vids.tolist())==prior["validation_ids_sha256"],
            "Development validation identity mismatch")
    for r in results:
        rid,f=r["recipe"],r["fold"]; path=ROOT/r["terminal_checkpoint"]
        require(sha(path)==r["terminal_sha256"],"Terminal checkpoint changed")
        saved=torch.load(path,map_location="cpu",weights_only=True)
        require(saved["step"]==3000 and saved["identity"]==identities[(rid,f)],"Terminal identity mismatch")
        value=originals[(rid,f)][1]
        net=new_net(value,model_specs); net.load_state_dict(saved["model_state"],strict=True)
        with torch.no_grad():
            xx,_=tensors(vx,vy,value,np.arange(len(vy)))
            p=net(xx).numpy().reshape(-1)*value["target_scale"]+value["target_mean"]
        for k,v in summarize(vy,p,value["target_scale"]).items():
            r["final_validation_"+k]=v
    summary=[]
    for rid in cfg["anchors"]:
        rr=[r for r in results if r["recipe"]==rid]
        s={"recipe":rid,"folds":len(rr)}
        for k in ("initial_train_rmse","final_train_rmse","initial_cv_rmse","final_cv_rmse",
                  "initial_validation_rmse","final_validation_rmse","final_validation_mae","final_validation_r2",
                  "final_objective","effective_updates","lr_reductions"):
            a=np.asarray([r[k] for r in rr],dtype=float)
            s[k+"_mean"]=float(a.mean());s[k+"_sd"]=float(a.std(ddof=1))
        for phase in ("initial","final"):
            s[phase+"_validation_gap"]=s[phase+"_validation_rmse_mean"]-s[phase+"_train_rmse_mean"]
            s[phase+"_cv_gap"]=s[phase+"_cv_rmse_mean"]-s[phase+"_train_rmse_mean"]
            rule=prior["tradeoff"]; lo,hi=rule["bounds"]["rmse"]; a,b=rule["bounds"]["gap"]
            x=(s[phase+"_validation_rmse_mean"]-lo)/(hi-lo); z=(s[phase+"_validation_gap"]-a)/(b-a)
            s[phase+"_tradeoff_distance"]=math.sqrt(.5*x*x+.5*z*z)
            s[phase+"_outside_original_bounds"]=not(0<=x<=1 and 0<=z<=1)
        summary.append(s)
    curves=[]
    for rid,hh in histories.items():
        for step in range(3001):
            d={"recipe":rid,"step":step}
            for k in ("objective","train_rmse_MW","gradient_norm","lr_next","weight_delta_l2",
                      "group_1_ratio","group_2_ratio","group_3_ratio"):
                a=np.asarray([h[step][k] for h in hh],dtype=float)
                d[k+"_mean"]=float(a.mean());d[k+"_sd"]=float(a.std(ddof=1))
            curves.append(d)
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/"fold_metrics.csv",results);write_csv(out/"summary.csv",summary);write_csv(out/"trajectories.csv",curves)
    manifest={"source_commit":git("rev-parse","HEAD").decode().strip(),"plan_sha256":sha(PLAN),
        "benchmark_commit":BENCH,"historical_ledger_sha256":history_hash,
        "continuation_ledger_sha256":sha(ledger.path),"historical_completed_fits":10820,
        "new_completed_fits":20,"cumulative_completed_fits":10840,
        "total_steps":60000,"reused_steps":100,"new_steps":59900,
        "validation_rows":len(vy),"validation_predictions":20*len(vy),
        "validation_sha256":vhash,"validation_ids_sha256":digest(vids.tolist()),
        "cv_gradient_access":False,"cv_scheduler_access":False,"validation_gradient_access":False,
        "final_test":"LOCKED","elapsed_seconds":time.perf_counter()-start,
        "files":{p.name:sha(p) for p in sorted(out.iterdir())}}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    for s in summary: print("SMOOTHMAX_FULL_RESULT "+canonical(s),flush=True)
    print(PASS,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--authorize-full",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();out=a.output.resolve()
    require(a.authorize_full and out.name=="publish" and out.parent.parent==(ROOT/"scratch").resolve(),
            "Authorization/output required")
    with (WORK/"controller.lock").open("a+b") as control:
        fcntl.flock(control.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (WORK/"workers.lock").open("a+b") as guard:
            fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(out)

if __name__=="__main__":
    main()
