"""Train-only smoothmax warm-start benchmark; never optimize scoring rows."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

from run_mlp_lbfgs_benchmark import (
    ROOT, WORK, RECIPE, FOLD, STEPS, prepare, adaptive_step,
    atomic_checkpoint, identical, make_round2_pipeline, make_network,
    canonical, digest, sha, git, require, write_csv,
)

PLAN=ROOT/"configs/mlp_lbfgs_smoothmax_proposal.json"
PASS="SMOOTHMAX_BENCH_PASS; 100 STEPS; PARTIAL FIT SAVED; FINAL TEST LOCKED"


def make_groups(train, scoring, count=3, seed=42):
    train=np.asarray(train,dtype=int); scoring=np.asarray(scoring,dtype=int)
    require(train.ndim==scoring.ndim==1 and len(train)>=count>=2
            and len(set(train.tolist()))==len(train)
            and not set(train.tolist())&set(scoring.tolist()),
            "Invalid gradient partition")
    groups=np.array_split(np.random.default_rng(seed).permutation(train),count)
    flat=np.concatenate(groups)
    require(len(flat)==len(train) and set(flat.tolist())==set(train.tolist())
            and not set(flat.tolist())&set(scoring.tolist()),
            "Gradient groups are not an exact train-only partition")
    return groups


def smoothmax(mse, initial, beta):
    return (torch.logsumexp(beta*mse/initial,dim=0)-math.log(mse.numel()))/beta


def gradient_check(net, objective, settings):
    """Directional central difference along normalized true gradient, no update."""
    ps=list(net.parameters())
    vec=torch.nn.utils.parameters_to_vector(ps).detach().clone()
    loss=objective()
    grads=torch.autograd.grad(loss,ps)
    g=torch.cat([x.detach().reshape(-1) for x in grads])
    norm=float(torch.linalg.vector_norm(g))
    require(math.isfinite(norm) and norm>settings["min_norm"],"Initial gradient inactive or nonfinite")
    direction=g/norm
    checks=[]
    try:
        with torch.no_grad():
            for h in settings["central_difference_steps"]:
                # copy_ rather than vector_to_parameters: keep parameter storage independent.
                def assign(v):
                    offset=0
                    for p in ps:
                        n=p.numel(); p.copy_(v[offset:offset+n].view_as(p)); offset+=n
                assign(vec+h*direction); plus=float(objective())
                assign(vec-h*direction); minus=float(objective())
                fd=(plus-minus)/(2*h)
                checks.append({"h":h,"finite_difference":fd,"abs_error":abs(fd-norm)})
    finally:
        with torch.no_grad():
            offset=0
            for p in ps:
                n=p.numel(); p.copy_(vec[offset:offset+n].view_as(p)); offset+=n
    require(torch.equal(torch.nn.utils.parameters_to_vector(ps).detach(),vec),"Gradient check changed initial weights")
    require(any(math.isfinite(c["finite_difference"]) and
                c["abs_error"]<=settings["absolute_tolerance"]+settings["relative_tolerance"]*norm
                for c in checks),"Directional gradient check failed")
    return {"autograd_directional_derivative":norm,"checks":checks,"weights_restored":True}


def run(out):
    cfg=json.loads(PLAN.read_text()); bc=cfg["benchmark"]; oc=cfg["optimizer"]
    lc=cfg["loss"]; gc=cfg["groups"]; ac=oc["adaptive_lr"]
    require(cfg["approval"]["approved"] and not cfg["approval"]["full_run_approved"]
            and (bc["recipe"],bc["fold"],bc["steps"])==(RECIPE,FOLD,STEPS)
            and gc["count"]==3 and gc["seed"]==42 and lc["beta"]==5
            and oc["external_steps"]==3000 and not oc["early_stopping"]
            and oc["max_iter"]==1 and oc["tolerance_grad"]==oc["tolerance_change"]==0
            and ac["patience"]==10 and ac["factor"]==.5,
            "Approved scope mismatch")
    work=WORK/"mlp_lbfgs_smoothmax"/"TRADE_05_fold00"
    require(not work.exists() and not out.exists(),"Existing state; inspect before continuing")
    ledger_hash=sha(WORK/"ledger.json")
    X,y,ids,tr,va,value,row,model_specs,prov,replay_error=prepare()
    groups=make_groups(tr,va,gc["count"],gc["seed"])
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True); torch.manual_seed(42)
    model=make_round2_pipeline(value["candidate"],model_specs).named_steps["model"]
    net=make_network(model,value["candidate"],torch)
    net.load_state_dict({k:torch.tensor(v,dtype=torch.float64) for k,v in value["state_dict"].items()},strict=True)
    net.eval()
    scale=float(value["target_scale"]); center=float(value["target_mean"])
    # Only the original train rows are materialized for the differentiable closure.
    def tensors(indices):
        z=(X[indices]-np.asarray(value["feature_mean"]))/np.asarray(value["feature_scale"])
        t=(y[indices]-center)/scale
        return torch.as_tensor(np.ascontiguousarray(z),dtype=torch.float64),torch.as_tensor(np.ascontiguousarray(t),dtype=torch.float64)
    train_groups=[tensors(g) for g in groups]
    def risks():
        return torch.stack([(net(xx).reshape(-1)-yy).square().mean()*scale**2 for xx,yy in train_groups])
    with torch.no_grad():
        initial=risks().detach().clone()
    require(torch.isfinite(initial).all() and (initial>0).all(),"Invalid baseline group MSE")
    def objective():
        return smoothmax(risks(),initial,lc["beta"])
    group_sizes=torch.tensor([len(g) for g in groups],dtype=torch.float64)
    with torch.no_grad():
        base_rmse=float(torch.sqrt((initial*group_sizes).sum()/group_sizes.sum()))
    require(np.isclose(base_rmse,row["train_metrics"]["rmse"],rtol=1e-10,atol=1e-8),
            "Baseline training RMSE mismatch")
    preflight=gradient_check(net,objective,lc["gradient_preflight"])
    print("SMOOTHMAX_GRADIENT_PREFLIGHT "+canonical(preflight),flush=True)
    optimizer=torch.optim.LBFGS(net.parameters(),lr=oc["lr"],max_iter=oc["max_iter"],
        max_eval=oc["max_eval"],history_size=oc["history_size"],line_search_fn=oc["line_search_fn"],
        tolerance_grad=oc["tolerance_grad"],tolerance_change=oc["tolerance_change"])
    params=list(net.parameters())
    def vector():
        return torch.nn.utils.parameters_to_vector(params).detach().clone()
    def grad_norm():
        return float(torch.sqrt(sum(p.grad.detach().square().sum() for p in params)))
    def diagnose(step,delta,closures,lr,seconds):
        optimizer.zero_grad(set_to_none=True)
        m=risks(); loss=smoothmax(m,initial,lc["beta"])
        require(torch.isfinite(loss),"Nonfinite objective")
        loss.backward(); gn=grad_norm()
        require(math.isfinite(gn) and math.isfinite(delta) and torch.isfinite(vector()).all(),"Nonfinite state")
        optimizer.zero_grad(set_to_none=True)
        ratios=(m.detach()/initial); weights=torch.softmax(lc["beta"]*ratios,dim=0)
        d={"step":step,"train_rmse_MW":float(torch.sqrt((m.detach()*group_sizes).sum()/group_sizes.sum())),
           "objective":float(loss.detach()),"gradient_norm":gn,"weight_delta_l2":delta,
           "closure_evals":closures,"lr_used":lr,"seconds":seconds}
        for i in range(len(groups)):
            d.update({f"group_{i+1}_mse":float(m[i].detach()),f"group_{i+1}_ratio":float(ratios[i]),
                      f"group_{i+1}_weight":float(weights[i])})
        return d
    start_row=diagnose(0,0.,0,float(oc["lr"]),0.)
    require(abs(start_row["objective"]-1.)<1e-12,"Normalized baseline must be one")
    schedule={"best":start_row["objective"],"bad_steps":0}
    start_row.update(lr_next=float(oc["lr"]),lr_reduced=False,bad_steps=0)
    history=[start_row]
    identity={"recipe":RECIPE,"fold":FOLD,"original_fit_key":row["key"],
        "initial_checksum":value["checksum"],"train_provenance":prov,
        "original_train_ids_sha256":digest(ids[tr].tolist()),
        "excluded_cv_ids_sha256":digest(ids[va].tolist()),
        "group_ids_sha256":[digest(ids[g].tolist()) for g in groups],
        "group_sizes":[len(g) for g in groups],"baseline_group_mse":initial.tolist(),
        "objective_config":lc,"optimizer_config":oc}
    work.mkdir(parents=True,exist_ok=False)
    def checkpoint(step):
        path=work/f"checkpoint_{step:04d}.pt"
        payload={"format":1,"identity":identity,"step":step,"model_state":net.state_dict(),
                 "optimizer_state":optimizer.state_dict(),"scheduler_state":dict(schedule),
                 "original_snapshot":value,"history":history,"gradient_preflight":preflight}
        h=atomic_checkpoint(path,payload)
        saved=torch.load(path,map_location="cpu",weights_only=True)
        require(identical(payload,saved),"Checkpoint readback mismatch")
        print("SMOOTHMAX_CHECKPOINT "+canonical({"step":step,"sha256":h,
              "file":str(path.relative_to(ROOT))}),flush=True)
        return h
    checkpoint(0); print("SMOOTHMAX_STEP "+canonical(start_row),flush=True)
    start=time.perf_counter(); last_hash=None
    for step in range(1,STEPS+1):
        require(not (WORK/"STOP").exists(),"STOP requested; inspect checkpoint")
        before=vector(); lr=float(optimizer.param_groups[0]["lr"]); count=0
        def closure():
            nonlocal count
            count+=1
            optimizer.zero_grad(set_to_none=True)
            loss=objective()
            require(torch.isfinite(loss),"Nonfinite closure")
            loss.backward()
            require(math.isfinite(grad_norm()),"Nonfinite closure gradient")
            return loss
        tick=time.perf_counter()
        optimizer.step(closure)
        d=diagnose(step,float(torch.linalg.vector_norm(vector()-before)),count,lr,0.)
        d["seconds"]=time.perf_counter()-tick
        schedule,next_lr,reduced=adaptive_step(schedule,d["objective"],lr,ac)
        optimizer.param_groups[0]["lr"]=next_lr
        d.update(lr_next=next_lr,lr_reduced=reduced,bad_steps=schedule["bad_steps"])
        history.append(d)
        print("SMOOTHMAX_STEP "+canonical(d),flush=True)
        if step%bc["checkpoint_interval"]==0 or step==STEPS:
            last_hash=checkpoint(step)
    elapsed=time.perf_counter()-start
    # Evaluation only, after terminal checkpoint; no gradient or selection uses this metric.
    with torch.no_grad():
        vx,vy=tensors(va)
        cv_final=float(torch.sqrt((net(vx).reshape(-1)-vy).square().mean()*scale**2))
    require(math.isfinite(cv_final) and len(history)==101 and last_hash is not None
            and sha(WORK/"ledger.json")==ledger_hash,"Incomplete benchmark or changed historical ledger")
    out.mkdir(parents=True,exist_ok=False); write_csv(out/"history.csv",history)
    manifest={"source_commit":git("rev-parse","HEAD").decode().strip(),"plan_sha256":sha(PLAN),
              "recipe":RECIPE,"fold":FOLD,"original_fit_key":row["key"],
              "initial_checksum":value["checksum"],"historical_ledger_sha256":ledger_hash,
              "historical_completed_fits":10820,"partial_continuation_fits":1,"new_completed_fits":0,
              "checkpoint_sha256":last_hash,"checkpoint_step":STEPS,
              "checkpoint_local_path":str((work/"checkpoint_0100.pt").relative_to(ROOT)),
              "steps":STEPS,"gradient_rows":len(tr),"excluded_cv_rows":len(va),
              "group_sizes":identity["group_sizes"],"group_ids_sha256":identity["group_ids_sha256"],
              "gradient_preflight":preflight,"initial":history[0],"endpoint":history[-1],
              "cv_initial_rmse_MW":row["metrics"]["rmse"],"cv_endpoint_rmse_MW":cv_final,
              "cv_gradient_access":False,"cv_scheduler_access":False,
              "closure_evals":sum(r["closure_evals"] for r in history),
              "diagnostic_backward_evals":len(history),"preflight_backward_evals":1,
              "effective_weight_updates":sum(r["weight_delta_l2"]>0 for r in history),
              "lr_reductions":sum(r["lr_reduced"] for r in history),"elapsed_seconds":elapsed,
              "replay_max_abs_MW":replay_error,"development_validation":"NOT_ACCESSED",
              "final_test":"LOCKED","files":{"history.csv":sha(out/"history.csv")}}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    print("SMOOTHMAX_BENCH_SUMMARY "+canonical(manifest),flush=True); print(PASS,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--authorize-benchmark",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(); out=a.output.resolve()
    require(a.authorize_benchmark and out.name=="publish"
            and out.parent.parent==(ROOT/"scratch").resolve(),"Benchmark authorization/output required")
    with (WORK/"controller.lock").open("a+b") as control:
        fcntl.flock(control.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (WORK/"workers.lock").open("a+b") as guard:
            fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(out)

if __name__=="__main__":
    main()
