"""Frozen-weight landscape diagnostics; no fit, optimizer step or final test."""
import argparse
import csv
import fcntl
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from run_mlp_lbfgs_smoothmax_full import (
    ROOT, WORK, pinned, load_sources, original, new_net, tensors,
    load_validation, summarize, specs, load_train, make_groups, smoothmax,
    identical, canonical, digest, sha, git, require, write_csv,
)

PLAN=ROOT/"configs/mlp_landscape_diagnostics.json"
COMMIT="686d5780d58682126f2dc2b47b3cfe0215771bdb"
REL="results/validation/mlp_lbfgs_smoothmax_full/"
PASS="LANDSCAPE_PASS; 620 CHECKPOINTS; 180 INTERPOLATIONS; 480 PERTURBATIONS; ZERO FITS; FINAL TEST LOCKED"


def vector(net):
    return torch.nn.utils.parameters_to_vector(net.parameters()).detach().clone()


def assign(net,v):
    with torch.no_grad():
        offset=0
        for p in net.parameters():
            n=p.numel(); p.copy_(v[offset:offset+n].view_as(p)); offset+=n
        require(offset==v.numel(),"Parameter vector size mismatch")


def perturbation(net,seed):
    """Unit random direction per tensor, scaled by that tensor's weight norm."""
    gen=torch.Generator(device="cpu").manual_seed(seed)
    pieces=[]
    for p in net.parameters():
        x=p.detach(); d=torch.randn(x.shape,dtype=x.dtype,generator=gen)
        pieces.append((d*(torch.linalg.vector_norm(x)/torch.linalg.vector_norm(d))).reshape(-1))
    return torch.cat(pieces)


def lanczos_extremes(net,objective,iterations,seed):
    """Fully reorthogonalized Lanczos on local autograd HVP; approximate extremes."""
    ps=list(net.parameters())
    loss=objective()
    g=torch.autograd.grad(loss,ps,create_graph=True)
    flat=torch.cat([v.reshape(-1) for v in g])
    gen=torch.Generator(device="cpu").manual_seed(seed)
    q=torch.randn(flat.shape,dtype=flat.dtype,generator=gen); q/=torch.linalg.vector_norm(q)
    basis=[]; diagonal=[]; off=[]; prev=None; beta=0.
    for k in range(iterations):
        hv=torch.autograd.grad((flat*q).sum(),ps,retain_graph=True)
        z=torch.cat([v.detach().reshape(-1) for v in hv])
        require(torch.isfinite(z).all(),"Nonfinite HVP")
        if prev is not None: z=z-beta*prev
        a=float(torch.dot(q,z)); z=z-a*q
        basis.append(q); diagonal.append(a)
        for _ in range(2):
            for v in basis: z=z-torch.dot(v,z)*v
        beta=float(torch.linalg.vector_norm(z))
        if k==iterations-1 or beta<1e-12: break
        off.append(beta); prev,q=q,z/beta
    T=np.diag(diagonal)
    if off: T+=np.diag(off,1)+np.diag(off,-1)
    eigen=np.linalg.eigvalsh(T)
    return {"ritz_min":float(eigen[0]),"ritz_max":float(eigen[-1]),"hvp_count":len(diagonal),
            "last_residual_beta":beta}


def aggregate(rows,keys,metrics):
    result=[]
    for group in sorted({tuple(r[k] for k in keys) for r in rows}):
        rr=[r for r in rows if tuple(r[k] for k in keys)==group]
        d=dict(zip(keys,group));d["n"]=len(rr)
        for k in metrics:
            v=np.asarray([r[k] for r in rr],dtype=float)
            d[k+"_mean"]=float(v.mean());d[k+"_sd"]=float(v.std(ddof=1)) if len(v)>1 else 0.
        result.append(d)
    return result


def run(out):
    cfg=json.loads(PLAN.read_text())
    require(cfg["approval"]["approved"] and cfg["source_commit"]==COMMIT
            and cfg["anchors"]==["TRADE_05","SENS_11"] and cfg["folds"]==10
            and cfg["checkpoint_steps"]==list(range(0,3001,100))
            and cfg["interpolation_alphas"]==[i/10 for i in range(11)]
            and cfg["perturbation"]["steps"]==cfg["hessian"]["steps"]==[0,3000]
            and cfg["perturbation"]["directions"]==3 and cfg["perturbation"]["relative_layer_norms"]==[.001,.01]
            and cfg["perturbation"]["signs"]==[-1,1] and cfg["hessian"]["lanczos_iterations"]==12,
            "Diagnostic scope mismatch")
    require(not out.exists(),"Output already exists")
    manifest=json.loads(pinned(COMMIT,REL+"manifest.json"))
    raw=pinned(COMMIT,REL+"fold_metrics.csv")
    require(sha(ROOT/REL/"fold_metrics.csv")==manifest["files"]["fold_metrics.csv"]
            and manifest["new_completed_fits"]==20 and manifest["final_test"]=="LOCKED","Prior evidence mismatch")
    original_ledger=WORK/"ledger.json"; cont=WORK/"mlp_lbfgs_smoothmax_full"/"continuation_ledger.json"
    ledger_hashes=[sha(original_ledger),sha(cont)]
    require(ledger_hashes==[manifest["historical_ledger_sha256"],manifest["continuation_ledger_sha256"]],
            "Historical ledger hash mismatch")
    ledger=json.loads(original_ledger.read_text())
    completed={a["key"] for a in ledger["attempts"] if a["status"]=="completed" and a["partition"]=="train"}
    require(len(completed)==10820==len(ledger["attempts"]) and not ledger["active"],"Original ledger mismatch")
    c=json.loads(cont.read_text()); done={a["key"] for a in c["attempts"] if a["status"]=="completed"}
    require(len(done)==20==len(c["attempts"]) and not c["active"],"Continuation ledger mismatch")
    records={(r["recipe"],int(r["fold"])):r for r in csv.DictReader(raw.decode().splitlines())}
    require(set(records)=={(r,f) for r in cfg["anchors"] for f in range(10)}
            and {r["continuation_fit_key"] for r in records.values()}==done,"Fold records mismatch")
    sources=load_sources()
    X,y,ids,prov=load_train("ccpp");X=np.asarray(X,dtype=np.float64);y=np.asarray(y,dtype=np.float64);ids=np.asarray(ids)
    torch.set_num_threads(cfg["execution"]["threads"]);torch.use_deterministic_algorithms(True);torch.manual_seed(42)
    model_specs=specs(ROOT)
    # Development holdout is evaluation-only; never used in objective or perturbation.
    vx,vy,vids,vhash=load_validation(ids,prov["features"])
    require(vhash==manifest["validation_sha256"] and digest(vids.tolist())==manifest["validation_ids_sha256"],
            "Development validation identity mismatch")
    checkpoints=[]; inter=[]; pert=[]; hess=[]
    start=time.perf_counter()
    for rid in cfg["anchors"]:
        for fold in range(10):
            rec=records[(rid,fold)]
            row,value,tr,va,oldval=original(rid,fold,sources[rid],X,y,ids,prov,model_specs,completed)
            terminal=ROOT/rec["terminal_checkpoint"]
            require(sha(terminal)==rec["terminal_sha256"],"Terminal checkpoint checksum mismatch")
            end=torch.load(terminal,map_location="cpu",weights_only=True)
            identity=end["identity"]; hist=end["history"]
            require(end["step"]==3000 and len(hist)==3001 and [r["step"] for r in hist]==list(range(3001))
                    and end["original_snapshot"]==value and identity["recipe"]==rid and identity["fold"]==fold
                    and identity["original_fit_key"]==row["key"] and identity["initial_checksum"]==value["checksum"]
                    and identity["original_train_ids_sha256"]==digest(ids[tr].tolist())
                    and identity["excluded_cv_ids_sha256"]==digest(ids[va].tolist()),"Terminal identity mismatch")
            net=new_net(value,model_specs); origin=vector(net)
            scale=float(value["target_scale"]); center=float(value["target_mean"])
            tx,ty=tensors(X,y,value,tr); cx,cy=tensors(X,y,value,va)
            dx,dy=tensors(vx,vy,value,np.arange(len(vy)))
            groups=make_groups(tr,va,3,42)
            require(identity["group_ids_sha256"]==[digest(ids[g].tolist()) for g in groups],"Group identity mismatch")
            gt=[tensors(X,y,value,g) for g in groups]
            base=torch.tensor(identity["baseline_group_mse"],dtype=torch.float64)
            def objective():
                risks=torch.stack([(net(xx).reshape(-1)-yy).square().mean()*scale**2 for xx,yy in gt])
                return smoothmax(risks,base,5)
            with torch.no_grad():
                require(abs(float(objective())-1)<1e-10,"Original normalized objective mismatch")
            def score(dev=False):
                with torch.no_grad():
                    def rmse(xx,yy):
                        return float(torch.sqrt((net(xx).reshape(-1)-yy).square().mean()*scale**2))
                    t=rmse(tx,ty);cv=rmse(cx,cy)
                    d={"train_rmse":t,"cv_rmse":cv,"cv_gap":cv-t,"objective":float(objective())}
                    if dev:
                        pred=net(dx).numpy().reshape(-1)*scale+center
                        m=summarize(vy,pred,scale)
                        d.update({"val_rmse":m["rmse"],"val_mae":m["mae"],"val_r2":m["r2"],"val_gap":m["rmse"]-t})
                    require(all(math.isfinite(v) for v in d.values()),"Nonfinite score")
                    return d
            net.load_state_dict(end["model_state"],strict=True); last=vector(net)
            for step in cfg["checkpoint_steps"]:
                if step==0: assign(net,origin)
                elif step==3000: assign(net,last)
                else:
                    path=terminal.parent/f"checkpoint_{step:04d}.pt"
                    cp=torch.load(path,map_location="cpu",weights_only=True)
                    require(cp["step"]==step and cp["identity"]==identity and cp["original_snapshot"]==value
                            and identical(cp["history"],hist[:step+1]),"Intermediate checkpoint identity/history mismatch")
                    net.load_state_dict(cp["model_state"],strict=True)
                d=score(True)
                require(np.isclose(d["train_rmse"],hist[step]["train_rmse_MW"],rtol=1e-10,atol=1e-8)
                        and np.isclose(d["objective"],hist[step]["objective"],rtol=1e-10,atol=1e-10),"Checkpoint metric replay mismatch")
                if step in (0,3000):
                    phase="initial" if step==0 else "final"
                    require(all(np.isclose(d[k],float(rec[phase+"_"+name]),rtol=1e-10,atol=1e-8)
                                for k,name in (("train_rmse","train_rmse"),("cv_rmse","cv_rmse"),("val_rmse","validation_rmse"))),
                            "Published endpoint replay mismatch")
                checkpoints.append({"recipe":rid,"fold":fold,"step":step,**d})
            # Interpolations and perturbations are diagnostics, not selectable candidates.
            for a in cfg["interpolation_alphas"]:
                if a in (0.,1.): continue
                assign(net,origin+a*(last-origin))
                inter.append({"recipe":rid,"fold":fold,"alpha":a,**score()})
            for step,anchor in ((0,origin),(3000,last)):
                assign(net,anchor); base_score=score()
                for direction in range(cfg["perturbation"]["directions"]):
                    assign(net,anchor)
                    v=perturbation(net,cfg["perturbation"]["seed"]+fold*100+direction)
                    for radius in cfg["perturbation"]["relative_layer_norms"]:
                        for sign in cfg["perturbation"]["signs"]:
                            assign(net,anchor+sign*radius*v); d=score()
                            pert.append({"recipe":rid,"fold":fold,"step":step,"direction":direction,
                                         "radius":radius,"sign":sign,**d,
                                         "objective_delta":d["objective"]-base_score["objective"],
                                         "cv_rmse_delta":d["cv_rmse"]-base_score["cv_rmse"]})
                assign(net,anchor)
                h=lanczos_extremes(net,objective,cfg["hessian"]["lanczos_iterations"],cfg["hessian"]["seed"]+fold)
                hess.append({"recipe":rid,"fold":fold,"step":step,**h})
            print("LANDSCAPE_FOLD "+canonical({"recipe":rid,"fold":fold,"elapsed_seconds":time.perf_counter()-start}),flush=True)
    require((len(checkpoints),len(inter),len(pert),len(hess))==(620,180,480,40)
            and [sha(original_ledger),sha(cont)]==ledger_hashes,"Diagnostic count/ledger mismatch")
    summary=aggregate(checkpoints,["recipe","step"],["train_rmse","cv_rmse","cv_gap","objective","val_rmse","val_mae","val_r2","val_gap"])
    rule=sources["TRADE_05"][0]["tradeoff"];lo,hi=rule["bounds"]["rmse"];a,b=rule["bounds"]["gap"]
    for r in summary:
        x=(r["val_rmse_mean"]-lo)/(hi-lo);z=(r["val_gap_mean"]-a)/(b-a)
        r["tradeoff_distance"]=math.sqrt(.5*x*x+.5*z*z)
        r["outside_original_bounds"]=not(0<=x<=1 and 0<=z<=1)
    summary.sort(key=lambda r:(r["tradeoff_distance"],r["val_rmse_mean"],r["recipe"],r["step"]))
    # Include actual endpoints in the interpolation curve without new evaluation.
    endpoints=[{"recipe":r["recipe"],"fold":r["fold"],"alpha":r["step"]/3000,
                **{k:r[k] for k in ("train_rmse","cv_rmse","cv_gap","objective")}}
               for r in checkpoints if r["step"] in (0,3000)]
    interp_summary=aggregate(inter+endpoints,["recipe","alpha"],["train_rmse","cv_rmse","objective"])
    pert_summary=aggregate(pert,["recipe","step","radius"],["objective_delta","cv_rmse_delta"])
    out.mkdir(parents=True,exist_ok=False)
    for name,rr in (("checkpoint_folds.csv",checkpoints),("checkpoint_ranking.csv",summary),
                    ("interpolation_folds.csv",inter+endpoints),("interpolation_summary.csv",interp_summary),
                    ("perturbation_folds.csv",pert),("perturbation_summary.csv",pert_summary),
                    ("hessian.csv",hess)):
        write_csv(out/name,rr)
    m={"source_commit":git("rev-parse","HEAD").decode().strip(),"plan_sha256":sha(PLAN),
       "input_evidence_commit":COMMIT,"historical_completed_fits":10840,"new_fits":0,
       "checkpoint_evaluations":len(checkpoints),"interpolation_interior_evaluations":len(inter),
       "perturbation_evaluations":len(pert),"hessian_sites":len(hess),"hvp_count":sum(r["hvp_count"] for r in hess),
       "validation_evaluations":len(checkpoints),"validation_predictions":len(checkpoints)*len(vy),
       "validation_sha256":vhash,"original_ledger_sha256":ledger_hashes[0],"continuation_ledger_sha256":ledger_hashes[1],
       "intermediate_checkpoint_verification":"identity, history-prefix and metric replay; terminal checksum pinned",
       "final_test":"LOCKED","elapsed_seconds":time.perf_counter()-start,
       "files":{p.name:sha(p) for p in sorted(out.iterdir())}}
    (out/"manifest.json").write_text(json.dumps(m,indent=2,allow_nan=False)+"\n")
    print("LANDSCAPE_COUNTS "+canonical(m),flush=True)
    for r in summary[:10]: print("LANDSCAPE_RANK "+canonical(r),flush=True)
    print(PASS,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument("--authorize-diagnostics",action="store_true")
    p.add_argument("--output",type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    require(a.authorize_diagnostics and out.name=="publish" and out.parent.parent==(ROOT/"scratch").resolve(),
            "Authorization/output required")
    with (WORK/"controller.lock").open("a+b") as ctl:
        fcntl.flock(ctl.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (WORK/"workers.lock").open("a+b") as guard:
            fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(out)

if __name__=="__main__":
    main()
