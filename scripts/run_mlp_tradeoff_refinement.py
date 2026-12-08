"""Seven approved recipes, fixed original CV, development validation only."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import shutil
import signal
import sys
import time

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from cv_engine import canonical,digest,folds,metrics
from grid_controller import audit_existing,GridPaused,save_or_verify,read_checkpoint
from fit_ledger import FitLedger
from model_factory import specs
from mlp_sensitivity_engine import load_sensitivity_plan,build_sensitivity_index
from mlp_sensitivity_controller import audit_models as audit_sens
from mlp_tradeoff_controller import audit_models,run_tradeoff_study
from mlp_tradeoff_engine import model_path,read_model,predict_snapshot
from run_cv_grid import current_provenance
from run_mlp_epoch_study import reconstruct_prior
from run_mlp_sensitivity import epoch_evidence
from run_cv_pilot import sha
from run_mlp_holdout_inference import (evidence,git,load_validation,require,
    summarize,write_csv,density_svg)

WORK=ROOT/"scratch/real_cv"
PLAN=ROOT/"configs/mlp_tradeoff_refinement_proposal.json"
ANCHORS=("SENS_03","SENS_11","SENS_10")
HOLDOUT_COMMIT="bf96980b3bd80648619e690db1d478d014efd82f"
HOLDOUT_REL="results/validation/mlp_holdout_inference/"
PASS="TRADE_PASS; 140 FITS; 10820 TOTAL; 70 VALIDATION SNAPSHOTS; 99470 PREDICTIONS; FINAL TEST LOCKED"


def entries_from(cfg,old):
    require(cfg["approval"]["approved"] is True
            and tuple(cfg["student_shortlist"])==ANCHORS,"Approval mismatch")
    expected=[("explicit_L2",[.00005,.000075,.000125,.00015]),
              ("dropout",[.125,.15,.175])]
    require([(r["axis"],r["values"]) for r in cfg["new_recipes"]]==expected,
            "Approved grid mismatch")
    entries={}
    for axis,values in expected:
        anchor="SENS_03" if axis=="explicit_L2" else "SENS_10"
        original=old[anchor]["refit"]
        for v in values:
            q={**original["sensitivity"],"axis":axis,"value":v,
               "l2_lambda":v if axis=="explicit_L2" else 0.,
               "dropout":v if axis=="dropout" else 0.}
            c={**original,"sensitivity":q,"params":dict(original["params"])}
            rid=f"TRADE_{len(entries)+1:02d}"
            entries[rid]={s:{**c,"epoch_stage":s} for s in ("monitor","refit")}
    # Compare mathematical configuration (not descriptive anchor label).
    def signature(c):
        q=c["sensitivity"]
        return digest({"params":c["params"],"scaler":c["scaler"],
           "policy":c["epoch_policy"],"stage":c["epoch_stage"],
           "q":{k:q[k] for k in ("l2_lambda","dropout","fraction","outer_seed","inner_seed")}})
    historic={signature(c) for v in old.values() for c in v.values()}
    new={signature(c) for v in entries.values() for c in v.values()}
    require(len(new)==14 and not historic&new,"Duplicate fit recipe")
    return entries


def tradeoff(rmse,gap,rule):
    require(rule["weights"]=={"rmse":.5,"gap":.5} and rule["clipping"] is False,
            "Approved tradeoff rule mismatch")
    a,b=rule["bounds"]["rmse"]; c,d=rule["bounds"]["gap"]
    require(b>a and d>c,"Invalid bounds")
    x=(rmse-a)/(b-a); y=(gap-c)/(d-c)
    return x,y,float(np.sqrt(.5*x*x+.5*y*y))


def prior_validation():
    prefix=git("rev-parse","--show-prefix").decode().strip()
    data={}
    for name in ("manifest.json","summary.csv","fold_metrics.csv"):
        rel=HOLDOUT_REL+name
        raw=(ROOT/rel).read_bytes()
        require(git("show",HOLDOUT_COMMIT+":"+prefix+rel)==raw,
                "Prior validation evidence changed")
        data[name]=raw
    manifest=json.loads(data["manifest.json"])
    require(manifest["snapshot_evaluations"]==90 and manifest["final_test"]=="LOCKED"
            and manifest["validation_rows"]==1421,"Prior holdout mismatch")
    for name in ("summary.csv","fold_metrics.csv"):
        require(sha(ROOT/HOLDOUT_REL/name)==manifest["files"][name],"Prior CSV hash mismatch")
    rows=list(csv.DictReader(data["summary.csv"].decode().splitlines()))
    require(len(rows)==9 and len({r["recipe"] for r in rows})==9,"Prior summary coverage")
    return manifest,[{k:(v if k=="recipe" else float(v)) for k,v in r.items()}
                     for r in rows if r["recipe"] in ANCHORS]


def validation(out,rows,pool,base_prov,model_specs,cfg,prior,anchors,ledger_hash):
    X,y,ids=pool
    X=np.asarray(X,dtype=float); y=np.asarray(y,dtype=float); ids=np.asarray(ids)
    partitions=folds(X,y,False)
    selected=[]
    for r in rows:
        for i,key in enumerate(r["fold_keys"]):
            row=read_checkpoint(WORK/"folds",key)
            tr,va=partitions[i]
            ident=row["identity"]
            require(row["score_scope"]=="outer_cv" and ident["fold"]==i
                    and ident["candidate"]==r["candidate"]
                    and ident["provenance"]["data"]==base_prov["data"]
                    and row["fit_row_ids"]==ids[tr].tolist()
                    and row["score_row_ids"]==ids[va].tolist()
                    and np.array_equal(y[va],row["actual"])
                    and row["model_checksum"]==r["model_checksums"][i],"Refit identity mismatch")
            value=read_model(model_path(WORK/"folds",key),row["model_checksum"])
            p=predict_snapshot(value,X[va],model_specs)
            err=float(np.max(np.abs(p-np.asarray(row["predictions"]))))
            require(np.allclose(p,row["predictions"],rtol=1e-10,atol=1e-8)
                    and np.isclose(metrics(y[va],p)["rmse"],r["fold_scores"][i],
                                   rtol=1e-10,atol=1e-8),"Replay mismatch")
            selected.append((r["recipe_id"],i,key,value,err))
    require(len(selected)==len({v[2] for v in selected})==70,"Replay coverage")
    print("TRADE_REPLAY_PASS 70",flush=True)
    vx,vy,vids,vhash=load_validation(ids,base_prov["data"]["features"])
    require(vhash==prior["validation_sha256"] and digest(vids.tolist())==prior["validation_ids_sha256"]
            and base_prov["data"]["train_sha256"]==prior["train_sha256"],
            "Development data differs from prior validation")
    out.mkdir(parents=True,exist_ok=False)
    records=[]; preds={r["recipe_id"]:[] for r in rows}
    for rid,i,key,value,err in selected:
        t=time.perf_counter(); p=predict_snapshot(value,vx,model_specs)
        records.append({"recipe":rid,"fold":i,"fit_key":key,
            "model_checksum":value["checksum"],"epoch":value["epoch"],
            "target_scale":value["target_scale"],"cv_replay_max_abs_MW":err,
            "inference_seconds":time.perf_counter()-t,**summarize(vy,p,value["target_scale"])})
        preds[rid].append(p)
    summary=[]
    for r in rows:
        rid=r["recipe_id"]
        rr=[v for v in records if v["recipe"]==rid]
        s={"recipe":rid,"cv_rmse":r["mean"],"train_rmse":r["train_scalar_metrics"]["rmse"]["mean"],
           "cv_gap":r["generalization_gap"]}
        for k in ("rmse","mae","mse","r2","normalized_mse","mean_signed_error"):
            vals=[v[k] for v in rr]
            s["validation_"+k+"_mean"]=float(np.mean(vals))
            s["validation_"+k+"_sd"]=float(np.std(vals,ddof=1))
        s["validation_minus_cv_rmse"]=s["validation_rmse_mean"]-s["cv_rmse"]
        summary.append(s)
    allrows=summary+anchors
    oldmap={r["recipe"]:r for r in anchors}
    rule=cfg["protocol"]["tradeoff"]
    for s in allrows:
        rid=s["recipe"]
        s["validation_gap"]=s["validation_rmse_mean"]-s["train_rmse"]
        x,y,d=tradeoff(s["validation_rmse_mean"],s["validation_gap"],rule)
        s.update(normalized_rmse=x,normalized_gap=y,tradeoff_distance=d,
                 source="reused" if rid in oldmap else "new",
                 outside_original_bounds=not (0<=x<=1 and 0<=y<=1))
    allrows.sort(key=lambda r:(r["tradeoff_distance"],r["validation_rmse_mean"],r["recipe"]))
    require(sha(WORK/"ledger.json")==ledger_hash,"Ledger changed during inference")
    np.savez_compressed(out.parent/"validation_predictions.npz",row_ids=vids,actual=vy,
                        **{rid:np.stack(v) for rid,v in preds.items()})
    allp=np.concatenate([np.stack(v).ravel() for v in preds.values()])
    bounds=(float(min(vy.min(),allp.min())),float(max(vy.max(),allp.max())))
    maxres=max(float(np.max(np.abs(np.stack(v)-vy))) for v in preds.values())
    for rid,v in preds.items():
        density_svg(out/(rid+".svg"),rid,vy,np.stack(v),bounds,(-maxres,maxres))
    write_csv(out/"summary.csv",allrows)
    write_csv(out/"fold_metrics.csv",records)
    manifest={"source_commit":git("rev-parse","HEAD").decode().strip(),
              "prior_validation_commit":HOLDOUT_COMMIT,"plan_sha256":sha(PLAN),
              "validation_sha256":vhash,"validation_ids_sha256":digest(vids.tolist()),
              "ledger_sha256":ledger_hash,"historical_fits":10680,"new_fits":140,
              "total_fits":10820,"snapshot_evaluations":70,"predictions":99470,
              "validation_rows":1421,"reused_anchors":list(ANCHORS),
              "final_test":"LOCKED","tradeoff":rule,
              "note":"Development validation; SD over shared validation rows across snapshots, not independent uncertainty. Fixed ideal distance is nonmonotonic outside original bounds; flagged, no clipping or automatic final selection.",
              "files":{p.name:sha(p) for p in sorted(out.iterdir())}}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    for s in allrows: print("TRADE_VALIDATION "+canonical(s),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--authorize-tradeoff",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,choices=(1,2),default=2)
    a=p.parse_args()
    require(a.authorize_tradeoff,"Explicit authorization required")
    out=a.output.resolve()
    require(out.parent.parent==(ROOT/"scratch").resolve() and out.name=="publish" and not out.exists(),
            "Dedicated scratch output required")
    cfg=json.loads(PLAN.read_text())
    require(cfg["accounting"]["new_fits"]==140,"Fit scope mismatch")
    prior,anchors=prior_validation()
    require(len(anchors)==3,"Anchor coverage")
    require((WORK/"ledger.json").is_file() and shutil.disk_usage(WORK).free>2*1024**3,"Workspace/disk")
    stopped=False
    def stop(signum,frame):
        nonlocal stopped
        stopped=True
        print("STOP requested; finish active batch",flush=True)
    signal.signal(signal.SIGINT,stop); signal.signal(signal.SIGTERM,stop)
    with (WORK/"controller.lock").open("a+b") as control:
        fcntl.flock(control.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (WORK/"workers.lock").open("a+b") as guard:
            fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            print("TRADE_PREFLIGHT reconstructing historical identities",flush=True)
            pools,base=current_provenance(); model_specs=specs(ROOT)
            historical,k0,i0=reconstruct_prior(WORK,pools,base,model_specs)
            es,k1,i1=epoch_evidence(WORK,pools,base,model_specs)
            oldrows,_=evidence()
            _,old=load_sensitivity_plan(ROOT)
            cpool={"ccpp":pools["ccpp"]}
            oldhash={f:sha(ROOT/f) for f in ("src/mlp_sensitivity_engine.py",
                "src/mlp_sensitivity_controller.py","src/mlp_split_audit.py",
                "src/mlp_epoch_engine.py","src/mlp_epoch_controller.py","src/round2_factory.py",
                "src/refinement_factory.py","configs/mlp_overfitting_sensitivity_proposal.json")}
            oldprov={"ccpp":{**base["ccpp"],"phase":"mlp_overfitting_sensitivity","sensitivity_hashes":oldhash}}
            i2=build_sensitivity_index([c for v in old.values() for c in v.values()],model_specs,cpool,oldprov)
            sr=[r for k,r in oldrows.items() if k.startswith("SENS_")]
            k2={k for r in sr for k in r["fold_keys"]+r["monitor_fold_keys"]}
            require(len(k2)==560 and set(i2.values())==k2
                    and json.loads((WORK/"mlp_overfitting_sensitivity/summary.json").read_text())["candidates"]==sr,
                    "Previous sensitivity evidence mismatch")
            required=k0|k1|k2
            require(len(required)==10680,"Historical identity overlap")
            entries=entries_from(cfg,old)
            h={f:sha(ROOT/f) for f in ("src/mlp_tradeoff_engine.py","src/mlp_tradeoff_controller.py",
                 "src/mlp_sensitivity_engine.py","src/mlp_sensitivity_controller.py",
                 "src/round2_factory.py","src/refinement_factory.py","configs/mlp_tradeoff_refinement_proposal.json")}
            prov={"ccpp":{**base["ccpp"],"phase":"mlp_tradeoff_refinement","tradeoff_hashes":h}}
            plan=[c for v in entries.values() for c in v.values()]
            index=build_sensitivity_index(plan,model_specs,cpool,prov)
            union={**i0,**i1,**i2,**index}
            require(len(index)==140 and len(union)==len(set(union.values()))==10820,"New fit overlap")
            done=audit_existing(WORK,union,required_keys=required,cap=None)
            audit_sens(WORK,k2); audit_models(WORK,done-required)
            save_or_verify(WORK/"mlp_tradeoff_refinement/manifest.json",
                {"phase":"mlp_tradeoff_refinement","prior_keys_sha256":digest(sorted(required)),
                 "plan_sha256":digest(plan),"provenance":prov,"new_fits":140})
        print("TRADE_START "+canonical({"prior":10680,"completed":len(done)-10680,"total":140}),flush=True)
        try:
            result=run_tradeoff_study(entries,model_specs,cpool,prov,WORK,index,done-required,
               workers=a.workers,should_stop=lambda:stopped or (WORK/"STOP").exists(),
               emit=lambda line:print(line,flush=True))
        except GridPaused:
            done=audit_existing(WORK,union,required_keys=required,cap=None)
            audit_models(WORK,done-required)
            print(f"TRADE_PAUSED {len(done)-10680}/140; FINAL TEST LOCKED",flush=True)
            return 0
        done=audit_existing(WORK,union,required_keys=required,cap=None)
        audit_models(WORK,done-required)
        require(len(done)==10820 and result["new_fits"]==140 and result["candidate_count"]==7,
                "Incomplete refinement")
        print("TRADE_LEDGER "+canonical(FitLedger(WORK/"ledger.json",cap=None).summary()),flush=True)
        if stopped:
            print("TRADE_PAUSED 140/140; FINAL TEST LOCKED",flush=True)
            return 0
        validation(out,result["candidates"],pools["ccpp"],base["ccpp"],model_specs,cfg,
                   prior,anchors,sha(WORK/"ledger.json"))
        print(PASS,flush=True)
    return 0


if __name__=="__main__":
    sys.exit(main())
