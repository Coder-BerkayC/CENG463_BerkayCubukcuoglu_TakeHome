"""Replay selected trained TRADE_05 AdamW refits, no new fit or final test."""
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
    ROOT, WORK, pinned, load_sources, original, specs, load_train,
    load_validation, summarize, digest, sha, git, require, write_csv, read_checkpoint, trade,
)
from run_mlp_landscape_diagnostics import aggregate
from mlp_sensitivity_engine import key_for

PLAN=ROOT/"configs/trade05_selected_recipe.json"
LAND="f0dd1a248d1d4c4b78b8a5184fb522038dcd1c96"
PASS="TRADE05_REPORT_PASS; 10 TRAINED REFITS; ZERO FITS; FINAL TEST LOCKED"


def density_plot(path, bins_out, title, x, y, residual=False):
    """Publish binned counts instead of identifiable sample-level labels."""
    x=np.asarray(x); y=np.asarray(y)
    require(x.shape==y.shape and x.ndim==1 and len(x)>0,"Invalid plot arrays")
    if residual:
        xlim=(float(x.min()),float(x.max()))
        edge=max(float(np.max(np.abs(y))),1e-9); ylim=(-edge,edge)
    else:
        lo=float(min(x.min(),y.min())); hi=float(max(x.max(),y.max()))
        xlim=ylim=(lo,hi)
    H,xe,ye=np.histogram2d(x,y,bins=55,range=[xlim,ylim])
    require(int(H.sum())==len(x),"Density count mismatch")
    rows=[{"x_left":float(xe[i]),"x_right":float(xe[i+1]),"y_bottom":float(ye[j]),
           "y_top":float(ye[j+1]),"count":int(H[i,j])} for i,j in np.argwhere(H>0)]
    write_csv(bins_out,rows)
    x0,y0,w,h=85,65,460,420
    mx=lambda a:x0+(a-xlim[0])/(xlim[1]-xlim[0])*w
    my=lambda a:y0+h-(a-ylim[0])/(ylim[1]-ylim[0])*h
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="640" height="570" viewBox="0 0 640 570">',
           '<rect width="640" height="570" fill="white"/>',
           '<g font-family="sans-serif" font-size="12" fill="#222">',
           f'<text x="320" y="27" text-anchor="middle" font-size="16">{title}</text>']
    for i,j in np.argwhere(H>0):
        alpha=.12+.88*np.log1p(H[i,j])/np.log1p(H.max())
        parts.append(f'<rect x="{mx(xe[i]):.3f}" y="{my(ye[j+1]):.3f}" width="{w/55:.3f}" height="{h/55:.3f}" fill="#2166ac" opacity="{alpha:.3f}"/>')
    a,b=xlim; c,d=(0,0) if residual else xlim
    parts.append(f'<path d="M {mx(a):.3f} {my(c):.3f} L {mx(b):.3f} {my(d):.3f}" stroke="#a34c19" stroke-dasharray="6 4" fill="none"/>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="#444"/>')
    for z in np.linspace(*xlim,6):
        parts.append(f'<text x="{mx(z):.3f}" y="{y0+h+19}" text-anchor="middle">{z:.1f}</text>')
    for z in np.linspace(*ylim,6):
        parts.append(f'<text x="{x0-8}" y="{my(z)+4:.3f}" text-anchor="end">{z:.1f}</text>')
    xt="Predicted PE (MW)" if residual else "Actual PE (MW)"
    yt="Prediction minus actual (MW)" if residual else "Predicted PE (MW)"
    parts.extend([f'<text x="315" y="530" text-anchor="middle">{xt}</text>',
                  f'<text transform="translate(22 275) rotate(-90)" text-anchor="middle">{yt}</text>',
                  f'<text x="320" y="552" text-anchor="middle">n = {len(x):,} predictions | log-density shading</text></g></svg>'])
    path.write_text("\n".join(parts))


def loss_plot(path, rows, stage):
    rr=[r for r in rows if r["stage"]==stage]
    fields=["train_mse"] if stage=="outer_refit" else ["train_mse","monitor_mse"]
    max_epoch=max(r["epoch"] for r in rr)
    ymax=max(r[k] for r in rr for k in fields if r[k] is not None)*1.03
    x0,y0,w,h=82,70,600,340
    mx=lambda n:x0+(n-1)/max(max_epoch-1,1)*w
    my=lambda z:y0+h-z/ymax*h
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="750" height="490" viewBox="0 0 750 490">',
           '<rect width="750" height="490" fill="white"/>',
           '<g font-family="sans-serif" font-size="12" fill="#222">',
           f'<text x="375" y="27" text-anchor="middle" font-size="16">TRADE_05 AdamW | {stage.replace("_"," ")} | 10 folds</text>',
           '<text x="375" y="48" text-anchor="middle">Blue: training MSE; orange: inner monitor MSE (when present)</text>']
    for k,col in zip(fields,["#2166ac","#b35806"]):
        for f in range(10):
            a=[r for r in rr if r["fold"]==f and r[k] is not None]
            require(len(a)>0,"Missing loss curve")
            points=" ".join(f'{mx(r["epoch"]):.2f},{my(r[k]):.2f}' for r in a)
            parts.append(f'<polyline points="{points}" stroke="{col}" opacity=".55" stroke-width="1.3" fill="none"/>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="#444"/>')
    for z in np.linspace(1,max_epoch,6):
        parts.append(f'<text x="{mx(z):.2f}" y="{y0+h+20}" text-anchor="middle">{z:.0f}</text>')
    for z in np.linspace(0,ymax,6):
        parts.append(f'<text x="{x0-8}" y="{my(z)+4:.2f}" text-anchor="end">{z:.1f}</text>')
    parts.extend(['<text x="382" y="452" text-anchor="middle">Actual AdamW epoch</text>',
                  '<text transform="translate(20 240) rotate(-90)" text-anchor="middle">MSE (MW squared)</text></g></svg>'])
    path.write_text("\n".join(parts))


def run(out):
    cfg=json.loads(PLAN.read_text())
    require(cfg["student_selection"]=="TRADE_05 original AdamW refits" and cfg["pretest"]["approved"]
            and cfg["pretest"]["new_fits"]==0 and len(cfg["folds"])==10
            and not out.exists(),"Selected report scope mismatch")
    lm=json.loads(pinned(LAND,"results/diagnostics/mlp_landscape_diagnostics/manifest.json"))
    lp=WORK/"ledger.json"; cp=WORK/"mlp_lbfgs_smoothmax_full/continuation_ledger.json"
    hashes=[sha(lp),sha(cp)]
    require(hashes==[lm["original_ledger_sha256"],lm["continuation_ledger_sha256"]] and lm["final_test"]=="LOCKED","Ledger mismatch")
    ledger=json.loads(lp.read_text()); done={a["key"] for a in ledger["attempts"] if a["status"]=="completed" and a["partition"]=="train"}
    require(len(done)==10820==len(ledger["attempts"]) and not ledger["active"],"Original ledger mismatch")
    sources=load_sources(); X,y,ids,prov=load_train("ccpp")
    X=np.asarray(X,dtype=float);y=np.asarray(y,dtype=float);ids=np.asarray(ids)
    vx,vy,vids,vhash=load_validation(ids,prov["features"])
    require(vhash==lm["validation_sha256"],"Validation hash mismatch")
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    model_specs=specs(ROOT); folds_cfg=cfg["folds"]; rows=[]; histories=[]; epochs=[]
    cvp=np.full(len(y),np.nan); seen=np.zeros(len(y),dtype=int)
    train_actual=[];train_pred=[];val_pred=[]
    start=time.perf_counter()
    for f, frozen in enumerate(folds_cfg):
        row,value,tr,va,oldval=original("TRADE_05",f,sources["TRADE_05"],X,y,ids,prov,model_specs,done)
        require(frozen=={"fold":f,"fit_key":row["key"],"model_checksum":value["checksum"],
                        "epochs":value["epoch"],"expected_optimizer_steps":value["optimizer_steps"]},
                "Frozen AdamW snapshot identity mismatch")
        require(value["optimizer_steps"]==value["epoch"]*math.ceil(len(tr)/64),"AdamW step mismatch")
        train=trade.predict_snapshot(value,X[tr],model_specs)
        cv=trade.predict_snapshot(value,X[va],model_specs)
        val=trade.predict_snapshot(value,vx,model_specs)
        for part,a,p in (("train",y[tr],train),("cv",y[va],cv),("validation",vy,val)):
            m=summarize(a,p,value["target_scale"])
            reference=row["train_metrics"] if part=="train" else row["metrics"] if part=="cv" else oldval
            require(all(np.isclose(m[k],float(reference[k]),rtol=1e-10,atol=1e-8) for k in ("mse","rmse","mae","r2")),"Metric replay failed")
            rows.append({"model":"TRADE_05 AdamW","fold":f,"partition":part,"n":len(a),**m})
        cvp[va]=cv;seen[va]+=1
        train_actual.append(y[tr]);train_pred.append(train);val_pred.append(val)
        diag=row["epoch_diagnostics"]; monitor=read_checkpoint(WORK/"folds",diag["monitor_key"])
        require(diag["monitor_key"] in done and monitor["checksum"]==diag["monitor_checksum"]
                and monitor["score_scope"]=="inner_monitor"
                and monitor["epoch_diagnostics"]["best_epoch"]==value["epoch"],"Monitor identity mismatch")
        for stage,history in (("outer_refit",diag["history"]),("inner_monitor",monitor["epoch_diagnostics"]["history"])):
            require([h["epoch"] for h in history]==list(range(1,len(history)+1)),"Epoch sequence mismatch")
            for h in history:
                histories.append({"fold":f,"stage":stage,**h})
        require(len(diag["history"])==value["epoch"],"Refit history mismatch")
        epochs.append({"fold":f,"adamw_epochs":value["epoch"],"adamw_optimizer_steps":value["optimizer_steps"],
                       "inner_monitor_epochs":len(monitor["epoch_diagnostics"]["history"]),
                       "inner_best_epoch":monitor["epoch_diagnostics"]["best_epoch"],"parameters":value["trainable_parameters"],
                       "fit_key":row["key"],"model_checksum":value["checksum"]})
        print("TRADE05_REPLAY "+json.dumps(epochs[-1]),flush=True)
    require(np.isfinite(cvp).all() and np.all(seen==1),"OOF coverage mismatch")
    ta=np.concatenate(train_actual);tp=np.concatenate(train_pred);vp=np.stack(val_pred)
    require(len(ta)==59670 and len(cvp)==6630 and vp.shape==(10,1421),"Prediction count mismatch")
    summary=aggregate(rows,["partition"],["mse","rmse","mae","r2","normalized_mse","mean_signed_error"])
    for r in summary:r["model"]="TRADE_05 AdamW";r["aggregation"]="mean and sample SD of ten folds"
    # Pooled OOF is a different estimand from fold mean; ensemble shown descriptively, not chosen.
    from cv_engine import metrics
    pooled=[{"partition":"cv_oof_pooled","n":len(y),**metrics(y,cvp)},
            {"partition":"validation_equal_weight_ensemble_descriptive_only","n":len(vy),**metrics(vy,vp.mean(axis=0))}]
    require([sha(lp),sha(cp)]==hashes,"Ledger changed during inference")
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/"fold_metrics.csv",rows);write_csv(out/"summary.csv",summary)
    write_csv(out/"pooled_metrics.csv",pooled);write_csv(out/"adamw_epochs.csv",epochs)
    write_csv(out/"adamw_loss_history.csv",histories)
    for label,a,p in (("train_pooled",ta,tp),("cv_oof",y,cvp),("validation_fold_pooled",np.tile(vy,10),vp.ravel())):
        density_plot(out/(label+"_actual_vs_predicted.svg"),out/(label+"_actual_vs_predicted_bins.csv"),"TRADE_05 AdamW | "+label.replace("_"," "),a,p)
        density_plot(out/(label+"_residual.svg"),out/(label+"_residual_bins.csv"),"TRADE_05 AdamW | "+label.replace("_"," ")+" residuals",p,p-a,True)
    for stage in ("outer_refit","inner_monitor"):
        loss_plot(out/(stage+"_loss.svg"),histories,stage)
    # Exact predictions and row IDs stay local; no raw data or test labels published.
    np.savez_compressed(out.parent/"trade05_predictions_local.npz",
        train_ids=np.concatenate([ids[tr] for tr,va in __import__("cv_engine").folds(X,y,False)]),
        train_actual=ta,train_predicted=tp,cv_ids=ids,cv_actual=y,cv_predicted=cvp,
        validation_ids=vids,validation_actual=vy,validation_predicted=vp)
    m={"source_commit":git("rev-parse","HEAD").decode().strip(),"plan_sha256":sha(PLAN),
       "model":"TRADE_05 AdamW","new_fits":0,"historical_completed_fits":10840,"snapshots":10,
       "adamw_epochs_total":sum(r["adamw_epochs"] for r in epochs),
       "adamw_optimizer_steps_total":sum(r["adamw_optimizer_steps"] for r in epochs),
       "train_predictions":len(ta),"oof_predictions":len(cvp),"validation_predictions":int(vp.size),
       "validation_sha256":vhash,"original_ledger_sha256":hashes[0],"continuation_ledger_sha256":hashes[1],
       "raw_predictions":"local NPZ only","final_test":"LOCKED","elapsed_seconds":time.perf_counter()-start,
       "files":{p.name:sha(p) for p in sorted(out.iterdir())}}
    (out/"manifest.json").write_text(json.dumps(m,indent=2,allow_nan=False)+"\n")
    print("TRADE05_REPORT "+json.dumps(m),flush=True);print(PASS,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument("--authorize-report",action="store_true");p.add_argument("--output",required=True,type=Path)
    a=p.parse_args();out=a.output.resolve()
    require(a.authorize_report and out.name=="publish" and out.parent.parent==(ROOT/"scratch").resolve(),"Authorization/output required")
    with (WORK/"controller.lock").open("a+b") as ctl:
        fcntl.flock(ctl.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (WORK/"workers.lock").open("a+b") as guard:
            fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);run(out)

if __name__=="__main__": main()
