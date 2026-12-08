"""One-shot test inference on ten immutable TRADE_05 AdamW fold snapshots."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from run_mlp_lbfgs_smoothmax_full import (
    ROOT, WORK, pinned, load_sources, original, specs, load_train, trade,
    summarize, digest, sha, git, require, write_csv,
)
from run_mlp_landscape_diagnostics import aggregate
from cv_engine import metrics

PLAN=ROOT/"configs/trade05_final_test_freeze.json"
FREEZE="f41dda5e472a2a9d33509e26282893d77f35564d"
REPORT="a41f5580b79942198cdd9db1fb8a0f907af91045"
MARKER=ROOT/"scratch/final_test_ccpp_access.json"
PASS="TRADE05_FINAL_TEST_PASS; 1421 ROWS; 10 FROZEN SNAPSHOTS; ZERO FITS; TEST CONSUMED"


def seal(path, payload):
    """Exclusive durable marker: never overwrite or automatically remove."""
    with path.open("x",encoding="utf-8") as f:
        json.dump(payload,f,indent=2,allow_nan=False)
        f.write("\n"); f.flush(); os.fsync(f.fileno())
    fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def feature_only(path, features, expected):
    require(list(pd.read_csv(path,nrows=0).columns)==["source_row_id",*features,"PE"],
            "Unexpected test column layout")
    frame=pd.read_csv(path,usecols=["source_row_id",*features])
    ids=frame.source_row_id.to_numpy()
    X=frame[features].to_numpy(dtype=np.float64)
    require(frame.source_row_id.is_unique and len(ids)==len(expected)
            and set(ids.tolist())==expected and X.shape==(len(ids),len(features))
            and np.isfinite(X).all(),"Frozen test feature identity mismatch")
    return X,ids


def target_only(path, ids):
    frame=pd.read_csv(path,usecols=["source_row_id","PE"])
    require(np.array_equal(frame.source_row_id.to_numpy(),ids),"Target row order mismatch")
    y=frame.PE.to_numpy(dtype=np.float64)
    require(y.shape==(len(ids),) and np.isfinite(y).all(),"Invalid test targets")
    return y


def predict_panel(snapshots,X,model_specs,predict=trade.predict_snapshot):
    """The prediction interface accepts features, not target values."""
    X=np.asarray(X,dtype=np.float64)
    require(X.ndim==2 and X.shape[1]==4 and np.isfinite(X).all(),"Invalid feature matrix")
    preds=np.stack([np.asarray(predict(v,X,model_specs),dtype=np.float64) for v in snapshots])
    require(preds.shape==(len(snapshots),len(X)) and np.isfinite(preds).all(),"Invalid predictions")
    return preds


def save_npz(path,**arrays):
    with path.open("xb") as f:
        np.savez_compressed(f,**arrays); f.flush(); os.fsync(f.fileno())
    return sha(path)


def density(path,bins,title,x,y,residual=False):
    """Coarse aggregate bins; do not publish individual rows or exact target extrema."""
    x=np.asarray(x);y=np.asarray(y)
    require(x.shape==y.shape and x.ndim==1 and len(x)>0,"Invalid plot data")
    def bounds(a):
        return (5.*np.floor(a.min()/5.)-5.,5.*np.ceil(a.max()/5.)+5.)
    if residual:
        xl=bounds(x);edge=5.*np.ceil(np.max(np.abs(y))/5.)+5.;yl=(-edge,edge)
    else:
        xl=yl=bounds(np.concatenate([x,y]))
    H,xe,ye=np.histogram2d(x,y,bins=40,range=[xl,yl])
    require(int(H.sum())==len(x),"Bin count mismatch")
    rows=[{"x_left":float(xe[i]),"x_right":float(xe[i+1]),"y_bottom":float(ye[j]),
           "y_top":float(ye[j+1]),"count":int(H[i,j])} for i,j in np.argwhere(H>0)]
    write_csv(bins,rows)
    x0,y0,w,h=90,65,450,400
    mx=lambda a:x0+(a-xl[0])/(xl[1]-xl[0])*w
    my=lambda a:y0+h-(a-yl[0])/(yl[1]-yl[0])*h
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="640" height="550" viewBox="0 0 640 550">',
           '<rect width="640" height="550" fill="white"/>',
           '<g font-family="sans-serif" font-size="12" fill="#222">',
           f'<text x="320" y="28" text-anchor="middle" font-size="15">{title}</text>']
    for i,j in np.argwhere(H>0):
        alpha=.15+.85*np.log1p(H[i,j])/np.log1p(H.max())
        parts.append(f'<rect x="{mx(xe[i]):.3f}" y="{my(ye[j+1]):.3f}" width="{w/40:.3f}" height="{h/40:.3f}" fill="#2166ac" opacity="{alpha:.3f}"/>')
    a,b=xl;c,d=(0.,0.) if residual else xl
    parts.append(f'<path d="M {mx(a):.3f} {my(c):.3f} L {mx(b):.3f} {my(d):.3f}" stroke="#a34c19" stroke-dasharray="6 4" fill="none"/>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="#444"/>')
    for z in np.linspace(*xl,6):
        parts.append(f'<text x="{mx(z):.2f}" y="{y0+h+18}" text-anchor="middle">{z:.1f}</text>')
    for z in np.linspace(*yl,6):
        parts.append(f'<text x="{x0-8}" y="{my(z)+4:.2f}" text-anchor="end">{z:.1f}</text>')
    xt="Predicted PE (MW)" if residual else "Actual PE (MW)"
    yt="Prediction minus actual (MW)" if residual else "Predicted PE (MW)"
    parts.extend([f'<text x="315" y="510" text-anchor="middle">{xt}</text>',
                  f'<text transform="translate(20 265) rotate(-90)" text-anchor="middle">{yt}</text>',
                  f'<text x="320" y="535" text-anchor="middle">n = {len(x):,} predictions | aggregate log-density bins</text></g></svg>'])
    path.write_text("\n".join(parts))


def run(out):
    start=time.perf_counter()
    require(not MARKER.exists() and not out.exists(),"Final test already accessed or output exists; review evidence")
    cfg=json.loads(pinned(FREEZE,"configs/trade05_final_test_freeze.json"))
    require(cfg["model"]=="TRADE_05 AdamW" and cfg["new_fits"]==0 and len(cfg["folds"])==10
            and cfg["test_rows"]==1421 and cfg["predictions"]==14210 and cfg["report_commit"]==REPORT,
            "Freeze identity mismatch")
    report=json.loads(pinned(REPORT,"results/validation/trade05_selected_report/manifest.json"))
    require(report["model"]==cfg["model"] and report["final_test"]=="LOCKED" and report["snapshots"]==10,
            "Pretest evidence mismatch")
    lp=WORK/"ledger.json";cp=WORK/"mlp_lbfgs_smoothmax_full/continuation_ledger.json"
    hashes=[sha(lp),sha(cp)]
    require(hashes==[report["original_ledger_sha256"],report["continuation_ledger_sha256"]],"Ledger mismatch")
    state=json.loads(lp.read_text())
    completed={a["key"] for a in state["attempts"] if a["status"]=="completed" and a["partition"]=="train"}
    require(len(completed)==len(state["attempts"])==10820 and not state["active"],"Original ledger mismatch")
    X,y,ids,prov=load_train("ccpp")
    X=np.asarray(X,dtype=np.float64);y=np.asarray(y,dtype=np.float64);ids=np.asarray(ids)
    sources=load_sources();model_specs=specs(ROOT)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    snapshots=[]
    for f,frozen in enumerate(cfg["folds"]):
        row,v,tr,va,_=original("TRADE_05",f,sources["TRADE_05"],X,y,ids,prov,model_specs,completed)
        require(frozen=={"fold":f,"fit_key":row["key"],"model_checksum":v["checksum"],
                         "epochs":v["epoch"],"expected_optimizer_steps":v["optimizer_steps"]},
                "Frozen AdamW weight identity mismatch")
        snapshots.append(v)
    mp=ROOT/"data/splits/ccpp_manifest.csv"
    require(sha(mp)==cfg["split_manifest_sha256"]==prov["manifest_sha256"],"Split manifest mismatch")
    manifest=pd.read_csv(mp)
    require(manifest.source_row_id.is_unique,"Duplicate split IDs")
    expected=set(manifest.loc[manifest.partition=="test","source_row_id"])
    development=set(manifest.loc[manifest.partition.isin(["train","validation"]),"source_row_id"])
    require(len(expected)==1421 and len(development)==8051 and not expected&development
            and set(ids.tolist())==set(manifest.loc[manifest.partition=="train","source_row_id"]),
            "Final partition overlap or size mismatch")
    test=ROOT/"data/private_test/ccpp_test.csv"
    require(test.is_file(),"Private final test file absent")
    # Guard consumed state before the first access to any test features or labels.
    seal(MARKER,{"status":"ACCESS_STARTED_NO_RETRY","freeze_commit":FREEZE,
                 "plan_sha256":sha(PLAN),"source_commit":git("rev-parse","HEAD").decode().strip(),
                 "local_evidence":str(out.parent.relative_to(ROOT))})
    print("CCPP_FINAL_TEST_ACCESS_STARTED; NO AUTOMATIC RETRY",flush=True)
    test_hash=sha(test)  # byte integrity only; no target is parsed or used here
    features=prov["features"]
    tx,tids=feature_only(test,features,expected)
    t=time.perf_counter()
    pred=predict_panel(snapshots,tx,model_specs)
    inference=time.perf_counter()-t
    ensemble=pred.mean(axis=0)
    pred_file=out.parent/"frozen_predictions_before_targets.npz"
    pred_hash=save_npz(pred_file,row_ids=tids,predictions=pred,ensemble=ensemble)
    require(sha(pred_file)==pred_hash and sha(test)==test_hash,"Prediction or test file changed")
    print("TRADE05_PREDICTIONS_SEALED "+pred_hash,flush=True)
    # Only after predictions are persisted and hashed, read target column for scoring.
    actual=target_only(test,tids)
    require(sha(test)==test_hash and sha(pred_file)==pred_hash,"Evidence changed during scoring")
    with np.load(pred_file,allow_pickle=False) as saved:
        require(np.array_equal(saved["row_ids"],tids) and np.array_equal(saved["predictions"],pred)
                and np.array_equal(saved["ensemble"],ensemble),"Prediction readback mismatch")
    rows=[]
    for f,(v,p) in enumerate(zip(snapshots,pred)):
        rows.append({"model":cfg["model"],"fold":f,"partition":"final_test","n":len(actual),
                     "adamw_epochs":v["epoch"],"adamw_optimizer_steps":v["optimizer_steps"],
                     **summarize(actual,p,v["target_scale"])})
    summary=aggregate(rows,["partition"],cfg["metrics"])
    summary[0].update(model=cfg["model"],aggregation="mean and sample SD of ten frozen snapshots")
    secondary=[{"model":cfg["model"],"partition":"final_test","aggregation":"equal_weight_ensemble_descriptive_only",
                "n":len(actual),**metrics(actual,ensemble),"mean_signed_error":float(np.mean(ensemble-actual))}]
    # Save private exact data locally; only aggregates and plots are staged.
    local_hash=save_npz(out.parent/"final_test_private_scored.npz",row_ids=tids,actual=actual,
                        predictions=pred,ensemble=ensemble,residuals=pred-actual)
    require([sha(lp),sha(cp)]==hashes,"Fit ledger changed")
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/"fold_metrics.csv",rows);write_csv(out/"summary.csv",summary)
    write_csv(out/"ensemble_metrics.csv",secondary)
    for label,a,p in (("test_fold_pooled",np.tile(actual,10),pred.ravel()),("test_ensemble",actual,ensemble)):
        density(out/(label+"_actual_vs_predicted.svg"),out/(label+"_actual_vs_predicted_bins.csv"),
                "TRADE_05 AdamW | "+label.replace("_"," "),a,p)
        density(out/(label+"_residual.svg"),out/(label+"_residual_bins.csv"),
                "TRADE_05 AdamW | "+label.replace("_"," ")+" residuals",p,p-a,True)
    m={"source_commit":git("rev-parse","HEAD").decode().strip(),"freeze_commit":FREEZE,
       "freeze_sha256":sha(PLAN),"pretest_report_commit":REPORT,"model":cfg["model"],
       "historical_completed_fits":10840,"new_fits":0,"snapshots":10,"test_rows":1421,
       "snapshot_predictions":14210,"test_passes":1,"target_loaded_after_predictions_sealed":True,
       "prediction_sha256":pred_hash,"private_scored_sha256":local_hash,"test_file_sha256":test_hash,
       "original_ledger_sha256":hashes[0],"continuation_ledger_sha256":hashes[1],
       "inference_seconds":inference,"elapsed_seconds":time.perf_counter()-start,
       "final_test":"CONSUMED_NO_TUNING_NO_REPEAT","raw_predictions":"local only",
       "files":{p.name:sha(p) for p in sorted(out.iterdir())}}
    (out/"manifest.json").write_text(json.dumps(m,indent=2,allow_nan=False)+"\n")
    print("TRADE05_TEST_SUMMARY "+json.dumps(summary[0]),flush=True)
    print("TRADE05_TEST_ENSEMBLE "+json.dumps(secondary[0]),flush=True)
    print(PASS,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument("--authorize-final-test",action="store_true")
    p.add_argument("--output",required=True,type=Path);a=p.parse_args();out=a.output.resolve()
    require(a.authorize_final_test and out.name=="publish" and out.parent.parent==(ROOT/"scratch").resolve(),
            "Post-freeze authorization and output required")
    with (WORK/"controller.lock").open("a+b") as ctl:
        fcntl.flock(ctl.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (WORK/"workers.lock").open("a+b") as guard:
            fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(out)

if __name__=="__main__": main()
