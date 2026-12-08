"""Approved independent validation only; replay immutable outer refits, never fit."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cv_engine import digest, metrics, folds
from grid_controller import read_checkpoint
from model_factory import specs
import mlp_epoch_engine as es
import mlp_sensitivity_engine as sens
from run_cv_pilot import load_train, sha

WORK = ROOT / "scratch/real_cv"
PLAN = ROOT / "configs/mlp_holdout_inference_proposal.json"
IDS = ("SENS_19", "ES_06", "SENS_02", "SENS_10", "SENS_11",
       "SENS_07", "SENS_03", "SENS_16", "SENS_08")
SOURCES = (
    ("logs/mlp_epoch_20261126T141326Z.txt",
     "fc91df0056dc229d5406e421ce4824652795cbf8", "ES_CANDIDATE", 29,
     "ES_PASS; 290 MONITOR + 290 REFIT; TOTAL 10120; FINAL TEST LOCKED"),
    ("logs/mlp_sensitivity_20261126T174915Z.txt",
     "5bd215095ae582ab4c9e42dbb28d215aa3dccabb", "SENS_CANDIDATE", 28,
     "SENS_PASS; 280 MONITOR + 280 REFIT; TOTAL 10680; FINAL TEST LOCKED"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def evidence():
    prefix = git("rev-parse", "--show-prefix").decode().strip()
    rows, sources = {}, {}
    for rel, commit, marker, count, passed in SOURCES:
        raw = (ROOT / rel).read_bytes()
        require(git("show", commit + ":" + prefix + rel) == raw,
                "Published evidence changed: " + rel)
        lines = raw.decode().splitlines()
        batch = [json.loads(s[len(marker)+1:]) for s in lines if s.startswith(marker+" ")]
        require(len(batch)==count and len({r["recipe_id"] for r in batch})==count
                and passed in lines and "RUN_STATUS=0" in lines, "Incomplete evidence")
        rows.update({r["recipe_id"]: r for r in batch})
        sources[rel] = {"commit": commit, "sha256": hashlib.sha256(raw).hexdigest()}
    return rows, sources


def summarize(actual, predicted, scale):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    require(actual.shape == predicted.shape and actual.ndim == 1
            and np.isfinite(actual).all() and np.isfinite(predicted).all()
            and np.isfinite(scale) and scale > 0, "Invalid prediction arrays or scale")
    m = metrics(actual, predicted)
    m["normalized_mse"] = float(np.mean(((predicted-actual)/scale)**2))
    require(np.isclose(m["mse"], m["normalized_mse"]*scale**2,
                       rtol=1e-10, atol=1e-10), "MSE scale conversion mismatch")
    m["mean_signed_error"] = float(np.mean(predicted-actual))
    require(all(np.isfinite(v) for v in m.values()), "Nonfinite metrics")
    return m


def load_validation(train_ids, features):
    split = json.loads((ROOT/"results/split/split_summary.json").read_text())["datasets"]["ccpp"]
    mp = ROOT/"data/splits/ccpp_manifest.csv"
    require(sha(mp)==split["manifest_sha256"], "Frozen manifest hash mismatch")
    manifest = pd.read_csv(mp)
    require(manifest.source_row_id.is_unique, "Duplicate manifest IDs")
    expected = set(manifest.loc[manifest.partition=="validation","source_row_id"])
    p = ROOT/"data/prepared/ccpp_validation.csv"
    frame = pd.read_csv(p)
    require(list(frame.drop(columns=["source_row_id","PE"]).columns)==features,
            "Validation feature order mismatch")
    require(len(frame)==1421==split["sizes"]["validation"] and frame.source_row_id.is_unique
            and set(frame.source_row_id)==expected and not expected.intersection(train_ids)
            and not expected.intersection(manifest.loc[manifest.partition=="test","source_row_id"]),
            "Validation partition mismatch")
    X, y = frame[features].to_numpy(dtype=float), frame.PE.to_numpy(dtype=float)
    require(np.isfinite(X).all() and np.isfinite(y).all(), "Nonfinite validation")
    return X, y, frame.source_row_id.to_numpy(), sha(p)


def replay(rows, ledger, X, y, ids, provenance, model_specs):
    selected, keys = [], set()
    partitions = folds(X, y, False)
    for rid in IDS:
        r = rows[rid]
        engine = es if rid.startswith("ES_") else sens
        require(engine is es or r["eligible_for_original_cv_ranking"], "Diagnostic recipe")
        require(len(r["fold_keys"])==len(r["model_checksums"])==10, "Fold count")
        for i, key in enumerate(r["fold_keys"]):
            require(re.fullmatch("[0-9a-f]{64}",key) and key not in keys and key in ledger,
                    "Invalid or incomplete fit key")
            keys.add(key)
            row = read_checkpoint(WORK/"folds", key)
            ident = row["identity"]
            tr, va = partitions[i]
            require(row["score_scope"]=="outer_cv" and ident["fold"]==i
                    and ident["candidate"]==r["candidate"]
                    and ident["candidate"]["epoch_stage"]=="refit"
                    and ident["spec"]==model_specs["mlp_regressor"]
                    and ident["provenance"]["data"]==provenance
                    and ident["train_ids"]==row["fit_row_ids"]==ids[tr].tolist()
                    and ident["cv_ids"]==row["score_row_ids"]==ids[va].tolist()
                    and row["model_checksum"]==r["model_checksums"][i]
                    and np.array_equal(y[va],row["actual"]),
                    "Published refit identity mismatch: "+rid)
            if engine is sens:
                q=ident["candidate"]["sensitivity"]
                require(q["fraction"]==1 and q["outer_seed"]==q["inner_seed"]==42,
                        "Unexpected sensitivity partition")
            value=engine.read_model(engine.model_path(WORK/"folds",key),row["model_checksum"])
            require(value["candidate"]==ident["candidate"]
                    and value["training_ids_sha256"]==digest(row["fit_row_ids"])
                    and value["epoch"]==row["epoch_diagnostics"]["best_epoch"]
                    and np.isclose(value["target_mean"],np.mean(y[tr]),rtol=1e-12,atol=1e-12)
                    and np.isclose(value["target_scale"],np.std(y[tr]) or 1.,rtol=1e-12,atol=1e-12),
                    "Snapshot metadata mismatch")
            pred=engine.predict_snapshot(value,X[va],model_specs)
            err=float(np.max(np.abs(pred-np.asarray(row["predictions"]))))
            require(np.allclose(pred,row["predictions"],rtol=1e-10,atol=1e-8)
                    and np.isclose(metrics(y[va],pred)["rmse"],r["fold_scores"][i],
                                   rtol=1e-10,atol=1e-8), "CV replay mismatch: "+rid)
            selected.append((rid,i,key,engine,value,err))
    require(len(selected)==len(keys)==90,"Expected 90 distinct refits")
    return selected


def write_csv(path, rows):
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def density_svg(path, rid, actual, predicted, power_bounds, residual_bounds):
    """All 10 snapshots pooled for visual counts only, not an ensemble metric."""
    a=np.tile(actual,predicted.shape[0]); p=predicted.ravel(); residual=p-a
    lo,hi=power_bounds; rlo,rhi=residual_bounds
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="480" viewBox="0 0 1040 480">',
           '<rect width="1040" height="480" fill="white"/>',
           '<g font-family="sans-serif" font-size="12" fill="#222">',
           f'<text x="520" y="24" text-anchor="middle" font-size="17">{rid} | independent validation | 10 snapshots</text>']
    for x0,xx,yy,xlim,ylim,xt,yt,ref in (
        (72,a,p,(lo,hi),(lo,hi),"Actual PE (MW)","Predicted PE (MW)","diag"),
        (590,p,residual,(lo,hi),(rlo,rhi),"Predicted PE (MW)","Prediction minus actual (MW)","zero")):
        y0,w,h=65,390,340
        hist,xe,ye=np.histogram2d(xx,yy,bins=55,range=[xlim,ylim])
        mx=lambda x:x0+(x-xlim[0])/(xlim[1]-xlim[0])*w
        my=lambda y:y0+h-(y-ylim[0])/(ylim[1]-ylim[0])*h
        for i,j in np.argwhere(hist>0):
            alpha=.12+.88*np.log1p(hist[i,j])/np.log1p(hist.max())
            parts.append(f'<rect x="{mx(xe[i]):.2f}" y="{my(ye[j+1]):.2f}" width="{w/55+.15:.2f}" height="{h/55+.15:.2f}" fill="#2166ac" opacity="{alpha:.3f}"/>')
        if ref=="diag":
            x1,x2=xlim; y1,y2=xlim
        else:
            x1,x2=xlim; y1=y2=0
        parts.append(f'<path d="M {mx(x1):.2f} {my(y1):.2f} L {mx(x2):.2f} {my(y2):.2f}" stroke="#b35806" stroke-dasharray="6 4" fill="none"/>')
        parts.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="#444"/>')
        for x in np.linspace(*xlim,6):
            parts.append(f'<text x="{mx(x):.1f}" y="{y0+h+18}" text-anchor="middle">{x:.1f}</text>')
        for z in np.linspace(*ylim,6):
            parts.append(f'<text x="{x0-7}" y="{my(z)+4:.1f}" text-anchor="end">{z:.1f}</text>')
        parts.append(f'<text x="{x0+w/2}" y="446" text-anchor="middle">{xt}</text>')
        parts.append(f'<text transform="translate({x0-53} {y0+h/2}) rotate(-90)" text-anchor="middle">{yt}</text>')
    parts.append('<text x="520" y="468" text-anchor="middle">14,210 predictions per recipe; log-density shading relative to each panel. No ensemble scoring.</text></g></svg>')
    path.write_text("\n".join(parts),encoding="utf-8")


def run(out):
    cfg=json.loads(PLAN.read_text())
    require(cfg["approval"]["approved"] is True and tuple(cfg["candidates"])==IDS
            and cfg["accounting"]["new_fits"]==0, "Approval/scope mismatch")
    require(not out.exists(), "Output exists; no overwrite")
    rows,sources=evidence()
    ledger_path=WORK/"ledger.json"
    ledger_hash=sha(ledger_path)
    state=json.loads(ledger_path.read_text())
    attempts=state["attempts"]
    completed={a["key"] for a in attempts if a["status"]=="completed" and a["partition"]=="train"}
    require(state["cap"] is None and not state["active"] and
            len(attempts)==len(completed)==10680, "Ledger mismatch")
    X,y,ids,prov=load_train("ccpp")
    X=np.asarray(X,dtype=float); y=np.asarray(y,dtype=float); ids=np.asarray(ids)
    require(len(ids)==6630 and len(set(ids))==6630, "Training size mismatch")
    model_specs=specs(ROOT)
    selected=replay(rows,completed,X,y,ids,prov,model_specs)
    print("CV_REPLAY_PASS 90; ZERO NEW FITS",flush=True)
    vx,vy,vids,vhash=load_validation(ids,prov["features"])
    out.mkdir(parents=True,exist_ok=False)
    records=[]; predictions={rid:[] for rid in IDS}
    for rid,i,key,engine,value,err in selected:
        t=time.perf_counter()
        p=engine.predict_snapshot(value,vx,model_specs)
        elapsed=time.perf_counter()-t
        m=summarize(vy,p,value["target_scale"])
        predictions[rid].append(p)
        records.append({"recipe":rid,"fold":i,"model_checksum":value["checksum"],
                        "fit_key":key,"epoch":value["epoch"],"target_mean":value["target_mean"],
                        "target_scale":value["target_scale"],"cv_replay_max_abs_MW":err,
                        "inference_seconds":elapsed,**m})
    summary=[]
    for rid in IDS:
        rr=[r for r in records if r["recipe"]==rid]
        s={"recipe":rid,"cv_rmse":rows[rid]["mean"],
           "train_rmse":rows[rid]["train_scalar_metrics"]["rmse"]["mean"],
           "cv_gap":rows[rid]["generalization_gap"]}
        for k in ("rmse","mae","mse","r2","normalized_mse","mean_signed_error"):
            vals=[r[k] for r in rr]
            s["validation_"+k+"_mean"]=float(np.mean(vals))
            s["validation_"+k+"_sd"]=float(np.std(vals,ddof=1))
        s["validation_minus_cv_rmse"]=s["validation_rmse_mean"]-s["cv_rmse"]
        summary.append(s)
    summary.sort(key=lambda r:(r["validation_rmse_mean"],r["validation_rmse_sd"],r["recipe"]))
    require(sha(ledger_path)==ledger_hash,"Fit ledger changed")
    # Keep exact validation rows/predictions local, publish only aggregate metrics and plots.
    np.savez_compressed(out.parent/"validation_predictions.npz",row_ids=vids,actual=vy,
                        **{rid:np.stack(v) for rid,v in predictions.items()})
    allp=np.concatenate([np.asarray(v).ravel() for v in predictions.values()])
    bounds=(float(min(vy.min(),allp.min())),float(max(vy.max(),allp.max())))
    maxres=max(float(np.max(np.abs(np.stack(v)-vy))) for v in predictions.values())
    for rid in IDS:
        density_svg(out/(rid+".svg"),rid,vy,np.stack(predictions[rid]),bounds,(-maxres,maxres))
    write_csv(out/"summary.csv",summary)
    write_csv(out/"fold_metrics.csv",records)
    manifest={"source_commit":git("rev-parse","HEAD").decode().strip(),
              "sources":sources,"plan_sha256":sha(PLAN),"train_sha256":prov["train_sha256"],
              "validation_sha256":vhash,"validation_ids_sha256":digest(vids.tolist()),
              "validation_rows":len(vy),"recipes":list(IDS),"snapshot_evaluations":len(records),
              "predictions":len(records)*len(vy),"new_fits":0,"ledger_sha256":ledger_hash,
              "historical_fits":10680,"final_test":"LOCKED","ensemble":False,
              "training_target":{"mean":float(y.mean()),"sd":float(y.std()),
                                 "min":float(y.min()),"max":float(y.max())},
              "validation_target":{"mean":float(vy.mean()),"sd":float(vy.std()),
                                   "min":float(vy.min()),"max":float(vy.max())},
              "files":{p.name:sha(p) for p in sorted(out.iterdir())},
              "sd_note":"Sample SD across ten snapshots on the same validation rows; not independent uncertainty."}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    for r in summary:
        print("HOLDOUT_CANDIDATE "+json.dumps(r,allow_nan=False),flush=True)
    print("HOLDOUT_PASS; 90 SNAPSHOTS; 127890 PREDICTIONS; ZERO NEW FITS; FINAL TEST LOCKED",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--authorize-validation",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    require(a.authorize_validation,"Explicit validation authorization required")
    out=a.output.resolve()
    require(out.parent.parent== (ROOT/"scratch").resolve() and out.name=="publish",
            "Output must be a dedicated ignored scratch run directory")
    with (WORK/"controller.lock").open("a+b") as lock, (WORK/"workers.lock").open("a+b") as workers:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(workers,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(out)


if __name__=="__main__":
    main()
