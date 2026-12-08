"""Authorized one-shot QSAR final test, eight immutable fitted pipelines."""
import argparse
import csv
import fcntl
import json
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from run_q2_evidence import ROOT, WORK, LOCAL, NAMES, SHORT, load_train, load_validation, predict, flat, curves
from run_q4_evidence import ledgers, save_json
from run_mlp_lbfgs_smoothmax_full import pinned, sha, git, require, digest, write_csv
from run_trade05_final_test import seal, save_npz
from cv_engine import metrics
from q2_svg import SVG, COLORS, axes, legend

FREEZE="3e97c3275e69c147bc4e2906f12dc6e4a2eed491"
PLAN=ROOT/"configs/qsar_final_test_freeze.json"
MARKER=ROOT/"scratch/final_test_qsar_access.json"
REL="results/test/qsar_final_test"
Q2="results/q2/classification_evidence/"
Q3="results/q3/regression_evidence/"
Q5="results/q5/robustness_selection_evidence/"
PASS="QSAR_FINAL_TEST_PASS; 158 ROWS; 8 FROZEN MODELS; ZERO FITS; TEST CONSUMED"
EXPECTED={"test_metrics.csv","test_curves.csv","test_comparison.svg","test_confusion.svg","test_roc.svg","test_pr.svg"}


def read_json(rel):
    return json.loads(pinned(FREEZE,rel))


def feature_only(path,features,expected):
    columns=list(pd.read_csv(path,nrows=0).columns)
    require(len(columns)==43 and set(columns)=={"source_row_id","class",*features}
            and [c for c in columns if c not in ("source_row_id","class")]==list(features),"Test feature schema")
    frame=pd.read_csv(path,usecols=["source_row_id",*features])
    ids=frame.source_row_id.to_numpy()
    X=frame[features].to_numpy(dtype=np.float64)
    require(frame.source_row_id.is_unique and len(ids)==len(expected)
            and set(ids.tolist())==expected and X.shape==(len(expected),len(features))
            and np.isfinite(X).all(),"Test feature identity")
    return X,ids


def target_only(path,ids):
    frame=pd.read_csv(path,usecols=["source_row_id","class"])
    require(np.array_equal(frame.source_row_id.to_numpy(),ids),"Test target order")
    y=frame["class"].to_numpy(dtype=str)
    require(y.shape==(len(ids),) and set(y.tolist())=={"NRB","RB"},"Test label identity")
    return y


def report_rows(actual,outputs,cfg,val):
    rows=[]
    for m in cfg["models"]:
        name=m["name"];p,s=outputs[name];r=flat(metrics(actual,p,s))
        rows.append(dict(model=name,candidate_id=m["candidate_id"],partition="final_test",
                         n=len(actual),selected_before_test=name==cfg["selected_model"],
                         eligible_before_test=m["eligible"],train_rows=736,
                         validation_accuracy=float(val[name]["accuracy"]),
                         validation_macro_f1=float(val[name]["macro_f1"]),**r))
    return rows


def render(out,rows,curve_rows,prevalence):
    values={r["model"]:r for r in rows}
    g=SVG(1100,470,"One-shot QSAR test | fixed model comparison")
    px,py=axes(g,75,65,930,320)
    fields=("accuracy","macro_f1","NRB_recall","RB_recall")
    for i,(m,abbr) in enumerate(zip(NAMES,SHORT)):
        x=px((i+.5)/8)
        for j,k in enumerate(fields):
            y=values[m][k]
            g.rect(x+(j-2)*21,py(y),19,py(0)-py(y),COLORS[j])
        g.text(x,410,abbr,size=11)
    for j,k in enumerate(fields):
        g.rect(180+215*j,437,14,12,COLORS[j]);g.text(201+215*j,448,k,anchor="start",size=11)
    g.save(out/"test_comparison.svg")
    g=SVG(1120,600,"Test confusion matrices | rows actual, columns predicted")
    for i,(m,abbr) in enumerate(zip(NAMES,SHORT)):
        x=25+(i%4)*280;y=70+(i//4)*260
        g.text(x+130,y,abbr,size=16)
        for j,label in enumerate(("NRB","RB")):
            g.text(x+100+j*70,y+25,label,size=11)
        for j,a in enumerate(("NRB","RB")):
            g.text(x+50,y+68+j*70,a,anchor="end",size=11)
            for k,b in enumerate(("NRB","RB")):
                n=values[m][f"true_{a}_pred_{b}"]
                t=min(1,n/105)
                color="#%02x%02x%02x"%tuple(round(248+(v-248)*t) for v in (47,100,153))
                g.rect(x+65+k*70,y+29+j*70,70,70,color,"white")
                g.text(x+100+k*70,y+71+j*70,n,size=16,color="white" if t>.6 else "#222")
        g.text(x+135,y+190,"Predicted class",size=11)
    g.save(out/"test_confusion.svg")
    for kind,xlabel,ylabel,area in (("ROC","False positive rate","True positive rate","roc_auc"),
                                    ("PR","Recall","Precision","pr_auc")):
        g=SVG(850,520,"Final test "+kind+" | RB positive")
        px,py=axes(g,85,60,490,390)
        for i in range(6):
            x=i/5
            g.text(px(x),469,f"{x:.1f}",size=11)
        g.text(330,495,xlabel);g.text(85,48,ylabel,anchor="start",size=12)
        if kind=="ROC":g.line(px(0),py(0),px(1),py(1),"#888",1,"5 4")
        else:g.line(px(0),py(prevalence),px(1),py(prevalence),"#888",1,"5 4")
        entries=[]
        for i,(m,abbr) in enumerate(zip(NAMES,SHORT)):
            pts=[(px(r["x"]),py(r["y"])) for r in curve_rows if r["model"]==m and r["curve"]==kind]
            require(len(pts)>0,"Missing curve")
            g.polyline(pts,COLORS[i]);entries.append((f"{abbr}: {values[m][area]:.3f}",COLORS[i]))
        legend(g,entries,610,95);g.save(out/("test_"+kind.lower()+".svg"))


def verify_output(out):
    m=json.loads((out/"manifest.json").read_text())
    require(m["selected_model"]=="gradient_boosting" and m["new_fits"]==0 and m["cumulative_completed"]==10869
            and m["test_rows"]==158 and m["models_reused"]==8 and m["predictions"]==1264 and m["test_passes"]==1
            and m["target_loaded_after_predictions_sealed"] is True
            and m["final_test"]=="CONSUMED_NO_TUNING_NO_REPEAT","Test manifest")
    require(set(m["files"])==EXPECTED and {p.name for p in out.iterdir()}==EXPECTED|{"manifest.json"},"Output scope")
    require(all(sha(out/n)==h for n,h in m["files"].items()),"Artifact hash")
    require(all(ET.parse(out/n).getroot().tag=="{http://www.w3.org/2000/svg}svg" for n in EXPECTED if n.endswith(".svg")),"SVG")
    rows=list(csv.DictReader((out/"test_metrics.csv").read_text().splitlines()))
    require(len(rows)==8 and {r["model"] for r in rows}==set(NAMES)
            and [r["model"] for r in rows if r["selected_before_test"]=="True"]==["gradient_boosting"],"Metrics rows")
    for r in rows:
        require(sum(int(r[f"true_{a}_pred_{b}"]) for a in ("NRB","RB") for b in ("NRB","RB"))==158,"Confusion count")
    require(sha(out.parent/"frozen_predictions_before_targets.npz")==m["prediction_sha256"]
            and sha(out.parent/"final_test_private_scored.npz")==m["private_scored_sha256"],"Private cache hashes")


def run(out):
    start=time.perf_counter()
    require(not MARKER.exists() and not out.exists() and not (ROOT/REL).exists(),"Test already accessed or output exists")
    for log in (ROOT/"logs").glob("qsar_final_test_*.txt"):
        require("QSAR_FINAL_TEST_ACCESS_STARTED;" not in log.read_text(),"Published access log exists")
    cfg=read_json("configs/qsar_final_test_freeze.json")
    require(cfg["final_test_authorized"] is True and cfg["selected_model"]=="gradient_boosting"
            and cfg["new_fits"]==0 and cfg["test_rows"]==158 and cfg["test_passes"]==1
            and [m["name"] for m in cfg["models"]]==list(NAMES),"Frozen plan identity")
    q2=read_json(Q2+"manifest.json");q3=read_json(Q3+"manifest.json");q5=read_json(Q5+"manifest.json")
    p=read_json(Q5+"selection_protocol.json");e=read_json("results/q5/eligibility_review.json")
    require(p["winner_by_approved_rule"]==e["eligible_winner"]==cfg["selected_model"]
            and p["final_test_authorized"] is False and q5["test_access"]=="NONE_QSAR_LOCKED_CCPP_CONSUMED","Previous scope")
    paths,hashes=ledgers(q2,q3)
    require(q5["ledger_sha256"]==hashes and q5["cumulative_completed"]==10869,"Historical fit ledger")
    X,y,ids,prov=load_train("qsar")
    features=list(prov["features"]);V,v,vids,vhash=load_validation(ids,features)
    require(X.shape==(736,41) and V.shape==(158,41) and prov["train_sha256"]==cfg["train_sha256"]==q2["train_sha256"]
            and vhash==cfg["validation_sha256"]==q2["validation_sha256"]
            and digest(vids.tolist())==q2["validation_ids_sha256"],"Train/validation identity")
    mp=ROOT/"data/splits/qsar_manifest.csv"
    require(sha(mp)==cfg["split_manifest_sha256"]==q2["split_manifest_sha256"]==prov["manifest_sha256"],"Split manifest")
    split=pd.read_csv(mp)
    require(split.source_row_id.is_unique and set(split.partition)=={"train","validation","test"},"Split IDs")
    expected=set(split.loc[split.partition=="test","source_row_id"])
    require(len(expected)==158 and len(split)==1052 and set(ids.tolist())==set(split.loc[split.partition=="train","source_row_id"])
            and set(vids.tolist())==set(split.loc[split.partition=="validation","source_row_id"])
            and not expected.intersection(ids.tolist()+vids.tolist()),"Test partition identity")
    val={r["model"]:r for r in csv.DictReader(pinned(FREEZE,Q2+"validation_metrics.csv").decode().splitlines())}
    private=LOCAL/"predictions_private.npz"
    require(sha(private)==q2["private_prediction_sha256"],"Validation cache hash")
    test=ROOT/"data/private_test/qsar_test.csv"
    require(test.is_file(),"Private QSAR test file absent")
    models={};cache={}
    with threadpool_limits(limits=4),np.load(private,allow_pickle=False) as original:
        require(list(original["models"])==list(NAMES) and np.array_equal(original["validation_ids"],vids)
                and np.array_equal(original["validation_actual"],v),"Validation cache identity")
        for k,m in enumerate(cfg["models"]):
            name=m["name"];entry=q2["local_model_cache"][name];prior=p["models"][k]
            require(all(m[key]==prior[key] for key in ("name","candidate","candidate_id","fold_keys","phase"))
                    and m["eligible"]==next(r["eligible"] for r in e["models"] if r["model"]==name)
                    and m["candidate_id"]==entry["candidate_id"]==val[name]["candidate_id"]
                    and m["pipeline_sha256"]==entry["pipeline_sha256"]==p["local_pipeline_sha256"][name]
                    and m["fit_key"]==entry["fit_key"],"Frozen candidate identity "+name)
            path=LOCAL/"models"/(name+".joblib")
            require(sha(path)==m["pipeline_sha256"],"Pipeline hash "+name)
            model=joblib.load(path);pr,sc=predict(model,V)
            require(np.array_equal(pr,original["validation_pred"][k])
                    and np.allclose(sc,original["validation_score"][k],rtol=1e-12,atol=1e-12),"Validation replay "+name)
            measured=flat(metrics(v,pr,sc))
            require(all(np.isclose(measured[key],float(val[name][key]),rtol=1e-10,atol=1e-12) for key in measured),"Published metrics "+name)
            models[name]=model;cache[name]=sha(path)
        print("QSAR_PRETEST_REPLAY_PASS",flush=True)
        # Persistent, exclusive, fsynced marker before reading any private test content.
        seal(MARKER,dict(status="ACCESS_STARTED_NO_RETRY",freeze_commit=FREEZE,plan_sha256=sha(PLAN),
                         source_commit=git("rev-parse","HEAD").decode().strip(),
                         local_evidence=str(out.parent.relative_to(ROOT))))
        print("QSAR_FINAL_TEST_ACCESS_STARTED; NO AUTOMATIC RETRY",flush=True)
        test_hash=sha(test)
        tx,tids=feature_only(test,features,expected)
        begin=time.perf_counter()
        outputs={name:predict(models[name],tx) for name in NAMES}
        inference=time.perf_counter()-begin
    pred=np.stack([outputs[n][0] for n in NAMES]);scores=np.stack([outputs[n][1] for n in NAMES])
    require(pred.shape==scores.shape==(8,158),"Prediction shape")
    predfile=out.parent/"frozen_predictions_before_targets.npz"
    predhash=save_npz(predfile,row_ids=tids,models=np.array(NAMES),predictions=pred,RB_probability=scores)
    require(sha(predfile)==predhash and sha(test)==test_hash,"Sealed prediction hash")
    print("QSAR_PREDICTIONS_SEALED "+predhash,flush=True)
    actual=target_only(test,tids)
    require(sha(test)==test_hash and sha(predfile)==predhash and np.sum(actual=="RB")==53,"Test target/hash mismatch")
    with np.load(predfile,allow_pickle=False) as saved:
        require(np.array_equal(saved["row_ids"],tids) and np.array_equal(saved["models"],np.array(NAMES))
                and np.array_equal(saved["predictions"],pred) and np.array_equal(saved["RB_probability"],scores),"Prediction readback")
    # Score only sealed predictions; never refit, re-predict test, or change selection.
    rows=report_rows(actual,outputs,cfg,val)
    curve_rows=[{k:v for k,v in r.items() if k!="threshold"} for r in curves(actual,outputs)]
    localhash=save_npz(out.parent/"final_test_private_scored.npz",row_ids=tids,actual=actual,
                       models=np.array(NAMES),predictions=pred,RB_probability=scores)
    require([sha(p) for p in paths]==hashes and all(sha(LOCAL/"models"/(m+".joblib"))==h for m,h in cache.items())
            and sha(private)==q2["private_prediction_sha256"],"Frozen artifacts changed")
    out.mkdir(parents=True)
    write_csv(out/"test_metrics.csv",rows);write_csv(out/"test_curves.csv",curve_rows)
    render(out,rows,curve_rows,float(np.mean(actual=="RB")))
    manifest=dict(source_commit=git("rev-parse","HEAD").decode().strip(),freeze_commit=FREEZE,freeze_sha256=sha(PLAN),
                  selected_model=cfg["selected_model"],models_reused=8,train_rows=736,validation_rows=158,test_rows=158,
                  new_fits=0,cumulative_completed=10869,predictions=1264,test_passes=1,
                  target_loaded_after_predictions_sealed=True,prediction_sha256=predhash,private_scored_sha256=localhash,
                  test_file_sha256=test_hash,local_pipeline_sha256=cache,ledger_sha256=hashes,
                  final_test="CONSUMED_NO_TUNING_NO_REPEAT",ccpp_test="PREVIOUSLY_CONSUMED_NOT_ACCESSED",
                  inference_seconds=inference,elapsed_seconds=time.perf_counter()-start,
                  files={p.name:sha(p) for p in sorted(out.iterdir())})
    save_json(out/"manifest.json",manifest);verify_output(out)
    print(PASS,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--authorize-final-test",action="store_true")
    p.add_argument("--verify-only",action="store_true")
    p.add_argument("--output",required=True,type=Path);a=p.parse_args();out=a.output.resolve()
    require(out.name=="publish" and out.parent.parent==(ROOT/"scratch").resolve(),"Output path")
    if a.verify_only:
        verify_output(out);return
    require(a.authorize_final_test,"Explicit post-freeze authorization required")
    with (WORK/"controller.lock").open("a+b") as ctl:
        fcntl.flock(ctl.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (WORK/"workers.lock").open("a+b") as guard:
            fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(out)


if __name__=="__main__":
    main()
