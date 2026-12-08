"""Q1 controlled leakage demonstration; no final test or model selection."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from run_mlp_lbfgs_smoothmax_full import ROOT, WORK, pinned, load_train, load_validation, sha, git, require, write_csv
from cv_engine import metrics, publish_json
from fit_ledger import FitLedger, fit_key

FREEZE="0fb0783c50f0c6af46b91105e3ac13c20fa4c609"
PRIOR="2cb21097f607c3183a8203eeb74c4100151e9cec"
PLAN=ROOT/"configs/q1_leakage_evidence.json"
LEDGER=WORK/"q1_leakage"/"ledger.json"
PASS="Q1_LEAKAGE_PASS; 2 DIAGNOSTIC FITS; 10842 CUMULATIVE; NO TEST ACCESS"


def fit_arm(X,y,V,*,invalid,alpha=1,degree=2):
    """Only first scaler's fit scope differs. No validation targets accepted."""
    require(X.ndim==V.ndim==2 and X.shape[1]==V.shape[1] and len(y)==len(X),"Shape mismatch")
    require(np.isfinite(X).all() and np.isfinite(V).all() and np.isfinite(y).all(),"Nonfinite data")
    first=StandardScaler().fit(np.concatenate([X,V]) if invalid else X)
    tr=first.transform(X)
    poly=PolynomialFeatures(degree=degree,include_bias=False,interaction_only=False).fit(tr)
    tr=poly.transform(tr)
    second=StandardScaler().fit(tr)
    model=Ridge(alpha=alpha).fit(second.transform(tr),y)
    require(int(first.n_samples_seen_)==len(X)+(len(V) if invalid else 0)
            and int(second.n_samples_seen_)==len(X),"Scaler fit scope mismatch")
    return Pipeline([("scale",first),("poly",poly),("expanded_scale",second),("model",model)])


def audit_tables(out):
    treatment=json.loads(pinned(PRIOR,"results/data_treatment/treatment_summary.json"))
    split=json.loads(pinned(PRIOR,"results/split/split_summary.json"))
    rows=[]
    for name in ("qsar","ccpp"):
        a=json.loads(pinned(PRIOR,f"results/audit/{name}_summary.json"))
        t=treatment["datasets"][name]; s=split["datasets"][name]
        ff=pd.read_csv(ROOT/f"results/audit/{name}_features.csv")
        require((ROOT/f"results/audit/{name}_features.csv").read_bytes()==pinned(PRIOR,f"results/audit/{name}_features.csv"),"Feature audit changed")
        rows.append({"dataset":name,"raw_rows":a["rows"],"clean_rows":t["remaining_rows"],
                     "features":a["features"],"float_features":int((ff.dtype=="float64").sum()),
                     "integer_features":int((ff.dtype=="int64").sum()),"target":a["target"],
                     "missing_features":a["missing_cells"],"missing_targets":a["target_missing"],
                     "duplicates_removed":t["duplicate_rows_removed"],"RH_flagged_removed":t["rh_rows_removed_after_deduplication"],
                     "conflicting_feature_groups":a["feature_groups_with_multiple_target_values"],
                     "numeric_parse_failures":a["numeric_parse_failures"],"infinite_features":a["infinite_feature_values"],
                     "train":s["sizes"]["train"],"validation":s["sizes"]["validation"],"test":s["sizes"]["test"],
                     "NRB_clean":t.get("class_counts",{}).get("NRB",""),"RB_clean":t.get("class_counts",{}).get("RB","")})
    write_csv(out/"dataset_audit.csv",rows)
    q=split["datasets"]["qsar"];sampling=[]
    for method in ("stratified","ordinary_random_comparison"):
        for part in ("train","validation","test"):
            for label in ("NRB","RB"):
                row=q[method][part][label]
                sampling.append({"method":method,"partition":part,"class":label,
                                 "count":row["count"],"proportion_pct":100*row["proportion"],
                                 "overall_proportion_pct":100*q["overall_class_distribution"][label]["proportion"],
                                 "absolute_deviation_pp":row["abs_deviation_pp"]})
    write_csv(out/"sampling_comparison.csv",sampling)


def protocol(path):
    # Diagram uses historical split metadata only; no individual test values.
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="500" viewBox="0 0 900 500">',
           '<rect width="900" height="500" fill="white"/>',
           '<g font-family="sans-serif" font-size="13" fill="#222">',
           '<text x="450" y="25" text-anchor="middle" font-size="18">Q1 | fixed partitions and controlled leakage</text>']
    def box(x,y,w,h,label,sub,color="#555"):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="white" stroke="{color}"/>')
        parts.append(f'<text x="{x+w/2}" y="{y+20}" text-anchor="middle">{label}</text>')
        parts.append(f'<text x="{x+w/2}" y="{y+39}" text-anchor="middle" font-size="11">{sub}</text>')
    def line(x,y,z,t,color="#555"):
        parts.append(f'<path d="M{x} {y} L{z} {t}" stroke="{color}" fill="none"/>')
    box(315,43,270,50,"Structural audit and fixed exclusions","QSAR 1,052 | CCPP 9,472")
    box(315,111,270,50,"Fixed split | seed 42","QSAR stratified | CCPP random")
    line(450,93,450,111)
    for x,label,sub in [(50,"Training","QSAR 736 | CCPP 6,630"),(345,"Development validation","QSAR 158 | CCPP 1,421"),(640,"Final test","Excluded from Q1 experiment")]:
        box(x,185,210,50,label,sub);line(450,161,x+105,185)
    box(50,270,330,50,"Valid: first scaler fit on train X","Then polynomial, second scaler and Ridge on train")
    box(520,270,330,50,"INVALID: first scaler fit on train + val X","Then polynomial, second scaler and Ridge on train","#b35806")
    line(155,235,215,270);line(155,235,685,270);line(450,235,685,270,"#b35806")
    box(285,355,330,50,"Same fixed development validation","RMSE, MAE, MSE, R squared")
    line(215,320,450,355);line(685,320,450,355)
    box(285,430,330,50,"Compare measured results","Invalid arm excluded from model selection")
    line(450,405,450,430)
    parts.append("</g></svg>")
    path.write_text("\n".join(parts))


def run(out):
    start=time.perf_counter()
    cfg=json.loads(pinned(FREEZE,"configs/q1_leakage_evidence.json"))
    require(cfg["new_fits"]==2 and cfg["dataset"]=="ccpp" and not out.exists() and not LEDGER.exists(),"Q1 scope or previous fit ledger exists")
    prior=json.loads(pinned(PRIOR,"results/test/trade05_final_test/manifest.json"))
    require(prior["final_test"]=="CONSUMED_NO_TUNING_NO_REPEAT","Prior test state mismatch")
    historical=[WORK/"ledger.json",WORK/"mlp_lbfgs_smoothmax_full/continuation_ledger.json"]
    hashes=[sha(p) for p in historical]
    require(hashes==[prior["original_ledger_sha256"],prior["continuation_ledger_sha256"]],"Historical ledger mismatch")
    selected=json.loads(pinned(PRIOR,cfg["candidate_source"]))["selected"]["ridge"]
    candidate=selected["candidate"]
    require(selected["candidate_id"]==cfg["candidate_id"] and candidate["params"]=={"alpha":1}
            and candidate["preprocessing"]=={"degree":2,"include_bias":False,"interaction_only":False,"kind":"polynomial",
                                              "order":"standard_scaler_then_polynomial_then_standard_scaler"}
            and candidate["scaler"]=="standardization","Selected Ridge identity changed")
    X,y,ids,prov=load_train("ccpp")
    X=np.asarray(X,dtype=float);y=np.asarray(y,dtype=float)
    V,v,vids,vhash=load_validation(ids,prov["features"])
    require(len(X)==cfg["train_rows"] and len(V)==cfg["validation_rows"],"Split size mismatch")
    report=json.loads(pinned(PRIOR,"results/validation/trade05_selected_report/manifest.json"))
    require(vhash==report["validation_sha256"],"Validation provenance mismatch")
    out.mkdir(parents=True,exist_ok=False)
    audit_tables(out);protocol(out/"protocol.svg")
    ledger=FitLedger(LEDGER,cap=None)
    rows=[];scalers=[];predictions={}
    with threadpool_limits(limits=4):
        for invalid in (False,True):
            arm="INVALID_DIAGNOSTIC" if invalid else "VALID"
            key=fit_key(dataset="ccpp",model="ridge",scaler="standardization",
                        candidate={"phase":"q1_leakage","candidate_id":cfg["candidate_id"],"arm":arm,
                                   "training_sha256":prov["train_sha256"],"validation_sha256":vhash},fold=0)
            ledger.reserve(key)
            try:
                t=time.perf_counter()
                model=fit_arm(X,y,V,invalid=invalid)
                seconds=time.perf_counter()-t
                train_pred=model.predict(X);val_pred=model.predict(V)
                predictions[arm]=val_pred
                fit_rows=[]
                for part,a,p in (("train",y,train_pred),("validation",v,val_pred)):
                    m=metrics(a,p)
                    require(all(np.isfinite(z) for z in m.values()),"Nonfinite metric")
                    fit_rows.append({"arm":arm,"partition":part,"n":len(a),
                                     "first_scaler_fit_rows":len(X)+(len(V) if invalid else 0),
                                     "estimator_fit_rows":len(X),"fit_seconds":seconds,**m})
                first=model.named_steps["scale"]
                for i,name in enumerate(prov["features"]):
                    scalers.append({"arm":arm,"feature":name,"mean":float(first.mean_[i]),"scale":float(first.scale_[i])})
                # Save the valid fitted pipeline for potential later reuse, never select invalid.
                if not invalid:
                    artifact=LEDGER.parent/"valid_ridge.joblib"
                    require(not artifact.exists(),"Valid artifact collision")
                    joblib.dump(model,artifact)
                    require(np.array_equal(joblib.load(artifact).predict(V),val_pred),"Saved model replay mismatch")
                publish_json(LEDGER.parent/(arm+".json"),{"fit_key":key,"rows":fit_rows})
                rows.extend(fit_rows);ledger.finish(key,success=True)
            except Exception as exc:
                ledger.finish(key,success=False,error=str(exc));raise
    state=ledger.summary()
    require(state["completed"]==state["attempts"]==2 and state["active"]==state["failed"]==0
            and [sha(p) for p in historical]==hashes,"Ledger reconciliation failed")
    write_csv(out/"leakage_metrics.csv",rows);write_csv(out/"scaler_statistics.csv",scalers)
    a,b=rows[1],rows[3]
    delta=[{"metric":k,"valid":a[k],"invalid":b[k],"invalid_minus_valid":b[k]-a[k]} for k in ("rmse","mse","mae","r2")]
    write_csv(out/"validation_delta.csv",delta)
    m={"source_commit":git("rev-parse","HEAD").decode().strip(),"plan_sha256":sha(PLAN),
       "new_fits":2,"historical_completed":10840,"cumulative_completed":10842,
       "train_rows":len(X),"validation_rows":len(V),"validation_sha256":vhash,
       "train_sha256":prov["train_sha256"],"historical_ledger_hashes":hashes,
       "diagnostic_ledger_sha256":sha(LEDGER),"valid_model_sha256":sha(LEDGER.parent/"valid_ridge.joblib"),
       "invalid_arm_excluded_from_selection":True,"test_access":"NONE_CCPP_ALREADY_CONSUMED_QSAR_LOCKED",
       "elapsed_seconds":time.perf_counter()-start,"files":{p.name:sha(p) for p in sorted(out.iterdir())}}
    (out/"manifest.json").write_text(json.dumps(m,indent=2,allow_nan=False)+"\n")
    print("Q1_VALIDATION_DELTA "+json.dumps(delta),flush=True);print(PASS,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument("--authorize-q1",action="store_true");p.add_argument("--output",required=True,type=Path)
    a=p.parse_args();out=a.output.resolve()
    require(a.authorize_q1 and out.name=="publish" and out.parent.parent==(ROOT/"scratch").resolve(),"Authorization/output required")
    with (WORK/"controller.lock").open("a+b") as ctl:
        fcntl.flock(ctl.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (WORK/"workers.lock").open("a+b") as guard:
            fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);run(out)

if __name__=="__main__": main()
