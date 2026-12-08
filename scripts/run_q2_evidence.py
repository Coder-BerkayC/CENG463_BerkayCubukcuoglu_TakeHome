"""Q2 evidence: fixed classifiers, paired training-only ROS and validation diagnostics."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_curve, precision_recall_curve
from q2_svg import render_plots

from run_mlp_lbfgs_smoothmax_full import ROOT, WORK, pinned, load_train, sha, git, require, write_csv, specs, folds, read_checkpoint, make_round2_pipeline, canonical, digest
from cv_engine import metrics, publish_json
from fit_ledger import FitLedger, fit_key

FREEZE="7d3b73271aa344d8ad42acc25cbdec188e45c653"
PRIOR="6c316a7c2c1559a30f0c1e1fa36eb70ae04e25ea"
Q1="655dc081efc9ae2f84022b1e33c26e8d40a435b7"
PLAN=ROOT/"configs/q2_evidence.json"
LOCAL=WORK/"q2_evidence"
LEDGER=LOCAL/"ledger.json"
NAMES=("dummy_classifier","logistic_regression","gaussian_nb","knn","decision_tree","random_forest","adaboost","gradient_boosting")
SHORT=("Dummy","LR","GNB","KNN","DT","RF","AdaBoost","GB")
LABELS=("NRB","RB")
PASS="Q2_EVIDENCE_PASS; 8 VALIDATION FITS; 10 ROS FITS; 10860 CUMULATIVE; NO TEST ACCESS"


def load_validation(ids,features):
    split=json.loads(pinned(PRIOR,"results/split/split_summary.json"))["datasets"]["qsar"]
    mp=ROOT/"data/splits/qsar_manifest.csv"
    require(sha(mp)==split["manifest_sha256"],"Manifest hash mismatch")
    m=pd.read_csv(mp)
    require(m.source_row_id.is_unique and set(m.partition)=={"train","validation","test"},"Invalid manifest")
    path=ROOT/"data/prepared/qsar_validation.csv"
    v=pd.read_csv(path)
    expected=set(m.loc[m.partition=="validation","source_row_id"])
    require(len(v)==158==split["sizes"]["validation"] and v.source_row_id.is_unique
            and set(v.source_row_id)==expected and not expected.intersection(ids)
            and not expected.intersection(m.loc[m.partition=="test","source_row_id"]),"Validation split mismatch")
    require(list(v.drop(columns=["source_row_id","class"]).columns)==features
            and v["class"].value_counts().to_dict()=={"NRB":105,"RB":53},"Validation schema mismatch")
    V=v[features].to_numpy(dtype=np.float64);y=v["class"].to_numpy(dtype=str)
    require(np.isfinite(V).all(),"Nonfinite validation feature")
    return V,y,v.source_row_id.to_numpy(),sha(path)


def counts(y):
    y=np.asarray(y)
    require(set(y.tolist())==set(LABELS),"Both classes required")
    return {label:int(np.sum(y==label)) for label in LABELS}


def flat(m):
    out={k:float(m[k]) for k in ("accuracy","macro_f1","balanced_accuracy","roc_auc","pr_auc","average_precision")}
    for kind in ("precision","recall","f1"):
        for label in LABELS:
            out[f"{label}_{kind}"]=float(m["per_class_"+kind][label])
    for i,a in enumerate(LABELS):
        for j,b in enumerate(LABELS):
            out[f"true_{a}_pred_{b}"]=int(m["confusion_matrix"][i][j])
    require(all(np.isfinite(x) for x in out.values()),"Nonfinite metric")
    return out


def predict(model,X):
    pred=np.asarray(model.predict(X),dtype=str)
    classes=list(model.classes_)
    require(set(classes)==set(LABELS),"Class identity mismatch")
    score=np.asarray(model.predict_proba(X)[:,classes.index("RB")],dtype=float)
    require(len(pred)==len(score)==len(X) and set(pred.tolist())<=set(LABELS)
            and np.isfinite(score).all() and ((score>=0)&(score<=1)).all(),"Invalid predictions")
    return pred,score


def ros_indices(y,seed=42):
    """Repeat only original minority training indices, never validation rows."""
    y=np.asarray(y);n=counts(y)
    if n["NRB"]==n["RB"]: return np.arange(len(y))
    minority=min(n,key=n.get);majority=max(n,key=n.get)
    rng=np.random.default_rng(seed)
    extra=rng.choice(np.flatnonzero(y==minority),size=n[majority]-n[minority],replace=True)
    idx=np.concatenate([np.arange(len(y)),extra])
    require(counts(y[idx])["NRB"]==counts(y[idx])["RB"],"ROS did not balance classes")
    return idx


def fit_ros(pipeline,X,y,seed=42):
    # Fit every transform on unchanged training only, then repeat transformed rows.
    prep=pipeline[:-1]
    z=prep.fit_transform(X,y)
    idx=ros_indices(y,seed)
    pipeline.named_steps["model"].fit(z[idx],y[idx])
    return pipeline,idx


def same_metric(a,b):
    aa=flat(a);bb=flat(b)
    return aa.keys()==bb.keys() and all(np.isclose(aa[k],bb[k],rtol=1e-10,atol=1e-12) for k in aa)


def previous_evidence(cfg,X,y,ids,prov,model_specs,partitions):
    require(tuple(m["name"] for m in cfg["models"])==NAMES,"Model list changed")
    prior=json.loads(pinned(PRIOR,cfg["selected_source"]))["selected"]
    old=json.loads(pinned(Q1,"results/q1/leakage_evidence/manifest.json"))
    paths=[WORK/"ledger.json",WORK/"mlp_lbfgs_smoothmax_full/continuation_ledger.json",WORK/"q1_leakage/ledger.json"]
    hashes=old["historical_ledger_hashes"]+[old["diagnostic_ledger_sha256"]]
    require([sha(p) for p in paths]==hashes and old["cumulative_completed"]==10842,"Historical evidence changed")
    state=json.loads(paths[0].read_text());attempts=state["attempts"]
    completed={x["key"] for x in attempts if x["status"]=="completed" and x["partition"]=="train"}
    require(not state["active"] and state["cap"] is None and len(attempts)==len(completed)==10820,"Historical ledger incomplete")
    pool=hashlib.sha256(np.ascontiguousarray(X).tobytes())
    pool.update(canonical({"shape":list(X.shape),"y":y.tolist(),"ids":ids.tolist()}).encode())
    records={};cv_rows=[];cv_summary=[];oof={}
    for m in cfg["models"]:
        name=m["name"];ref=prior[name]
        require(all(m[k]==ref[k] for k in ("candidate","candidate_id","phase","fold_keys"))
                and len(set(m["fold_keys"]))==10,"Candidate freeze mismatch: "+name)
        rows={}
        for key in m["fold_keys"]:
            require(key in completed,"Selected fit not completed")
            row=read_checkpoint(WORK/"folds",key);ident=row["identity"];f=ident["fold"]
            require(0<=f<10 and f not in rows,"Duplicate/missing CV fold")
            tr,va=partitions[f]
            require(ident["candidate"]==m["candidate"] and ident["spec"]==model_specs[name]
                    and ident["pool_digest"]==pool.hexdigest() and ident["train_ids"]==ids[tr].tolist()
                    and ident["cv_ids"]==ids[va].tolist() and np.array_equal(y[va],row["actual"]),
                    "Historical fold identity mismatch: "+name)
            score=np.asarray(row["positive_scores"],dtype=float);pred=np.asarray(row["predictions"],dtype=str)
            require(len(pred)==len(score)==len(va) and np.isfinite(score).all()
                    and same_metric(metrics(y[va],pred,score),row["metrics"]),"Historical score replay mismatch")
            rows[f]=row
        require(set(rows)==set(range(10)),"Missing fold")
        records[name]=rows
        oo=np.empty(len(y),dtype="U3");sc=np.empty(len(y));coverage=np.zeros(len(y),dtype=int)
        for f,(tr,va) in enumerate(partitions):
            row=rows[f]
            oo[va]=row["predictions"];sc[va]=row["positive_scores"];coverage[va]+=1
            for part,met,n in (("fold_train",row["train_metrics"],len(tr)),("cv",row["metrics"],len(va))):
                cv_rows.append({"model":name,"candidate_id":m["candidate_id"],"fold":f,"partition":part,
                                "n":n,"fit_key":row["key"],"fit_seconds":row["fit_seconds"],
                                "inference_seconds":row["inference_seconds"],**flat(met)})
        require((coverage==1).all(),"OOF coverage mismatch")
        oof[name]=(oo,sc)
        for part,key in (("fold_train","train_metrics"),("cv","metrics")):
            fm=[flat(rows[f][key]) for f in range(10)]
            for metric in fm[0]:
                values=[x[metric] for x in fm];mean=float(np.mean(values));sd=float(np.std(values,ddof=1))
                cv_summary.append({"model":name,"partition":part,"metric":metric,"mean":mean,"sd":sd,"folds":10})
                if part=="cv" and metric in ref["cv_scalar_metrics"]:
                    expected=ref["cv_scalar_metrics"][metric]
                    require(np.isclose(mean,expected["mean"],rtol=1e-10,atol=1e-12)
                            and np.isclose(sd,expected["sd"],rtol=1e-10,atol=1e-12),"Published CV summary mismatch")
    return records,cv_rows,cv_summary,oof,paths,hashes


def fit_once(ledger,entry,model_specs,X,y,V,v,*,kind,fold,train_hash,validation_hash,save=None):
    candidate=entry["candidate"];name=entry["name"]
    key=fit_key(dataset="qsar",model=name,scaler=candidate["scaler"],
                candidate={"phase":"q2_evidence","kind":kind,"candidate_id":entry["candidate_id"],
                           "train_sha256":train_hash,"validation_sha256":validation_hash,
                           "seed":42},fold=fold)
    model=make_round2_pipeline(candidate,model_specs)
    ledger.reserve(key)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always");t=time.perf_counter()
            if kind=="ros_cv":
                model,idx=fit_ros(model,X,y)
            else:
                model.fit(X,y);idx=np.arange(len(y))
            seconds=time.perf_counter()-t
            pred,score=predict(model,V)
            times=[]
            for _ in range(5):
                t=time.perf_counter();p,s=predict(model,V);times.append(time.perf_counter()-t)
                require(np.array_equal(p,pred) and np.allclose(s,score,rtol=1e-12,atol=1e-12),"Prediction replay mismatch")
            met=metrics(v,pred,score)
            train_p,train_s=predict(model,X)
            tm=metrics(y,train_p,train_s)
        model_hash=None
        if save is not None:
            require(not save.exists(),"Model cache collision")
            joblib.dump(model,save)
            restored=joblib.load(save)
            p,s=predict(restored,V)
            require(np.array_equal(p,pred) and np.allclose(s,score,rtol=1e-12,atol=1e-12),"Saved pipeline replay mismatch")
            model_hash=sha(save)
        result={"fit_key":key,"model":name,"kind":kind,"fold":fold,"fit_seconds":seconds,
                "inference_seconds_median_5":float(np.median(times)),"train_original_counts":counts(y),
                "effective_fit_counts":counts(y[idx]),"validation_counts":counts(v),
                "metrics":met,"train_metrics":tm,"warnings":[str(w.message) for w in caught],
                "pipeline_sha256":model_hash,"candidate_id":entry["candidate_id"]}
        publish_json(LOCAL/(key+".json"),result)
        ledger.finish(key,success=True)
        return result,pred,score
    except Exception as exc:
        if ledger.status(key)=="reserved":ledger.finish(key,success=False,error=str(exc))
        raise


def error_context(X,V,v,pred,score,features):
    # Use only train mean/SD; raw feature values and source IDs are not exported.
    mu=X.mean(axis=0);sd=X.std(axis=0);nz=sd>0
    z=np.zeros_like(V);z[:,nz]=(V[:,nz]-mu[nz])/sd[nz]
    bad=np.flatnonzero(v!=pred)
    cases=[];context=[]
    for j,i in enumerate(bad,1):
        cid=f"E{j:03d}"
        cases.append({"case_id":cid,"actual":v[i],"predicted":pred[i],"RB_probability":round(float(score[i]),6)})
        order=np.argsort(-np.abs(z[i]),kind="stable")
        order=[k for k in order if nz[k]][:5]
        for rank,k in enumerate(order,1):
            context.append({"case_id":cid,"rank":rank,"feature":features[k],"training_z":round(float(z[i,k]),2)})
    return bad,cases,context


def curves(v,outputs):
    rows=[]
    for name,(p,s) in outputs.items():
        fpr,tpr,th=roc_curve(v,s,pos_label="RB")
        precision,recall,pt=precision_recall_curve(v,s,pos_label="RB")
        for kind,x,y,thresholds in (("ROC",fpr,tpr,th),("PR",recall,precision,pt)):
            for i,(a,b) in enumerate(zip(x,y)):
                value=float(thresholds[i]) if i<len(thresholds) and np.isfinite(thresholds[i]) else ""
                rows.append({"model":name,"curve":kind,"point":i,"x":float(a),"y":float(b),"threshold":value})
    return rows


def plots(out,val_rows,curve_rows,ros_summary):
    render_plots(out,val_rows,curve_rows,ros_summary,NAMES,SHORT,LABELS)


def run(out):
    started=time.perf_counter()
    require(not out.exists() and not LOCAL.exists(),"Q2 output/ledger exists: inspect before retry")
    cfg=json.loads(pinned(FREEZE,"configs/q2_evidence.json"))
    require(cfg["new_fits"]==18 and cfg["validation_refits"]==8 and cfg["imbalance"]["new_fits"]==10
            and cfg["test_access"]=="NONE_QSAR_LOCKED_CCPP_CONSUMED","Invalid scope")
    for f in range(1,5):pinned(PRIOR,f"configs/search_spaces_batch{f}.json")
    for rel in ("src/model_factory.py","src/refinement_factory.py","src/round2_factory.py","src/cv_engine.py","configs/evaluation_metrics.json","configs/split.json"):
        pinned(PRIOR,rel)
    X,y,ids,prov=load_train("qsar")
    X=np.asarray(X,dtype=np.float64);y=np.asarray(y,dtype=str);ids=np.asarray(ids)
    require(X.shape==(736,41) and counts(y)=={"NRB":488,"RB":248} and np.isfinite(X).all(),"Train scope mismatch")
    V,v,vids,vhash=load_validation(ids,prov["features"])
    model_specs=specs(ROOT);partitions=folds(X,y,True)
    records,cv_rows,cv_summary,oof,hist,hist_hash=previous_evidence(cfg,X,y,ids,prov,model_specs,partitions)
    q2=[m for m in cfg["models"] if m["name"] in ("logistic_regression","gaussian_nb","knn")]
    mean=lambda m:np.mean([records[m["name"]][f]["metrics"]["accuracy"] for f in range(10)])
    winner=max(q2,key=mean);require(winner["name"]==cfg["imbalance"]["model"]=="logistic_regression","ROS model changed")
    out.mkdir(parents=True);(LOCAL/"models").mkdir(parents=True)
    ledger=FitLedger(LEDGER,cap=None)
    val_rows=[];outputs={};cache={};ros_rows=[];oof_metrics=[]
    with threadpool_limits(limits=cfg["cpu_threads"]):
        for m in cfg["models"]:
            name=m["name"];print("VALIDATION_FIT "+name,flush=True)
            result,p,s=fit_once(ledger,m,model_specs,X,y,V,v,kind="validation",fold=0,
                train_hash=prov["train_sha256"],validation_hash=vhash,save=LOCAL/"models"/(name+".joblib"))
            outputs[name]=(p,s);cache[name]={"candidate_id":m["candidate_id"],"fit_key":result["fit_key"],
                  "pipeline_sha256":result["pipeline_sha256"],"fit_seconds":result["fit_seconds"]}
            val_rows.append({"model":name,"candidate_id":m["candidate_id"],"n":len(v),"fit_rows":len(y),
                             "fit_seconds":result["fit_seconds"],"inference_seconds_median_5":result["inference_seconds_median_5"],
                             "warnings":len(result["warnings"]),**flat(result["metrics"])})
            pp,ss=oof[name]
            oof_metrics.append({"model":name,"n":len(y),**flat(metrics(y,pp,ss))})
        for f,(tr,va) in enumerate(partitions):
            print(f"ROS_FOLD {f+1}/10",flush=True)
            old=records[winner["name"]][f];original=counts(y[tr]);valid=counts(y[va])
            result,p,s=fit_once(ledger,winner,model_specs,X[tr],y[tr],X[va],y[va],kind="ros_cv",fold=f,
                train_hash=prov["train_sha256"],validation_hash=digest(ids[va].tolist()))
            for arm,m,key,effective in (("original",old["metrics"],old["key"],original),
                    ("oversampled",result["metrics"],result["fit_key"],result["effective_fit_counts"])):
                ros_rows.append({"fold":f,"arm":arm,"fit_key":key,"train_NRB":original["NRB"],"train_RB":original["RB"],
                                 "fit_NRB":effective["NRB"],"fit_RB":effective["RB"],"cv_NRB":valid["NRB"],"cv_RB":valid["RB"],**flat(m)})
    metric_names=list(flat(records[winner["name"]][0]["metrics"]))
    ros_summary=[]
    for arm in ("original","oversampled","paired_delta_oversampled_minus_original"):
        row={"arm":arm,"folds":10}
        for k in metric_names:
            a=np.array([r[k] for r in ros_rows if r["arm"]=="original"])
            b=np.array([r[k] for r in ros_rows if r["arm"]=="oversampled"])
            values=a if arm=="original" else b if arm=="oversampled" else b-a
            row.update({k+"_mean":float(values.mean()),k+"_sd":float(values.std(ddof=1))})
        ros_summary.append(row)
    error_model=next((n for n in cfg["errors"]["model_priority"] if np.count_nonzero(outputs[n][0]!=v)>=cfg["errors"]["minimum"]),None)
    require(error_model is not None,"Fewer than ten validation errors in all fixed diagnostic candidates")
    bad,cases,context=error_context(X,V,v,*outputs[error_model],prov["features"])
    require(len(cases)>=10 and len(context)>=len(cases),"Insufficient error context")
    # Raw validation data and exact source IDs stay in the ignored local cache.
    raw=pd.DataFrame(V[bad],columns=prov["features"])
    raw.insert(0,"source_row_id",vids[bad]);raw.insert(0,"case_id",[x["case_id"] for x in cases])
    raw["actual"]=v[bad];raw["predicted"]=outputs[error_model][0][bad];raw["RB_probability"]=outputs[error_model][1][bad]
    raw.to_csv(LOCAL/"error_cases_private.csv",index=False)
    np.savez_compressed(LOCAL/"predictions_private.npz",validation_ids=vids,validation_actual=v,
        train_ids=ids,train_actual=y,models=np.array(NAMES),features=np.array(prov["features"]),
        validation_pred=np.stack([outputs[n][0] for n in NAMES]),validation_score=np.stack([outputs[n][1] for n in NAMES]),
        oof_pred=np.stack([oof[n][0] for n in NAMES]),oof_score=np.stack([oof[n][1] for n in NAMES]))
    curve_rows=curves(v,outputs)
    for name,rows in (("cv_fold_metrics.csv",cv_rows),("cv_summary.csv",cv_summary),
                      ("oof_metrics.csv",oof_metrics),("validation_metrics.csv",val_rows),("validation_curves.csv",curve_rows),
                      ("oversampling_folds.csv",ros_rows),("oversampling_summary.csv",ros_summary),
                      ("error_cases.csv",cases),("error_feature_context.csv",context)):
        write_csv(out/name,rows)
    publish_json(out/"candidate_configs.json",{"models":cfg["models"],"specs":{n:model_specs[n] for n in NAMES}})
    plots(out,val_rows,curve_rows,ros_summary)
    state=ledger.summary()
    require(state["attempts"]==state["completed"]==18 and state["active"]==state["failed"]==0
            and [sha(p) for p in hist]==hist_hash,"Ledger reconciliation failed")
    manifest={"source_commit":git("rev-parse","HEAD").decode().strip(),"plan_sha256":sha(PLAN),
              "new_fits":18,"validation_fits":8,"oversampling_fits":10,"historical_completed":10842,"cumulative_completed":10860,
              "train_rows":736,"validation_rows":158,"cv_checkpoints_reused":80,"oof_coverage":736,
              "train_sha256":prov["train_sha256"],"validation_sha256":vhash,"split_manifest_sha256":prov["manifest_sha256"],
              "validation_ids_sha256":digest(vids.tolist()),"train_ids_sha256":digest(ids.tolist()),
              "historical_ledger_hashes":hist_hash,"q2_ledger_sha256":sha(LEDGER),
              "local_model_cache":cache,"private_prediction_sha256":sha(LOCAL/"predictions_private.npz"),
              "private_error_cases_sha256":sha(LOCAL/"error_cases_private.csv"),
              "oversampling_model":winner["name"],"error_model":error_model,"error_cases":len(cases),
              "candidate_selection_changed":False,"test_access":"NONE_QSAR_LOCKED_CCPP_CONSUMED",
              "elapsed_seconds":time.perf_counter()-started,"files":{p.name:sha(p) for p in sorted(out.iterdir())}}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    print("Q2_VALIDATION "+json.dumps(val_rows),flush=True)
    print("Q2_ROS "+json.dumps(ros_summary),flush=True)
    print(f"Q2_ERROR_CASES {error_model} {len(cases)}",flush=True)
    print(PASS,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument("--authorize-q2",action="store_true");p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();out=a.output.resolve()
    require(a.authorize_q2 and out.name=="publish" and out.parent.parent==(ROOT/"scratch").resolve(),"Authorization/output required")
    with (WORK/"controller.lock").open("a+b") as ctl:
        fcntl.flock(ctl.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (WORK/"workers.lock").open("a+b") as guard:
            fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);run(out)

if __name__=="__main__":main()
