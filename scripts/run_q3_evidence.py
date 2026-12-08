"""Q3: fixed CCPP audit, regression evidence, coefficient paths and residual diagnostics."""
import argparse
import csv
import fcntl
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from run_mlp_lbfgs_smoothmax_full import (
    ROOT, WORK, pinned, load_sources, original, specs, load_train,
    load_validation, sha, git, require, write_csv, read_checkpoint, trade,
    make_round2_pipeline, folds,
)
from cv_engine import metrics, publish_json
from fit_ledger import FitLedger, fit_key
from q2_svg import SVG, COLORS

FREEZE="29211e61024c5fc938311b8724ffd355f0f02db3"
PRIOR="5ec0276db8e38b0f8261fe8d6a4d8cb7209b7785"
Q1="655dc081efc9ae2f84022b1e33c26e8d40a435b7"
Q2="23153d67645fe7327e14fefbb4c366df059db42f"
REPORT="a41f5580b79942198cdd9db1fb8a0f907af91045"
LOCAL=WORK/"q3_evidence"
LEDGER=LOCAL/"ledger.json"
NAMES=("dummy_regressor","ordinary_least_squares","ridge","lasso")
FEATURES=("AT","V","AP","RH")
COLS=FEATURES+("PE",)
UNITS=("deg C","cm Hg","mbar","percent","MW")
METRICS=("mse","rmse","mae","r2")
PASS="Q3_EVIDENCE_PASS; 3 VALIDATION FITS; 6 COEFFICIENT FITS; 10869 CUMULATIVE; NO TEST ACCESS"


def close_metrics(a,b):
    return all(np.isclose(float(a[k]),float(b[k]),rtol=1e-10,atol=1e-8) for k in METRICS)


def audit(X,y):
    a=np.column_stack([X,y]); stats=[]; hist=[]
    require(a.shape[1]==5 and np.isfinite(a).all(),"Invalid audit inputs")
    for j,(name,unit) in enumerate(zip(COLS,UNITS)):
        z=a[:,j];q1,med,q3=np.quantile(z,[.25,.5,.75]);iqr=q3-q1
        lo=q1-1.5*iqr; hi=q3+1.5*iqr
        mask=(z<lo)|(z>hi); within=z[~mask]
        stats.append(dict(variable=name,unit=unit,n=len(z),missing=0,mean=float(z.mean()),
             sd=float(z.std(ddof=1)),minimum=float(z.min()),q1=float(q1),median=float(med),q3=float(q3),
             maximum=float(z.max()),iqr=float(iqr),lower_fence=float(lo),upper_fence=float(hi),
             whisker_low=float(within.min()),whisker_high=float(within.max()),
             low_outliers=int((z<lo).sum()),high_outliers=int((z>hi).sum()),
             outlier_count=int(mask.sum()),outlier_pct=float(100*mask.mean())))
        counts,edges=np.histogram(z,bins=30)
        require(int(counts.sum())==len(z),"Histogram coverage")
        for i,n in enumerate(counts):
            hist.append(dict(variable=name,unit=unit,left=float(edges[i]),right=float(edges[i+1]),count=int(n)))
    corr=np.corrcoef(a,rowvar=False)
    require(np.isfinite(corr).all(),"Undefined correlation")
    pairs=[dict(variable_a=COLS[i],variable_b=COLS[j],pearson_r=float(corr[i,j]),
          high_abs_r=bool(abs(corr[i,j])>=.8 and i!=j),both_predictors=bool(i<4 and j<4))
          for i in range(5) for j in range(5)]
    return stats,hist,pairs


def plot_axes(g,x0,y0,w,h,xlim,ylim,xticks=None,yticks=None):
    def px(x):return x0+w*(x-xlim[0])/(xlim[1]-xlim[0])
    def py(y):return y0+h*(ylim[1]-y)/(ylim[1]-ylim[0])
    for y in np.linspace(*ylim,5) if yticks is None else yticks:
        g.line(x0,py(y),x0+w,py(y),"#e5e5e5")
        g.text(x0-8,py(y)+4,f"{y:.3g}",anchor="end",size=11)
    for x in np.linspace(*xlim,5) if xticks is None else xticks:
        g.text(px(x),y0+h+17,f"{x:.3g}",size=11)
    g.line(x0,y0,x0,y0+h,"#333");g.line(x0,y0+h,x0+w,y0+h,"#333")
    return px,py


def safe_range(a,b):
    a=float(a);b=float(b)
    if b<=a:return a-.5,b+.5
    return a,b


def audit_plots(out,stats,hist,pairs):
    g=SVG(1100,660,f"CCPP training distributions (n={stats[0]['n']})")
    for j,(name,unit) in enumerate(zip(COLS,UNITS)):
        rr=[r for r in hist if r["variable"]==name]
        x0=75+(j%3)*355;y0=85+(j//3)*305
        lo,hi=rr[0]["left"],rr[-1]["right"]
        ymax=max(r["count"] for r in rr)*1.05
        px,py=plot_axes(g,x0,y0,270,215,(lo,hi),(0,ymax))
        for r in rr:g.rect(px(r["left"]),py(r["count"]),max(0,px(r["right"])-px(r["left"])-.3),py(0)-py(r["count"]),COLORS[0])
        g.text(x0+135,y0-15,name+" ("+unit+")")
    g.save(out/"training_histograms.svg")
    g=SVG(850,490,"CCPP training boxplots | 1.5 IQR whiskers")
    for j,s in enumerate(stats):
        lo,hi=safe_range(s["minimum"],s["maximum"]); y=82+j*75
        mx=lambda z:160+590*(z-lo)/(hi-lo)
        g.text(145,y+4,s["variable"]+" ("+s["unit"]+")",anchor="end",size=12)
        g.line(mx(s["whisker_low"]),y,mx(s["whisker_high"]),y,"#555")
        for k in ("whisker_low","whisker_high"):g.line(mx(s[k]),y-12,mx(s[k]),y+12,"#555")
        g.rect(mx(s["q1"]),y-14,mx(s["q3"])-mx(s["q1"]),28,"#b4cbe2","#52739a")
        g.line(mx(s["median"]),y-14,mx(s["median"]),y+14,"#222",2)
        g.text(mx(lo),y+31,f"{lo:.3g}",size=11)
        g.text(mx(hi),y+31,f"{hi:.3g}",size=11)
        g.text(825,y+4,str(s["outlier_count"]),anchor="end",size=12)
    g.text(825,57,"Flags",anchor="end",size=11)
    g.text(425,470,"Independent scale per variable; whiskers show in-fence extremes",size=11)
    g.save(out/"training_boxplots.svg")
    g=SVG(570,520,"Training Pearson correlation")
    for i,name in enumerate(COLS):
        g.text(140+i*75,72,name)
        g.text(94,123+i*75,name,anchor="end")
    for r in pairs:
        i=COLS.index(r["variable_a"]);j=COLS.index(r["variable_b"]);v=r["pearson_r"]
        end=(48,103,156) if v>=0 else (187,86,61)
        rgb=tuple(round(245+(k-245)*abs(v)) for k in end)
        g.rect(103+j*75,85+i*75,75,75,"#%02x%02x%02x"%rgb,"white")
        g.text(140.5+j*75,128+i*75,f"{v:.3f}",color="white" if abs(v)>.65 else "#222")
    g.text(285,485,"Blue: positive | red: negative | high-correlation flag: |r| >= 0.8",size=11)
    g.save(out/"training_correlation.svg")


def curve_plot(out,filename,title,rows,xfield,series,xlabel,ylabel,log_x=False):
    # Each series has (name, rows, value key, color), all points on common axes.
    vals=[float(r[k]) for _,rr,k,_ in series for r in rr]
    trans=(lambda x:float(np.log10(x))) if log_x else float
    xs=[trans(r[xfield]) for r in rows]
    xlim=safe_range(min(xs),max(xs));mn,mx=min(vals),max(vals)
    pad=max((mx-mn)*.12,1e-6);ylim=(max(0,mn-pad),mx+pad)
    g=SVG(820,440,title)
    ticks=sorted(set(xs))
    px,py=plot_axes(g,85,65,550,300,xlim,ylim,xticks=[] if log_x else ticks)
    if log_x:
        for x in ticks:g.text(px(x),384,f"{10**x:.4g}",size=11)
    for i,(label,rr,k,color) in enumerate(series):
        rr=sorted(rr,key=lambda a:a[xfield]);points=[(px(trans(r[xfield])),py(r[k])) for r in rr]
        g.polyline(points,color)
        for x,y in points:g.rect(x-3,y-3,6,6,color)
        g.rect(650,90+24*i,15,10,color);g.text(672,99+24*i,label,anchor="start",size=12)
    g.text(360,415,xlabel);g.text(85,51,ylabel,anchor="start",size=11)
    g.save(out/filename)


def historical(selected):
    base=list(csv.DictReader(pinned(PRIOR,"results/cv/candidate_fit_diagnostics.csv").decode().splitlines()))
    rr=json.loads(pinned(PRIOR,"results/cv/refinement_round2_comparison.json"))["round2_candidates"]
    rows=[]
    for r in base:
        if r["family"] in NAMES:
            rows.append(dict(model=r["family"],phase="baseline",candidate_id=r["candidate_id"],
                scaler=r["scaler"],degree=1,alpha=json.loads(r["params"]).get("alpha",""),
                train_rmse=float(r["train_mean"]),cv_rmse=float(r["cv_mean"]),cv_sd=float(r["cv_sd"])))
    for r in rr:
        c=r["candidate"]
        if c["model"] in NAMES and c["dataset"]=="ccpp":
            rows.append(dict(model=c["model"],phase="refinement_round2",candidate_id=r["candidate_id"],
                scaler=c["scaler"],degree=c.get("preprocessing",{}).get("degree",1),
                alpha=c["params"].get("alpha",""),train_rmse=r["train_scalar_metrics"]["rmse"]["mean"],
                cv_rmse=r["cv_scalar_metrics"]["rmse"]["mean"],cv_sd=r["cv_scalar_metrics"]["rmse"]["sd"]))
    require(len({r["candidate_id"] for r in rows})==len(rows),"Duplicate historical candidate")
    for m in selected.values():
        r=[a for a in rows if a["candidate_id"]==m["candidate_id"]]
        require(len(r)==1 and np.isclose(r[0]["cv_rmse"],m["cv_scalar_metrics"]["rmse"]["mean"]),"Historical selected mismatch")
    return rows


def fit_model(ledger,entry,specs_,X,y,prov,kind):
    c=entry["candidate"]; name=c["model"]
    key=fit_key(dataset="ccpp",model=name,scaler=c["scaler"],
        candidate={"phase":"q3_evidence","kind":kind,"candidate":c,"train_sha256":prov["train_sha256"]},fold=0)
    model=make_round2_pipeline(c,specs_)
    ledger.reserve(key)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always");t=time.perf_counter()
            model.fit(X,y);sec=time.perf_counter()-t
        pred=np.asarray(model.predict(X),dtype=float)
        require(pred.shape==y.shape and np.isfinite(pred).all(),"Invalid train prediction")
        path=LOCAL/(key+".joblib")
        joblib.dump(model,path)
        restored=joblib.load(path)
        require(np.allclose(restored.predict(X),pred,rtol=1e-12,atol=1e-10),"Pipeline replay mismatch")
        info={"fit_key":key,"pipeline_sha256":sha(path),"fit_seconds":sec,
              "candidate":c,"kind":kind,"train_metrics":metrics(y,pred),
              "warnings":[str(w.message) for w in caught]}
        publish_json(LOCAL/(key+".json"),info)
        ledger.finish(key,success=True)
        return restored,info
    except Exception as e:
        if ledger.status(key)=="reserved":ledger.finish(key,success=False,error=str(e))
        raise


def coefficient_stats(model,name,alpha,candidate_id,origin):
    estimator=model.named_steps["model"]
    coef=np.asarray(estimator.coef_,dtype=float).ravel()
    labels=model.named_steps["poly"].get_feature_names_out(FEATURES)
    require(len(coef)==len(labels)==14 and np.isfinite(coef).all(),"Coefficient representation mismatch")
    row=dict(model=name,alpha=float(alpha),candidate_id=candidate_id,origin=origin,
             terms=len(coef),l1_norm=float(np.abs(coef).sum()),l2_norm=float(np.linalg.norm(coef)),
             exact_zero_count=int((coef==0).sum()),near_zero_count_abs_le_1e_8=int((np.abs(coef)<=1e-8).sum()),
             intercept=float(estimator.intercept_))
    terms=[dict(model=name,alpha=float(alpha),candidate_id=candidate_id,term=str(t),coefficient=float(v)) for t,v in zip(labels,coef)]
    return row,terms


def density_plot(out,name,a,p,residual=False):
    # Binned counts only; constant dummy predictions need a nonzero axis span.
    x=p if residual else a; y=p-a if residual else p
    if residual:
        xlim=safe_range(x.min(),x.max());edge=max(float(np.max(np.abs(y))),.01);ylim=(-edge,edge)
    else:
        xlim=ylim=safe_range(min(x.min(),y.min()),max(x.max(),y.max()))
    H,xe,ye=np.histogram2d(x,y,bins=45,range=[xlim,ylim])
    require(int(H.sum())==len(a),"Density coverage")
    stem=name+("_residual" if residual else "_actual_vs_predicted")
    write_csv(out/(stem+"_bins.csv"),[dict(x_left=float(xe[i]),x_right=float(xe[i+1]),y_bottom=float(ye[j]),y_top=float(ye[j+1]),count=int(H[i,j])) for i,j in np.argwhere(H>0)])
    g=SVG(660,540,name+" | "+("residual vs prediction" if residual else "actual vs prediction"))
    px,py=plot_axes(g,82,62,500,400,xlim,ylim)
    for i,j in np.argwhere(H>0):
        t=np.log1p(H[i,j])/np.log1p(H.max())
        col="#%02x%02x%02x"%tuple(round(248+(k-248)*t) for k in (48,103,156))
        g.rect(px(xe[i]),py(ye[j+1]),500/45,400/45,col)
    g.line(px(xlim[0]),py(0 if residual else xlim[0]),px(xlim[1]),py(0 if residual else xlim[1]),"#b35806",1.5,"5 3")
    g.text(332,505,"Predicted PE (MW)" if residual else "Actual PE (MW)")
    g.text(82,50,"Prediction minus actual (MW)" if residual else "Predicted PE (MW)",anchor="start",size=11)
    g.text(332,526,f"n = {len(a)} | log-density shading",size=11)
    g.save(out/(stem+".svg"))


def residual_cases(X,V,v,predictions):
    vp=np.asarray(predictions);mean=vp.mean(axis=0);res=mean-v
    order=np.argsort(-np.abs(res),kind="stable")[:10]
    mu=X.mean(axis=0);sd=X.std(axis=0);require((sd>0).all(),"Constant predictor")
    rows=[];context=[]
    for i,k in enumerate(order,1):
        cid=f"R{i:02d}"
        rows.append(dict(case_id=cid,actual_MW=round(float(v[k]),3),mean_prediction_MW=round(float(mean[k]),3),
             signed_residual_MW=round(float(res[k]),3),absolute_residual_MW=round(float(abs(res[k])),3),
             snapshot_prediction_sd_MW=round(float(vp[:,k].std(ddof=1)),3),
             snapshot_min_MW=round(float(vp[:,k].min()),3),snapshot_max_MW=round(float(vp[:,k].max()),3)))
        for j,name in enumerate(FEATURES):
            context.append(dict(case_id=cid,feature=name,training_z=round(float((V[k,j]-mu[j])/sd[j]),3),
                 outside_training_minmax=bool(V[k,j]<X[:,j].min() or V[k,j]>X[:,j].max())))
    return order,rows,context


def run(out):
    started=time.perf_counter()
    require(not out.exists() and not LOCAL.exists(),"Q3 output/ledger exists; inspect before retry")
    cfg=json.loads(pinned(FREEZE,"configs/q3_evidence.json"))
    require(cfg["new_fits"]==9 and cfg["test_access"]=="NONE_QSAR_LOCKED_CCPP_CONSUMED","Scope mismatch")
    for f in range(1,5):pinned(PRIOR,f"configs/search_spaces_batch{f}.json")
    for rel in ("src/model_factory.py","src/refinement_factory.py","src/round2_factory.py","src/cv_engine.py","results/split/split_summary.json","configs/trade05_selected_recipe.json"):
        pinned(PRIOR,rel)
    q1=json.loads(pinned(Q1,"results/q1/leakage_evidence/manifest.json"))
    q2=json.loads(pinned(Q2,"results/q2/classification_evidence/manifest.json"))
    past=[WORK/"ledger.json",WORK/"mlp_lbfgs_smoothmax_full/continuation_ledger.json",WORK/"q1_leakage/ledger.json",WORK/"q2_evidence/ledger.json"]
    hashes=q2["historical_ledger_hashes"]+[q2["q2_ledger_sha256"]]
    require([sha(p) for p in past]==hashes and q2["cumulative_completed"]==10860,"Historical ledger mismatch")
    state=json.loads(past[0].read_text());done={r["key"] for r in state["attempts"] if r["status"]=="completed" and r["partition"]=="train"}
    require(not state["active"] and len(done)==len(state["attempts"])==10820,"Historical fit count mismatch")
    X,y,ids,prov=load_train("ccpp");X=np.asarray(X,dtype=float);y=np.asarray(y,dtype=float);ids=np.asarray(ids)
    V,v,vids,vhash=load_validation(ids,prov["features"])
    require(X.shape==(6630,4) and V.shape==(1421,4) and tuple(prov["features"])==FEATURES and
        prov["train_sha256"]==q1["train_sha256"] and vhash==q1["validation_sha256"],"CCPP scope mismatch")
    model_specs=specs(ROOT)
    selected_all=json.loads(pinned(PRIOR,"results/cv/non_mlp_selected_candidates.json"))["selected"]
    selected={n:selected_all[n] for n in NAMES}
    require(tuple(m["name"] for m in cfg["models"])==NAMES,"Model scope mismatch")
    partitions=folds(X,y,False);cv_rows=[]
    for e in cfg["models"]:
        n=e["name"];s=selected[n];require(all(e[k]==s[k] for k in ("candidate","candidate_id","fold_keys")),"Frozen model mismatch")
        seen=set();fm=[]
        for key in e["fold_keys"]:
            require(key in done,"Missing CV fit")
            row=read_checkpoint(WORK/"folds",key);ident=row["identity"];f=ident["fold"];tr,va=partitions[f]
            require(f not in seen and ident["candidate"]==s["candidate"] and ident["spec"]==model_specs[n] and
                ident["train_ids"]==ids[tr].tolist() and ident["cv_ids"]==ids[va].tolist() and
                np.array_equal(y[va],row["actual"]) and close_metrics(metrics(y[va],row["predictions"]),row["metrics"]),"CV checkpoint mismatch")
            seen.add(f);fm.append(row["metrics"])
            for part,met,num in (("fold_train",row["train_metrics"],len(tr)),("cv",row["metrics"],len(va))):
                cv_rows.append(dict(model=n,fold=f,partition=part,n=num,fit_key=key,**{k:float(met[k]) for k in METRICS}))
        require(seen==set(range(10)),"CV coverage mismatch")
        for k in METRICS:
            vals=[m[k] for m in fm];ref=s["cv_scalar_metrics"][k]
            require(np.isclose(np.mean(vals),ref["mean"]) and np.isclose(np.std(vals,ddof=1),ref["sd"]),"CV summary mismatch")
    hist=historical(selected)
    require(sorted(r["degree"] for r in hist if r["model"]=="ordinary_least_squares" and r["scaler"]=="standardization")==[1,2,3],"OLS complexity path mismatch")
    for n in ("ridge","lasso"):
        for alpha in cfg["coefficient_paths"][n]:
            require(sum(r["model"]==n and r["degree"]==2 and r["alpha"]==alpha and r["scaler"]=="standardization" for r in hist)==1,"Historical alpha path mismatch")
    ridge_path=ROOT/cfg["ridge_reuse"]["cache"]
    require(sha(ridge_path)==cfg["ridge_reuse"]["sha256"]==q1["valid_model_sha256"],"Valid Ridge cache mismatch")
    ridge=joblib.load(ridge_path);expected=make_round2_pipeline(selected["ridge"]["candidate"],model_specs)
    require(ridge.named_steps["model"].get_params()==expected.named_steps["model"].get_params() and
        all(int(ridge.named_steps[k].n_samples_seen_)==len(X) for k in ("scale","expanded_scale")),"Ridge configuration mismatch")
    q1_rows=list(csv.DictReader(pinned(Q1,"results/q1/leakage_evidence/leakage_metrics.csv").decode().splitlines()))
    for a,p,part in ((y,ridge.predict(X),"train"),(v,ridge.predict(V),"validation")):
        ref=next(z for z in q1_rows if z["arm"]=="VALID" and z["partition"]==part)
        require(close_metrics(metrics(a,p),ref),"Ridge cache replay mismatch")
    # Verify every MLP snapshot before any new fit. No dependency on scratch report directory name.
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    old_report=json.loads(pinned(REPORT,"results/validation/trade05_selected_report/manifest.json"))
    old_rows=list(csv.DictReader(pinned(REPORT,"results/validation/trade05_selected_report/fold_metrics.csv").decode().splitlines()))
    require(vhash==old_report["validation_sha256"],"TRADE05 validation provenance mismatch")
    freeze=json.loads(pinned(PRIOR,"configs/trade05_selected_recipe.json"))
    sources=load_sources();vp=[];mlp_metrics=[]
    for f in range(10):
        row,value,tr,va,_=original("TRADE_05",f,sources["TRADE_05"],X,y,ids,prov,model_specs,done)
        require(row["key"]==freeze["folds"][f]["fit_key"] and value["checksum"]==freeze["folds"][f]["model_checksum"],"MLP freeze mismatch")
        pred=trade.predict_snapshot(value,V,model_specs);met=metrics(v,pred)
        ref=next(z for z in old_rows if z["partition"]=="validation" and int(z["fold"])==f)
        require(close_metrics(met,ref),"MLP validation replay mismatch")
        vp.append(pred);mlp_metrics.append(met)
    vp=np.stack(vp);require(vp.shape==(10,1421),"MLP prediction coverage")
    stat,histogram,pairs=audit(X,y)
    out.mkdir(parents=True);LOCAL.mkdir(parents=True)
    ledger=FitLedger(LEDGER,cap=None)
    models={"ridge":ridge};infos={"ridge":{"fit_key":"reused_Q1_VALID","pipeline_sha256":sha(ridge_path),"fit_seconds":float(next(z for z in q1_rows if z["arm"]=="VALID")["fit_seconds"]),"warnings":[]}}
    outputs={};valrows=[];coeff=[];terms=[]
    with threadpool_limits(limits=4):
        for n in NAMES:
            s=selected[n]
            if n!="ridge":
                print("Q3_VALIDATION_FIT "+n,flush=True);models[n],infos[n]=fit_model(ledger,s,model_specs,X,y,prov,"fixed_validation")
            model=models[n];info=infos[n];pred=np.asarray(model.predict(V),dtype=float);outputs[n]=pred
            for part,a,p in (("train",y,model.predict(X)),("validation",v,pred)):
                valrows.append(dict(model=n,partition=part,aggregation="single_full_training_pipeline",n=len(a),
                    candidate_id=s["candidate_id"],fit_origin="Q1_VALID_reused" if n=="ridge" else "Q3_new",
                    fit_seconds=info["fit_seconds"],**metrics(a,p),mse_sd="",rmse_sd="",mae_sd="",r2_sd=""))
        # Reuse selected pipelines; six additional alpha fits on training only.
        for n in ("ridge","lasso"):
            for alpha in cfg["coefficient_paths"][n]:
                rr=[r for r in hist if r["model"]==n and r["degree"]==2 and r["alpha"]==alpha and r["scaler"]=="standardization"]
                require(len(rr)==1,"Coefficient path historical alpha mismatch")
                h=rr[0];s=selected[n];candidate=json.loads(json.dumps(s["candidate"]));candidate["params"]["alpha"]=alpha
                if alpha==s["candidate"]["params"]["alpha"]:
                    model=models[n];origin="selected_pipeline_reused"
                else:
                    print(f"Q3_COEFFICIENT_FIT {n} alpha={alpha}",flush=True)
                    model,_=fit_model(ledger,{"candidate":candidate},model_specs,X,y,prov,"coefficient_diagnostic")
                    origin="training_only_diagnostic"
                row,tt=coefficient_stats(model,n,alpha,h["candidate_id"],origin)
                row.update(train_cv_rmse=h["train_rmse"],cv_rmse=h["cv_rmse"],cv_rmse_sd=h["cv_sd"])
                coeff.append(row);terms.extend(tt)
    state=ledger.summary()
    require(state["attempts"]==state["completed"]==9 and state["failed"]==state["active"]==0 and
        [sha(p) for p in past]==hashes,"Ledger reconciliation failed")
    # Primary MLP metrics remain ten-fold mean and SD, not a new ensemble choice.
    summary=list(csv.DictReader(pinned(REPORT,"results/validation/trade05_selected_report/summary.csv").decode().splitlines()))
    for part in ("train","cv","validation"):
        rr=next(z for z in summary if z["partition"]==part)
        m={k:float(rr[k+"_mean"]) for k in METRICS};sd={k+"_sd":float(rr[k+"_sd"]) for k in METRICS}
        if part=="validation":
            require(all(np.isclose(m[k],np.mean([a[k] for a in mlp_metrics])) and np.isclose(sd[k+"_sd"],np.std([a[k] for a in mlp_metrics],ddof=1)) for k in METRICS),"MLP summary replay mismatch")
        valrows.append(dict(model="TRADE_05",partition=part,aggregation="mean_of_10_snapshot_metrics",
             n={"train":5967,"cv":663,"validation":1421}[part],candidate_id="TRADE_05",fit_origin="original_AdamW_snapshots_reused",fit_seconds="",**m,**sd))
    meanp=vp.mean(axis=0);outputs["TRADE_05_mean_descriptive"]=meanp
    valrows.append(dict(model="TRADE_05_mean_descriptive",partition="validation",aggregation="equal_weight_snapshot_mean_prediction",
        n=len(v),candidate_id="TRADE_05",fit_origin="inference_only_not_selected_ensemble",fit_seconds="",**metrics(v,meanp),mse_sd="",rmse_sd="",mae_sd="",r2_sd=""))
    order,errors,context=residual_cases(X,V,v,vp)
    write_csv(out/"training_statistics.csv",stat);write_csv(out/"training_histogram_bins.csv",histogram);write_csv(out/"training_correlation.csv",pairs)
    audit_plots(out,stat,histogram,pairs)
    write_csv(out/"cv_fold_metrics.csv",cv_rows);write_csv(out/"regression_metrics.csv",valrows)
    write_csv(out/"historical_complexity.csv",hist)
    ols=[r for r in hist if r["model"]=="ordinary_least_squares" and r["scaler"]=="standardization"]
    require(sorted(r["degree"] for r in ols)==[1,2,3],"OLS complexity path mismatch")
    curve_plot(out,"ols_complexity.svg","OLS complexity | same 10 training CV folds",ols,"degree",
        [("Fold train",ols,"train_rmse",COLORS[0]),("CV",ols,"cv_rmse",COLORS[1])],"Polynomial degree","RMSE (MW)")
    write_csv(out/"coefficient_summary.csv",coeff);write_csv(out/"coefficients.csv",terms)
    for n in ("ridge","lasso"):
        rr=[r for r in coeff if r["model"]==n]
        curve_plot(out,n+"_alpha_cv.svg",n+" | original CV alpha comparison",rr,"alpha",
            [("Fold train",rr,"train_cv_rmse",COLORS[0]),("CV",rr,"cv_rmse",COLORS[1])],"Alpha (log scale)","RMSE (MW)",True)
        curve_plot(out,n+"_coefficient_norm.svg",n+" | fixed training coefficient shrinkage",rr,"alpha",
            [("L2 norm",rr,"l2_norm",COLORS[0]),("L1 norm",rr,"l1_norm",COLORS[1])],"Alpha (log scale)","Coefficient norm",True)
    write_csv(out/"largest_validation_residuals.csv",errors);write_csv(out/"residual_feature_context.csv",context)
    for n,p in outputs.items():
        for residual in (False,True):density_plot(out,n,v,p,residual)
    # Publish summaries by predicted-power equal-width bins, not individual row identities.
    rb=[]
    for n,p in outputs.items():
        # Equal-width bins; unique edges guard the constant dummy baseline.
        lo,hi=safe_range(p.min(),p.max());edges=np.linspace(lo,hi,11)
        for i in range(10):
            mask=(p>=edges[i]) & ((p<=edges[i+1]) if i==9 else (p<edges[i+1]))
            if not mask.any():continue
            e=p[mask]-v[mask]
            rb.append(dict(model=n,predicted_left_MW=float(edges[i]),predicted_right_MW=float(edges[i+1]),
                 n=int(mask.sum()),mean_residual_MW=float(e.mean()),rmse_MW=float(np.sqrt(np.mean(e**2))),
                 mae_MW=float(np.abs(e).mean())))
        require(sum(r["n"] for r in rb if r["model"]==n)==len(v),"Residual-bin coverage")
    write_csv(out/"residual_bin_summary.csv",rb)
    # Private IDs, exact predictions and raw feature values stay in ignored scratch.
    np.savez_compressed(LOCAL/"predictions_private.npz",validation_ids=vids,actual=v,mlp_snapshots=vp,
        **{n:p for n,p in outputs.items()})
    pd.DataFrame({"source_row_id":vids[order],"actual":v[order],"prediction":meanp[order],
                  **{n:V[order,j] for j,n in enumerate(FEATURES)}}).to_csv(LOCAL/"residual_cases_private.csv",index=False)
    m=dict(source_commit=git("rev-parse","HEAD").decode().strip(),plan_sha256=sha(ROOT/"configs/q3_evidence.json"),
        new_fits=9,validation_fits=3,coefficient_fits=6,mlp_new_fits=0,ridge_reused=True,historical_completed=10860,
        cumulative_completed=10869,train_rows=len(X),validation_rows=len(V),cv_checkpoints_reused=40,
        mlp_snapshots_reused=10,mlp_validation_predictions=int(vp.size),residual_cases=len(errors),
        train_sha256=prov["train_sha256"],validation_sha256=vhash,split_manifest_sha256=prov["manifest_sha256"],
        historical_ledger_hashes=hashes,q3_ledger_sha256=sha(LEDGER),local_model_cache=infos,
        private_prediction_sha256=sha(LOCAL/"predictions_private.npz"),test_access=cfg["test_access"],
        candidate_selection_changed=False,residual_sign="prediction minus actual",elapsed_seconds=time.perf_counter()-started,
        files={p.name:sha(p) for p in sorted(out.iterdir())})
    (out/"manifest.json").write_text(json.dumps(m,indent=2,allow_nan=False)+"\n")
    print("Q3_SUMMARY "+json.dumps({"models":len(outputs),"residual_cases":len(errors),"seconds":m["elapsed_seconds"]}),flush=True)
    print(PASS,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument("--authorize-q3",action="store_true");p.add_argument("--output",required=True,type=Path)
    a=p.parse_args();out=a.output.resolve()
    require(a.authorize_q3 and out.name=="publish" and out.parent.parent==(ROOT/"scratch").resolve(),"Authorization/output required")
    with (WORK/"controller.lock").open("a+b") as ctl:
        fcntl.flock(ctl.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (WORK/"workers.lock").open("a+b") as guard:
            fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);run(out)


if __name__=="__main__":main()
