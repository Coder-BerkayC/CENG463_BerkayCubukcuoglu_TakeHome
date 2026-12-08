"""Q5(a-d): fixed validation only; cached pipelines, no real-data fitting or test."""
import argparse
import csv
import fcntl
import io
import itertools
import json
import time
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from run_q2_evidence import ROOT, WORK, LOCAL as Q2_LOCAL, NAMES, load_train, load_validation, predict, flat
from run_q4_evidence import ledgers, save_json
from run_mlp_lbfgs_smoothmax_full import pinned, sha, git, require, digest, write_csv
from cv_engine import metrics
from q2_svg import SVG, COLORS

FREEZE="3b253ac4c848773eb9a680622ed7acc38b795b80"
Q2="results/q2/classification_evidence/"
Q3="results/q3/regression_evidence/"
Q4="results/q4/tree_ensemble_evidence/"
SCOPE="NONE_QSAR_LOCKED_CCPP_CONSUMED"
PASS="Q5_EVIDENCE_PASS; 0 NEW FITS; 10869 CUMULATIVE; NO TEST ACCESS"
SEED=42
B=2000
NAMES=tuple(NAMES)
SHORT=dict(zip(NAMES,("Dummy","LR","GNB","KNN","DT","RF","AB","GB")))
KEYS=("noise_sigma","missing_pct","outlier_sigma")
CRITERIA=("accuracy","robustness","interpretability","cost","simplicity")
WEIGHTS=(10,7,3,2,1)
EXPECTED={
    "cv_comparison.csv","corruption_audit.csv","robustness_metrics.csv","robustness_summary.csv",
    "bootstrap_pairs.csv","cost_timing.csv","selection_scores.csv","sensitivity.csv",
    "robustness_noise.svg","robustness_missing.svg","robustness_outlier.svg",
    "bootstrap_intervals.svg","selection_scores.svg","selection_protocol.json",
}


def read_json(rel):
    return json.loads(pinned(FREEZE,rel))


def read_csv(rel):
    return list(csv.DictReader(io.StringIO(pinned(FREEZE,rel).decode())))


def half_up(n):
    return int(np.floor(n+0.5))


def scenario_catalog():
    cfg=read_json("configs/robustness.json")
    require(cfg["scenarios"]["total"]==294 and set(cfg["models"])==set(NAMES),"Robustness scope changed")
    rows=read_csv("configs/robustness_scenario_manifest.csv")
    levels=cfg["scenarios"]["levels"]
    expected=set(itertools.product(*(levels[k] for k in KEYS)))
    require(len(rows)==294 and len(expected)==294,"Scenario count")
    observed=set()
    for i,r in enumerate(rows):
        for k in KEYS:r[k]=float(r[k])
        r["interaction_order"]=int(r["interaction_order"])
        key=tuple(r[k] for k in KEYS)
        group="+".join(n for n,v in zip(("noise","missing","outlier"),key) if v>0) or "clean"
        require(r["scenario_id"]==f"Q5_R{i:03d}" and r["interaction_order"]==sum(v>0 for v in key)
                and r["group"]==group and key not in observed,"Scenario identity")
        observed.add(key)
    require(observed==expected and [sum(r["interaction_order"]==i for r in rows) for i in range(4)]==[1,17,96,180],"Scenario coverage")
    return rows


def corruption_context(X,V,is_float):
    """Only train statistics; common nested masks/draws for every model and severity."""
    X=np.asarray(X,dtype=float);V=np.asarray(V,dtype=float);is_float=np.asarray(is_float,dtype=bool)
    require(X.ndim==V.ndim==2 and X.shape[1]==V.shape[1]==len(is_float)
            and is_float.any() and len(X)>1 and np.isfinite(X).all() and np.isfinite(V).all(),"Corruption inputs")
    floats=np.flatnonzero(is_float)
    fill=np.median(X,axis=0)
    for j in np.flatnonzero(~is_float):
        vals,counts=np.unique(X[:,j],return_counts=True)
        require(np.all(vals==np.rint(vals)) and np.all(V[:,j]==np.rint(V[:,j])),"Discrete descriptor not integer")
        fill[j]=vals[np.argmax(counts)]  # smallest mode on ties
    rng=np.random.default_rng(SEED)
    shape=(len(V),len(floats))
    noise=rng.standard_normal(shape)
    out_idx=rng.permutation(noise.size)[:half_up(.05*noise.size)]
    out_sign=rng.choice(np.array([-1.,1.]),size=len(out_idx))
    miss_order=rng.permutation(V.size)
    return dict(floats=floats,sd=X.std(axis=0,ddof=1),fill=fill,low=X.min(axis=0),high=X.max(axis=0),
                noise=noise,out_idx=out_idx,out_sign=out_sign,miss_order=miss_order)


def corrupt(V,ctx,noise_sigma,missing_pct,outlier_sigma):
    """Apply noise, signed outliers, then missing mask and training-only imputation."""
    require(noise_sigma>=0 and outlier_sigma>=0 and 0<=missing_pct<=100,"Invalid severity")
    z=np.asarray(V,dtype=float).copy()
    f=ctx["floats"];sd=ctx["sd"][f]
    if noise_sigma:
        z[:,f]+=noise_sigma*ctx["noise"]*sd
    nout=0
    if outlier_sigma:
        r,c=np.unravel_index(ctx["out_idx"],ctx["noise"].shape)
        z[r,f[c]]+=outlier_sigma*ctx["out_sign"]*sd[c]
        nout=len(r)
    before_missing=z.copy()
    missing=ctx["miss_order"][:half_up(missing_pct*z.size/100)]
    r,c=np.unravel_index(missing,z.shape)
    z[r,c]=ctx["fill"][c]
    require(np.isfinite(z).all(),"Nonfinite corruption")
    before=(before_missing<ctx["low"])|(before_missing>ctx["high"])
    after=(z<ctx["low"])|(z>ctx["high"])
    return z,dict(noise_eligible_cells=int(len(V)*len(f)) if noise_sigma else 0,
                  outlier_selected_cells=int(nout),missing_imputed_cells=int(len(missing)),
                  outside_train_before_imputation=int(before.sum()),outside_train_after_imputation=int(after.sum()),
                  rows_outside_train_after_imputation=int(after.any(axis=1).sum()),
                  changed_cells=int(np.count_nonzero(z!=V)),
                  corrupted_matrix_digest=digest(z.tolist()))


def class_metrics(y,p):
    """Fixed two-class macro F1, including absent classes; no sklearn scorer wrapper."""
    y=np.asarray(y);p=np.asarray(p)
    require(y.shape==p.shape and y.ndim==1 and len(y)>0
            and set(y.tolist())<={"NRB","RB"} and set(p.tolist())<={"NRB","RB"},"Invalid labels")
    d={"accuracy":float(np.mean(y==p))}
    f1=[]
    for label,other in (("NRB","RB"),("RB","NRB")):
        tp=int(np.sum((y==label)&(p==label)));fp=int(np.sum((y!=label)&(p==label)))
        fn=int(np.sum((y==label)&(p!=label)))
        d[label+"_precision"]=tp/(tp+fp) if tp+fp else 0.
        d[label+"_recall"]=tp/(tp+fn) if tp+fn else 0.
        score=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
        d[label+"_f1"]=score;f1.append(score)
        d[f"true_{label}_pred_{label}"]=tp;d[f"true_{label}_pred_{other}"]=fn
    d["macro_f1"]=float(np.mean(f1))
    return d


def robustness_summary(rows):
    result=[]
    for m in NAMES:
        rr=[r for r in rows if r["model"]==m]
        clean=[r for r in rr if r["interaction_order"]==0]
        require(len(rr)==294 and len(clean)==1,"Missing robustness scenarios "+m)
        f0=clean[0]["macro_f1"]
        require(f0>0,"Undefined relative robustness: zero clean F1 "+m)
        groups={g:[r for r in rr if r["group"]==g] for g in
                ("noise","missing","outlier","noise+missing","noise+outlier","missing+outlier","noise+missing+outlier")}
        require(all(groups.values()),"Missing robustness group")
        means={g:float(np.mean([r["relative_retention_pct"] for r in pool])) for g,pool in groups.items()}
        single=float(np.mean([means[g] for g in ("noise","missing","outlier")]))
        pair=float(np.mean([means[g] for g in ("noise+missing","noise+outlier","missing+outlier")]))
        triple=means["noise+missing+outlier"]
        nonclean=[r for r in rr if r["interaction_order"]>0]
        worst=min(nonclean,key=lambda r:(r["macro_f1"],r["scenario_id"]))
        result.append(dict(model=m,clean_macro_f1=f0,single_retention_pct=single,pair_retention_pct=pair,
                           triple_retention_pct=triple,overall_relative_robustness_pct=(single+pair+triple)/3,
                           noise_only_retention_pct=means["noise"],missing_only_retention_pct=means["missing"],
                           outlier_only_retention_pct=means["outlier"],
                           mean_corrupted_macro_f1=float(np.mean([r["macro_f1"] for r in nonclean])),
                           worst_macro_f1=worst["macro_f1"],worst_scenario_id=worst["scenario_id"]))
    return result


def paired_bootstrap(y,predictions,resamples=B,seed=SEED):
    """Vectorized ordinary paired row bootstrap, same sample indices for all models."""
    y=np.asarray(y);n=len(y)
    require(n>0 and resamples>0 and set(predictions)==set(NAMES),"Bootstrap inputs")
    idx=np.random.default_rng(seed).integers(0,n,size=(resamples,n))
    actual=y[idx]
    scores={};observed={}
    for name in NAMES:
        p=np.asarray(predictions[name])
        observed[name]=class_metrics(y,p)["macro_f1"]
        pp=p[idx];fs=[]
        for label in ("NRB","RB"):
            tp=np.sum((actual==label)&(pp==label),axis=1)
            den=np.sum(actual==label,axis=1)+np.sum(pp==label,axis=1)
            fs.append(np.divide(2*tp,den,out=np.zeros(resamples,dtype=float),where=den!=0))
        scores[name]=(fs[0]+fs[1])/2
    rows=[]
    for a,b in itertools.combinations(NAMES,2):
        diff=scores[a]-scores[b]
        low,high=np.percentile(diff,[2.5,97.5])
        rows.append(dict(model_a=a,model_b=b,observed_macro_f1_difference=observed[a]-observed[b],
                         bootstrap_mean_difference=float(diff.mean()),bootstrap_sd=float(diff.std(ddof=1)) if resamples>1 else 0.,
                         ci_95_low=float(low),ci_95_high=float(high),contains_zero=bool(low<=0<=high),
                         resampling_unit="validation_row",sample_size=n,resamples=resamples,seed=seed,
                         interval="percentile_pointwise_not_familywise_corrected"))
    return rows,digest(idx.tolist())


def rank_utility(values, higher=True):
    """Average ranks, exact Fraction utility, no rounding before comparison."""
    n=len(values);require(n>=2 and all(np.isfinite(v) for v in values.values()),"Invalid rank values")
    names=sorted(values,key=lambda k:((-values[k] if higher else values[k]),k))
    result={};i=0
    while i<n:
        j=i+1
        while j<n and values[names[j]]==values[names[i]]:j+=1
        rank=Fraction(i+1+j,2)
        for k in names[i:j]:result[k]=(n-rank)/(n-1)
        i=j
    return result


def selection(cv,rob,cost,rubric):
    c={r["model"]:r for r in cv};r={x["model"]:x for x in rob}
    t={x["model"]:x for x in cost};rub={x["model"]:x for x in rubric}
    require(set(c)==set(r)==set(t)==set(rub)==set(NAMES),"Selection model scope")
    acc=rank_utility({m:c[m]["cv_accuracy_mean"] for m in NAMES})
    robust=rank_utility({m:r[m]["overall_relative_robustness_pct"] for m in NAMES})
    interp=rank_utility({m:rub[m]["interpretability"] for m in NAMES})
    train=rank_utility({m:t[m]["cv_fit_seconds_median"] for m in NAMES},False)
    infer=rank_utility({m:t[m]["inference_seconds_median_10"] for m in NAMES},False)
    simple=rank_utility({m:rub[m]["implementation_difficulty"] for m in NAMES},False)
    utilities={m:(acc[m],robust[m],interp[m],(train[m]+infer[m])/2,simple[m]) for m in NAMES}
    def rank(weights):
        w=[Fraction(x) for x in weights];den=sum(w)
        s={m:sum(a*b for a,b in zip(utilities[m],w))/den for m in NAMES}
        order=sorted(NAMES,key=lambda m:(-s[m],-c[m]["cv_accuracy_mean"],-r[m]["overall_relative_robustness_pct"],m))
        return order,s,[float(a/den) for a in w]
    order,s,_=rank(WEIGHTS)
    rows=[]
    for i,m in enumerate(order,1):
        rows.append(dict(model=m,rank=i,score=float(s[m]),score_exact=str(s[m]),
                         cv_accuracy_mean=c[m]["cv_accuracy_mean"],
                         relative_robustness_pct=r[m]["overall_relative_robustness_pct"],
                         clean_validation_macro_f1=r[m]["clean_macro_f1"],
                         interpretability=rub[m]["interpretability"],implementation_difficulty=rub[m]["implementation_difficulty"],
                         cv_fit_seconds_median=t[m]["cv_fit_seconds_median"],inference_seconds_median_10=t[m]["inference_seconds_median_10"],
                         utility_training=float(train[m]),utility_inference=float(infer[m]),
                         **{"utility_"+k:float(v) for k,v in zip(CRITERIA,utilities[m])}))
    variants=[("baseline",list(WEIGHTS))]
    for i,k in enumerate(CRITERIA):
        for sign in (-1,1):
            w=list(WEIGHTS);w[i]=Fraction(w[i])*(1+Fraction(sign,5))
            variants.append((k+("_minus20" if sign<0 else "_plus20"),w))
    sensitivity=[]
    for label,w in variants:
        ranked,scores,norm=rank(w)
        for i,m in enumerate(ranked,1):
            sensitivity.append(dict(scenario=label,model=m,rank=i,score=float(scores[m]),
                                    winner=ranked[0],winner_changed=ranked[0]!=order[0],
                                    **{"weight_"+k:v for k,v in zip(CRITERIA,norm)}))
    return rows,sensitivity,order[0]


def plots(out,rows,boot,ranked):
    for axis,group,label in zip(KEYS,("noise","missing","outlier"),
                                ("Gaussian noise | training SD multiplier","Missing feature cells (%)","Outlier shift | training SD multiplier")):
        g=SVG(980,510,"Validation Macro F1 | "+label)
        left,top,w,h=75,65,680,365
        levels=sorted({r[axis] for r in rows if r["group"] in ("clean",group)})
        px=lambda a:left+w*levels.index(a)/(len(levels)-1)
        py=lambda a:top+h*(1-a)
        for tick in np.linspace(0,1,6):
            g.line(left,py(tick),left+w,py(tick),"#e5e5e5")
            g.text(left-10,py(tick)+4,f"{tick:.1f}",anchor="end",size=11)
        g.line(left,top,left,top+h);g.line(left,top+h,left+w,top+h)
        for a in levels:
            g.text(px(a),top+h+23,f"{a:g}",size=10)
        for i,m in enumerate(NAMES):
            rr=sorted((r for r in rows if r["model"]==m and r["group"] in ("clean",group)),key=lambda r:r[axis])
            require(len(rr)==len(levels),"Plot coverage")
            pts=[(px(r[axis]),py(r["macro_f1"])) for r in rr]
            g.polyline(pts,COLORS[i])
            for x,y in pts:g.rect(x-2,y-2,4,4,COLORS[i])
            g.line(785,90+32*i,812,90+32*i,COLORS[i],2)
            g.text(825,94+32*i,SHORT[m],anchor="start")
        g.text(415,483,label+" (discrete severity levels)",size=12)
        g.save(out/("robustness_"+group+".svg"))
    g=SVG(1000,1030,"Paired validation Macro F1 differences | 95% pointwise percentile CI")
    lim=max(.01,max(abs(r[k]) for r in boot for k in ("ci_95_low","ci_95_high","observed_macro_f1_difference")))*1.1
    px=lambda v:215+740*(v+lim)/(2*lim)
    g.line(px(0),62,px(0),965,"#888",1.5)
    for i,r in enumerate(boot):
        y=78+31*i
        g.text(199,y+4,SHORT[r["model_a"]]+" vs "+SHORT[r["model_b"]],anchor="end",size=11)
        g.line(px(r["ci_95_low"]),y,px(r["ci_95_high"]),y,COLORS[0],2)
        g.rect(px(r["observed_macro_f1_difference"])-3,y-3,6,6,COLORS[1])
    for tick in np.linspace(-lim,lim,5):
        g.text(px(tick),992,f"{tick:.3f}",size=11)
    g.text(585,1015,"A minus B; 2000 shared row resamples",size=12)
    g.save(out/"bootstrap_intervals.svg")
    g=SVG(900,440,"Approved multi-criteria weighted rank score")
    for i,r in enumerate(ranked):
        y=66+42*i;g.text(130,y+16,SHORT[r["model"]],anchor="end")
        g.rect(145,y,650,24,"#ededed");g.rect(145,y,650*r["score"],24,COLORS[0])
        g.text(810,y+16,f'{r["score"]:.4f}',anchor="start",size=12)
    g.text(470,425,"Weights 10:7:3:2:1; eight candidates including dummy",size=11)
    g.save(out/"selection_scores.svg")


def verify_output(out):
    m=json.loads((out/"manifest.json").read_text())
    require(set(m["files"])==EXPECTED and {p.name for p in out.iterdir()}==EXPECTED|{"manifest.json"},"Artifact scope")
    require(m["new_fits"]==0 and m["cumulative_completed"]==10869 and m["models_reused"]==8
            and m["scenarios"]==294 and m["model_scenario_evaluations"]==2352 and m["bootstrap_resamples"]==2000
            and m["bootstrap_pairs"]==28 and m["sensitivity_scenarios"]==11 and m["test_access"]==SCOPE,"Manifest scope")
    require(all(sha(out/n)==h for n,h in m["files"].items()),"Artifact hashes")
    for n,count in (("cv_comparison.csv",8),("corruption_audit.csv",294),("robustness_metrics.csv",2352),
                    ("robustness_summary.csv",8),("bootstrap_pairs.csv",28),("cost_timing.csv",80),
                    ("selection_scores.csv",8),("sensitivity.csv",88)):
        require(len(list(csv.DictReader((out/n).read_text().splitlines())))==count,"CSV count "+n)
    require(all(ET.parse(out/n).getroot().tag=="{http://www.w3.org/2000/svg}svg" for n in EXPECTED if n.endswith(".svg")),"Invalid SVG")
    p=json.loads((out/"selection_protocol.json").read_text())
    require(p["winner_by_approved_rule"]==m["winner_by_approved_rule"] and p["final_test_authorized"] is False,"Selection freeze mismatch")


def run(out):
    started=time.perf_counter()
    require(not out.exists(),"Output exists")
    q2=read_json(Q2+"manifest.json");q3=read_json(Q3+"manifest.json");q4=read_json(Q4+"manifest.json")
    paths,hashes=ledgers(q2,q3)
    require(q2["test_access"]==q3["test_access"]==q4["test_access"]==SCOPE
            and q4["ledger_sha256"]==hashes,"Historical scope mismatch")
    X,y,ids,prov=load_train("qsar");X=np.asarray(X,dtype=float);y=np.asarray(y,dtype=str)
    features=list(prov["features"]);V,v,vids,vhash=load_validation(ids,features)
    require(X.shape==(736,41) and V.shape==(158,41) and len(set(features))==41
            and prov["train_sha256"]==q2["train_sha256"] and prov["manifest_sha256"]==q2["split_manifest_sha256"]
            and vhash==q2["validation_sha256"] and digest(vids.tolist())==q2["validation_ids_sha256"],"Partition identity")
    schema=read_csv("results/audit/qsar_features.csv")
    require([r["feature"] for r in schema]==features and {r["dtype"] for r in schema}=={"float64","int64"},"Feature schema")
    is_float=np.array([r["dtype"]=="float64" for r in schema])
    require(is_float.sum()==17,"Float feature scope")
    scenarios=scenario_catalog()
    cfg=read_json(Q2+"candidate_configs.json")
    selected=read_json("results/cv/non_mlp_selected_candidates.json")["selected"]
    prior={r["model"]:r for r in read_csv(Q2+"validation_metrics.csv")}
    cvsum={(r["model"],r["partition"],r["metric"]):r for r in read_csv(Q2+"cv_summary.csv")}
    foldrows=read_csv(Q2+"cv_fold_metrics.csv")
    stat=read_json("configs/statistical_comparison_plan.json")["student_approved"]
    rank=read_json("configs/rank_scoring_proposal.json")["student_approved"]
    require(stat["bootstrap"]["n_resamples"]==B and stat["bootstrap"]["comparisons"]==28
            and stat["bootstrap"]["seed"]==SEED and stat["bootstrap"]["method"]=="percentile"
            and stat["weights"]["exact_integer_ratio"]==list(WEIGHTS)==rank["criteria_weights_ratio"]
            and rank["sensitivity"]["scenarios"]==11 and rank["sensitivity"]["relative_change"]==.2
            and rank["cost_training_weight"]==rank["cost_inference_weight"]==.5,"Approved protocol mismatch")
    private=Q2_LOCAL/"predictions_private.npz"
    require(sha(private)==q2["private_prediction_sha256"],"Prediction cache hash")
    models={};predictions={};cache={};cv=[];chosen=[];timings=[];cost=[];rob=[];audits=[]
    ctx=corruption_context(X,V,is_float)
    with np.load(private,allow_pickle=False) as original,threadpool_limits(limits=4):
        require(np.array_equal(original["validation_ids"],vids) and np.array_equal(original["validation_actual"],v)
                and list(original["models"])==list(NAMES),"Private prediction identities")
        for m in NAMES:
            sel=selected[m];entry=q2["local_model_cache"][m];config=next(c for c in cfg["models"] if c["name"]==m)
            require(entry["candidate_id"]==sel["candidate_id"]==prior[m]["candidate_id"]==config["candidate_id"]
                    and config["candidate"]==sel["candidate"],"Candidate identity "+m)
            chosen.append(config)
            path=Q2_LOCAL/"models"/(m+".joblib")
            require(sha(path)==entry["pipeline_sha256"],"Pipeline hash "+m)
            if m in q4["local_pipeline_sha256"]:
                require(q4["local_pipeline_sha256"][m]==entry["pipeline_sha256"],"Q4 pipeline mismatch")
            models[m]=joblib.load(path)
            p,score=predict(models[m],V);k=NAMES.index(m)
            require(np.array_equal(p,original["validation_pred"][k])
                    and np.allclose(score,original["validation_score"][k],rtol=1e-12,atol=1e-12),"Replay mismatch "+m)
            observed=flat(metrics(v,p,score));predictions[m]=p
            require(all(np.isclose(observed[k],float(prior[m][k]),rtol=1e-10,atol=1e-12) for k in observed),"Q2 metrics mismatch")
            require(np.isclose(class_metrics(v,p)["macro_f1"],observed["macro_f1"],atol=1e-12),"Macro F1 mismatch")
            fr=[r for r in foldrows if r["model"]==m and r["partition"]=="cv"]
            require(len(fr)==10 and {int(r["fold"]) for r in fr}==set(range(10))
                    and all(r["candidate_id"]==sel["candidate_id"] for r in fr),"CV fold identity")
            times=[float(r["fit_seconds"]) for r in fr]
            med=float(np.median(times))
            require(np.isclose(med,sel["fit_seconds_median"],rtol=1e-10,atol=1e-12),"CV fit median mismatch "+m)
            a=cvsum[m,"cv","accuracy"];f=cvsum[m,"cv","macro_f1"]
            require(np.isclose(float(a["mean"]),sel["mean"],atol=1e-12) and int(a["folds"])==int(f["folds"])==10,"CV summary")
            cv.append(dict(model=m,candidate_id=sel["candidate_id"],cv_accuracy_mean=float(a["mean"]),
                           cv_accuracy_sd=float(a["sd"]),cv_macro_f1_mean=float(f["mean"]),cv_macro_f1_sd=float(f["sd"]),
                           validation_accuracy=observed["accuracy"],validation_macro_f1=observed["macro_f1"],
                           cv_fit_seconds_median=med,folds=10))
            cache[m]=entry["pipeline_sha256"]
        print("Q5_CACHE_REPLAY_PASS",flush=True)
        # Warmed by replay. Ten interleaved timed predict calls, not predict_proba.
        by_model={m:[] for m in NAMES}
        for rep in range(10):
            for m in NAMES:
                begin=time.perf_counter();p=models[m].predict(V);dt=time.perf_counter()-begin
                require(np.array_equal(p,predictions[m]),"Timing replay mismatch")
                by_model[m].append(dt)
                timings.append(dict(model=m,repetition=rep+1,rows=158,seconds=dt))
        for r in cv:
            m=r["model"];cost.append(dict(model=m,cv_fit_seconds_median=r["cv_fit_seconds_median"],
                                         inference_seconds_median_10=float(np.median(by_model[m]))))
        clean={r["model"]:r["validation_macro_f1"] for r in cv}
        require(all(x>0 for x in clean.values()),"Undefined relative robustness")
        for i,s in enumerate(scenarios):
            z,audit=corrupt(V,ctx,*(s[k] for k in KEYS))
            if i==0:require(np.array_equal(z,V),"Clean input changed")
            audits.append(dict(**s,**audit))
            for m in NAMES:
                p=np.asarray(models[m].predict(z),dtype=str)
                if i==0:require(np.array_equal(p,predictions[m]),"Clean robustness replay")
                score=class_metrics(v,p)
                rob.append(dict(model=m,**s,**score,relative_retention_pct=100*score["macro_f1"]/clean[m]))
            if i%25==0 or i==293:print(f"Q5_SCENARIOS {i+1}/294",flush=True)
    summary=robustness_summary(rob)
    boot,boot_digest=paired_bootstrap(v,predictions)
    ranked,sensitivity,winner=selection(cv,summary,cost,rank["rubric"])
    require([sha(p) for p in paths]==hashes and all(sha(Q2_LOCAL/"models"/(m+".joblib"))==cache[m] for m in NAMES)
            and sha(private)==q2["private_prediction_sha256"],"Frozen artifacts changed")
    out.mkdir(parents=True)
    for n,rr in (("cv_comparison.csv",cv),("corruption_audit.csv",audits),("robustness_metrics.csv",rob),
                 ("robustness_summary.csv",summary),("bootstrap_pairs.csv",boot),("cost_timing.csv",timings),
                 ("selection_scores.csv",ranked),("sensitivity.csv",sensitivity)):
        write_csv(out/n,rr)
    plots(out,rob,boot,ranked)
    stability=sum(r["rank"]==1 and r["winner"]==winner for r in sensitivity)
    save_json(out/"selection_protocol.json",dict(source_evidence_commit=FREEZE,models=chosen,
              local_pipeline_sha256=cache,criteria=CRITERIA,weights_ratio=WEIGHTS,rank_ties="average",
              score_ties="CV accuracy, relative robustness, canonical model key",rubric=rank["rubric"],
              cost=cost,thread_limit=4,robustness=dict(seed=SEED,training_sd_ddof=1,
              mask_count_rounding="nearest integer, half up",mode_tie="smallest value",
              mask_policy="nested common cell permutations; fixed noise deviates and signed outlier mask across severities and models",
              range_policy="leave and log against training min/max; synthetic perturbation not verified physical uncertainty",
              score="equal mean single/pair/triple retention, equal subfamily weights, uncapped"),
              bootstrap=dict(seed=SEED,resamples=B,index_digest=boot_digest,sampling_unit="validation row",
                             interval="95% percentile pointwise, not multiplicity adjusted"),
              winner_by_approved_rule=winner,winner_stability_count=stability,sensitivity_scenarios=11,
              final_test_authorized=False,final_test_policy="separate explicit freeze and authorization; no test-driven tuning"))
    manifest=dict(source_commit=git("rev-parse","HEAD").decode().strip(),frozen_evidence_commit=FREEZE,
                  new_fits=0,cumulative_completed=10869,models_reused=8,train_rows=736,validation_rows=158,
                  scenarios=294,model_scenario_evaluations=2352,validation_prediction_rows=371616,
                  bootstrap_resamples=B,bootstrap_pairs=28,bootstrap_pair_differences=56000,
                  sensitivity_scenarios=11,winner_by_approved_rule=winner,winner_stability_count=stability,
                  candidate_selection_changed=False,test_access=SCOPE,ledger_sha256=hashes,
                  elapsed_seconds=time.perf_counter()-started,files={p.name:sha(p) for p in sorted(out.iterdir())})
    save_json(out/"manifest.json",manifest);verify_output(out)
    print("Q5_RULE_WINNER "+winner,flush=True)
    print(PASS,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--authorize-q5",action="store_true")
    p.add_argument("--verify-only",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();out=a.output.resolve()
    require(out.name=="publish" and out.parent.parent==(ROOT/"scratch").resolve(),"Invalid output path")
    if a.verify_only:
        verify_output(out);return
    require(a.authorize_q5,"Explicit authorization required")
    with (WORK/"controller.lock").open("a+b") as ctl:
        fcntl.flock(ctl.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (WORK/"workers.lock").open("a+b") as guard:
            fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(out)


if __name__=="__main__":
    main()
