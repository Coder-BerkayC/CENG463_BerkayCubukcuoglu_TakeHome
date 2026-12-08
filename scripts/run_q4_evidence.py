"""Q4 evidence from immutable Q2 pipelines and historical CV. No real-data fit."""
import argparse
import csv
import fcntl
import io
import json
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import joblib
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.preprocessing import Normalizer
from threadpoolctl import threadpool_limits

from run_q2_evidence import ROOT, WORK, LOCAL as Q2_LOCAL, load_train, load_validation, predict, flat
from run_mlp_lbfgs_smoothmax_full import pinned, sha, git, require, digest, write_csv
from cv_engine import metrics
from q2_svg import SVG, COLORS

FREEZE = "d1854058738016f562593300c7771b384772dfaa"
Q2_REL = "results/q2/classification_evidence/"
Q3_REL = "results/q3/regression_evidence/"
MODELS = ("logistic_regression", "decision_tree", "random_forest", "adaboost", "gradient_boosting")
TREES = MODELS[1:]
AXES = {
    "decision_tree": ("criterion", "max_depth", "min_samples_leaf", "min_samples_split"),
    "random_forest": ("n_estimators", "max_depth", "max_features"),
    "adaboost": ("n_estimators", "learning_rate"),
    "gradient_boosting": ("n_estimators", "learning_rate", "max_depth"),
}
BASE_COUNTS = dict(zip(TREES, (96,48,24,48)))
REPEATS = 10
SEED = 42
PASS = "Q4_EVIDENCE_PASS; 0 NEW FITS; 10869 CUMULATIVE; NO TEST ACCESS"
EXPECTED = {
    "historical_candidates.csv", "controlled_complexity.csv", "refinement_paths.csv",
    "decision_tree_complexity.svg", "random_forest_complexity.svg", "adaboost_complexity.svg",
    "gradient_boosting_complexity.svg", "decision_tree_small.svg", "decision_paths.csv",
    "model_comparison.csv", "feature_importance.csv", "feature_importance_top.svg",
    "candidate_configs.json", "tree_mdi_comparison.svg",
}


def read_json(rel):
    return json.loads(pinned(FREEZE,rel))


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n",encoding="utf-8")


def canonical_params(p):
    return json.dumps(p, sort_keys=True, separators=(",",":"), allow_nan=False)


def historical_candidates():
    records=[]
    baseline=list(csv.DictReader(io.StringIO(pinned(FREEZE,"results/cv/candidate_fit_diagnostics.csv").decode())))
    for r in baseline:
        if r["family"] not in TREES:
            continue
        records.append(dict(model=r["family"],phase="baseline",candidate_id=r["candidate_id"],
                            scaler=r["scaler"],params=canonical_params(json.loads(r["params"])),
                            train_accuracy=float(r["train_mean"]),cv_accuracy=float(r["cv_mean"]),
                            cv_sd=float(r["cv_sd"]),gap=float(r["generalization_gap"]),
                            baseline_rank=int(r["rank"])))
    require({m:sum(r["model"]==m for r in records) for m in TREES}==BASE_COUNTS,"Baseline grid coverage")
    for phase,rel,key in (
        ("round1","results/cv/refinement_round1_comparison.json","refinement_candidates"),
        ("round2","results/cv/refinement_round2_comparison.json","round2_candidates")):
        for r in read_json(rel)[key]:
            c=r["candidate"];m=c["model"]
            if m not in TREES:
                continue
            records.append(dict(model=m,phase=phase,candidate_id=r["candidate_id"],scaler=c["scaler"],
                                params=canonical_params(c["params"]),
                                train_accuracy=float(r["train_scalar_metrics"]["accuracy"]["mean"]),
                                cv_accuracy=float(r["mean"]),cv_sd=float(r["sd"]),
                                gap=float(r["generalization_gap"]),baseline_rank=""))
    require(len({r["candidate_id"] for r in records})==len(records),"Duplicate historical candidate")
    return records


def controlled_rows(records):
    """One-factor comparisons around each historical baseline CV winner; no new selection."""
    result=[]
    for m,axes in AXES.items():
        pool=[r for r in records if r["model"]==m and r["phase"]=="baseline"]
        anchors=[r for r in pool if r["baseline_rank"]==1]
        require(len(anchors)==1,"Missing baseline anchor "+m)
        anchor=anchors[0];ap=json.loads(anchor["params"])
        for axis in axes:
            require(axis in ap,"Missing axis "+axis)
            other={k:v for k,v in ap.items() if k!=axis}
            matched=[]
            for r in pool:
                p=json.loads(r["params"])
                if r["scaler"]==anchor["scaler"] and axis in p and {k:v for k,v in p.items() if k!=axis}==other:
                    matched.append((p[axis],r))
            require(len(matched)>=2 and len({json.dumps(v) for v,_ in matched})==len(matched),
                    "Incomplete matched grid "+m+" "+axis)
            def order(item):
                v=item[0]
                return (2,0) if v is None else (0,float(v)) if isinstance(v,(int,float)) else (1,str(v))
            for v,r in sorted(matched,key=order):
                result.append(dict(model=m,axis=axis,value="None" if v is None else str(v),
                                   anchor_candidate_id=anchor["candidate_id"],**{k:r[k] for k in
                                   ("candidate_id","scaler","params","train_accuracy","cv_accuracy","cv_sd","gap")}))
    return result


def refinement_paths():
    report=read_json("results/cv/refinement_round2_comparison.json")
    rows=[]
    for p in report["paths"]:
        if p["family"] not in TREES:
            continue
        for i,s in enumerate(p["steps"],1):
            rows.append(dict(model=p["family"],axis=p["axis"],step=i,recipe=s["recipe"],
                             candidate_id=s["candidate_id"],baseline_id=p["baseline_id"],
                             train_accuracy=s["train"],cv_accuracy=s["cv"],gap=s["gap"],
                             status=s["reason"],executed=True))
        for i,s in enumerate(p["skipped"],len(p["steps"])+1):
            rows.append(dict(model=p["family"],axis=p["axis"],step=i,recipe=s,
                             candidate_id="",baseline_id=p["baseline_id"],train_accuracy="",
                             cv_accuracy="",gap="",status="NOT_RUN_STOP_RULE",executed=False))
    return rows


def complexity_plots(out,rows):
    for m,axes in AXES.items():
        panel=320; left=65; top=100; width=245; height=260
        g=SVG(left+len(axes)*panel,440,m.replace("_"," ").title()+" | matched baseline CV comparisons")
        for j,axis in enumerate(axes):
            rr=[r for r in rows if r["model"]==m and r["axis"]==axis]
            require(len(rr)>=2,"Missing complexity settings")
            x0=left+j*panel
            py=lambda v:top+height*(1-v/1.05)
            xs=np.linspace(x0+35,x0+width-35,len(rr))
            for tick in np.linspace(0,1,6):
                g.line(x0,py(tick),x0+width,py(tick),"#e5e5e5")
                if j==0:g.text(x0-8,py(tick)+4,f"{tick:.1f}",anchor="end",size=11)
            g.line(x0,top,x0,top+height,"#555")
            g.line(x0,top+height,x0+width,top+height,"#555")
            for field,color,offset in (("train_accuracy",COLORS[0],-5),("cv_accuracy",COLORS[1],5)):
                pts=[(float(x+offset),py(r[field])) for x,r in zip(xs,rr)]
                g.polyline(pts,color)
                for (x,y),r in zip(pts,rr):
                    if field=="cv_accuracy":
                        lo=py(max(0,r[field]-r["cv_sd"]))
                        hi=py(min(1.05,r[field]+r["cv_sd"]))
                        g.line(x,hi,x,lo,color,1.3)
                        g.line(x-4,hi,x+4,hi,color)
                        g.line(x-4,lo,x+4,lo,color)
                    g.rect(x-3,y-3,6,6,color)
            for x,r in zip(xs,rr):
                g.text(x,top+height+21,r["value"],size=11)
            g.text(x0+width/2,top+height+43,axis.replace("_"," "),size=12)
        g.text(left,62,"Fold train",anchor="start",color=COLORS[0])
        g.text(left+135,62,"CV ± fold SD",anchor="start",color=COLORS[1])
        g.text((left+len(axes)*panel)/2,429,"Other parameters and scaler fixed to historical baseline CV winner.",size=11)
        g.save(out/(m+"_complexity.svg"))


def small_tree_plot(out,est,features):
    """Show actual first three levels of the frozen tree, never fit a small surrogate."""
    t=est.tree_; g=SVG(1300,560,"Selected Decision Tree | first three levels")
    nodes=[]
    def visit(node,depth,slot,parent=None,is_left=None):
        x=650 if depth==0 else (slot+.5)*1300/(2**depth)
        y=100+depth*170
        nodes.append((node,depth,x,y,parent,is_left))
        if depth<2 and t.children_left[node]>=0:
            visit(int(t.children_left[node]),depth+1,slot*2,(x,y),True)
            visit(int(t.children_right[node]),depth+1,slot*2+1,(x,y),False)
    visit(0,0,0)
    for node,depth,x,y,parent,is_left in nodes:
        if parent:
            px,py=parent
            g.line(px,py+54,x,y-54,"#777",1.5)
            g.text((px+x)/2,(py+y)/2-5,"True" if is_left else "False",size=11)
    for node,depth,x,y,_,_ in nodes:
        leaf=t.children_left[node]<0
        label=str(est.classes_[int(np.argmax(t.value[node].reshape(-1)))])
        g.rect(x-145,y-54,290,108,"#e7eef5" if label=="NRB" else "#e2f1e9","#9aabb8")
        g.text(x,y-32,f"Node {node} | class {label}",size=12)
        g.text(x,y-11,"Leaf" if leaf else f"{features[t.feature[node]]} <= {t.threshold[node]:.9g}",size=12)
        g.text(x,y+10,f"n = {t.n_node_samples[node]} | {est.criterion} = {t.impurity[node]:.4f}",size=11)
        if depth==2 and not leaf:g.text(x,y+32,"Further branches omitted",size=11)
    g.text(650,548,"Thresholds are in row L2 normalized feature space. Full paths in decision_paths.csv.",size=12)
    g.save(out/"decision_tree_small.svg")


def tree_paths(est,X,y,V,v,features):
    """Three distinct full root-to-leaf paths of highest validation support, not best accuracy."""
    tree=est.tree_
    parents={}
    for node in range(tree.node_count):
        for child,is_left in ((tree.children_left[node],True),(tree.children_right[node],False)):
            if child>=0:
                parents[int(child)]=(node,is_left)
    leaves=np.asarray(est.apply(V))
    train_leaves=np.asarray(est.apply(X))
    p=est.predict(V)
    unique,counts=np.unique(leaves,return_counts=True)
    chosen=sorted(zip(unique,counts),key=lambda z:(-int(z[1]),int(z[0])))[:3]
    require(len(chosen)==3,"Fewer than three validation-supported decision paths")
    rows=[]
    for i,(leaf,n) in enumerate(chosen,1):
        nodes=[];k=int(leaf)
        while k in parents:
            node,left=parents[k]
            nodes.append((node,left,k));k=node
        nodes.reverse()
        require(k==0 and nodes,"Invalid root-to-leaf chain")
        mask=leaves==leaf;tm=train_leaves==leaf
        label=str(p[mask][0])
        require(np.all(p[mask]==label),"Inconsistent leaf predictions")
        rule=" AND ".join(f"{features[tree.feature[node]]} {'<=' if left else '>'} {tree.threshold[node]:.12g}"
                          for node,left,_ in nodes)
        rows.append(dict(path_id=f"P{i:02d}",leaf_node=int(leaf),depth=len(nodes),rules=rule,
                         feature_space="row_L2_normalized",predicted_class=label,
                         train_support=int(tm.sum()),train_NRB=int(np.sum(y[tm]=="NRB")),train_RB=int(np.sum(y[tm]=="RB")),
                         validation_support=int(n),validation_NRB=int(np.sum(v[mask]=="NRB")),
                         validation_RB=int(np.sum(v[mask]=="RB")),validation_correct=int(np.sum(v[mask]==p[mask])),
                         validation_accuracy=float(np.mean(v[mask]==p[mask]))))
    return rows


def macro_f1_scorer(estimator, X, y):
    """Direct callable avoids sklearn make_scorer default binary pos_label=1."""
    return float(f1_score(y, estimator.predict(X), labels=["NRB","RB"],
                          average="macro", zero_division=0))


def importance_rows(model, name, V, v, features, transformed=None, repeats=REPEATS):
    """Raw pipeline importance and, for trees, matching normalized-space permutation vs MDI."""
    scorer=macro_f1_scorer
    raw=permutation_importance(model,V,v,scoring=scorer,n_repeats=repeats,random_state=SEED,n_jobs=1)
    est=model.named_steps["model"]
    mdi=None;norm=None
    if transformed is not None:
        mdi=np.asarray(est.feature_importances_,dtype=float)
        require(mdi.shape==(len(features),) and np.isfinite(mdi).all(),"Invalid MDI")
        norm=permutation_importance(est,transformed,v,scoring=scorer,n_repeats=repeats,random_state=SEED,n_jobs=1)
    rows=[]
    for i,f in enumerate(features):
        rows.append(dict(model=name,feature=f,mdi_normalized="" if mdi is None else float(mdi[i]),
                         raw_permutation_mean=float(raw.importances_mean[i]),
                         raw_permutation_sd=float(raw.importances_std[i]),
                         normalized_permutation_mean="" if norm is None else float(norm.importances_mean[i]),
                         normalized_permutation_sd="" if norm is None else float(norm.importances_std[i]),
                         repeats=repeats,seed=SEED,score="macro_f1_drop"))
    return rows


def bar_panel(g,x,y,w,rows,series,caption):
    """Independent signed scale per panel, with a visible zero and optional SD whiskers."""
    label_width=155; start=x+label_width; span=w-label_width-28
    values=[float(r[k]) for r in rows for k,_,_,_ in series]
    limits=[0.0]+values
    for r in rows:
        for k,sd,_,_ in series:
            if sd:
                limits.extend([float(r[k])-float(r[sd]),float(r[k])+float(r[sd])])
    lo=min(limits);hi=max(limits)
    if hi<=lo:hi=lo+1.0
    margin=(hi-lo)*.05
    lo-=margin;hi+=margin
    px=lambda v:start+span*(v-lo)/(hi-lo)
    g.text(x+w/2,y,caption,size=14)
    row_h=29 if len(series)==1 else 34
    for i,r in enumerate(rows):
        yy=y+32+i*row_h
        g.text(start-8,yy+4,r["feature"],anchor="end",size=11)
        for j,(key,sd,color,label) in enumerate(series):
            v=float(r[key]); h=11 if len(series)>1 else 17
            by=yy-h/2+(j-(len(series)-1)/2)*(h+2)
            a,b=sorted((px(0),px(v)))
            g.rect(a,by,max(0,b-a),h,color)
            if sd:
                dev=float(r[sd]);a,b=px(v-dev),px(v+dev);mid=by+h/2
                g.line(a,mid,b,mid,"#555",1)
                g.line(a,mid-3,a,mid+3,"#555");g.line(b,mid-3,b,mid+3,"#555")
    bottom=y+32+len(rows)*row_h-10
    g.line(px(0),y+18,px(0),bottom,"#777")
    for v in (lo,0,hi):
        if v==lo or v==hi or lo<0<hi:
            g.text(px(v),bottom+18,f"{v:.3g}",size=10)
    for j,(_,_,color,label) in enumerate(series):
        g.text(x+12+j*(w/len(series)),bottom+37,label,anchor="start",size=10,color=color)


def importance_plot(out,rows):
    g=SVG(1050,1840,"Top 8 raw-feature permutation scores per fixed model")
    for i,m in enumerate(MODELS):
        rr=sorted((r for r in rows if r["model"]==m),key=lambda r:(-r["raw_permutation_mean"],r["feature"]))[:8]
        series=[("raw_permutation_mean","raw_permutation_sd",COLORS[0],"Raw input permutation ± SD")]
        if m in TREES:
            series.append(("normalized_permutation_mean","normalized_permutation_sd",COLORS[1],"Normalized-space permutation ± SD"))
        bar_panel(g,30,70+i*350,990,rr,series,m.replace("_"," ").title()+" | validation Macro F1 decrease")
    g.save(out/"feature_importance_top.svg")


def mdi_plot(out,rows):
    g=SVG(1440,1690,"Feature importance cross-check | distinct scales")
    for i,m in enumerate(TREES):
        pool=[r for r in rows if r["model"]==m]
        a=sorted(pool,key=lambda r:(-r["mdi_normalized"],r["feature"]))[:5]
        b=sorted(pool,key=lambda r:(-r["normalized_permutation_mean"],r["feature"]))[:5]
        names={r["feature"] for r in a+b}
        rr=sorted((r for r in pool if r["feature"] in names),key=lambda r:(-r["mdi_normalized"],r["feature"]))
        y=75+i*400
        bar_panel(g,15,y,690,rr,[("mdi_normalized",None,COLORS[0],"Built-in normalized importance")],
                  m.replace("_"," ").title()+" | impurity importance")
        bar_panel(g,735,y,690,rr,[("normalized_permutation_mean","normalized_permutation_sd",COLORS[1],"Macro F1 decrease ± SD")],
                  "Normalized-space permutation")
    g.save(out/"tree_mdi_comparison.svg")


def ledgers(q2,q3):
    paths=[WORK/"ledger.json",WORK/"mlp_lbfgs_smoothmax_full/continuation_ledger.json",
           WORK/"q1_leakage/ledger.json",Q2_LOCAL/"ledger.json",WORK/"q3_evidence/ledger.json"]
    expected=q3["historical_ledger_hashes"]+[q3["q3_ledger_sha256"]]
    require(expected==q2["historical_ledger_hashes"]+[q2["q2_ledger_sha256"],q3["q3_ledger_sha256"]],
            "Prior ledger manifests disagree")
    require(q3["cumulative_completed"]==10869 and [sha(p) for p in paths]==expected,
            "Historical fit accounting mismatch")
    return paths,expected


def verify_output(out):
    m=json.loads((out/"manifest.json").read_text())
    require(set(m["files"])==EXPECTED and {p.name for p in out.iterdir()}==EXPECTED|{"manifest.json"},"Artifact scope mismatch")
    require(m["new_fits"]==0 and m["cumulative_completed"]==10869 and m["models_reused"]==5
            and m["train_rows"]==736 and m["validation_rows"]==158 and m["decision_paths"]==3
            and m["permutation_repeats"]==REPEATS and m["candidate_selection_changed"] is False
            and m["test_access"]=="NONE_QSAR_LOCKED_CCPP_CONSUMED","Manifest scope mismatch")
    require(all(sha(out/n)==h for n,h in m["files"].items()),"Artifact hash mismatch")
    require(all(ET.parse(out/n).getroot().tag=="{http://www.w3.org/2000/svg}svg"
                for n in EXPECTED if n.endswith(".svg")),"SVG invalid")
    for n,count in (("model_comparison.csv",5),("decision_paths.csv",3),("feature_importance.csv",205)):
        require(len(list(csv.DictReader((out/n).read_text().splitlines())))==count,"CSV row count "+n)


def run(out):
    started=time.perf_counter()
    require(not out.exists(),"Output exists; no overwrite")
    q2=read_json(Q2_REL+"manifest.json");q3=read_json(Q3_REL+"manifest.json")
    require(q2["cumulative_completed"]==10860 and q2["test_access"]==q3["test_access"]=="NONE_QSAR_LOCKED_CCPP_CONSUMED",
            "Prior scope mismatch")
    paths,hashes=ledgers(q2,q3)
    X,y,ids,prov=load_train("qsar");X=np.asarray(X,dtype=float);y=np.asarray(y,dtype=str)
    features=list(prov["features"])
    V,v,vids,vhash=load_validation(ids,features)
    require(X.shape==(736,41) and V.shape==(158,41) and len(set(features))==41
            and prov["train_sha256"]==q2["train_sha256"] and prov["manifest_sha256"]==q2["split_manifest_sha256"]
            and vhash==q2["validation_sha256"] and digest(vids.tolist())==q2["validation_ids_sha256"],
            "Q2 partition identity mismatch")
    cfg=read_json(Q2_REL+"candidate_configs.json")
    selected=read_json("results/cv/non_mlp_selected_candidates.json")["selected"]
    val={r["model"]:r for r in csv.DictReader(io.StringIO(pinned(FREEZE,Q2_REL+"validation_metrics.csv").decode()))}
    private=Q2_LOCAL/"predictions_private.npz"
    require(sha(private)==q2["private_prediction_sha256"],"Prediction cache hash mismatch")
    out.mkdir(parents=True)
    historical=historical_candidates();controlled=controlled_rows(historical)
    refinements=refinement_paths()
    write_csv(out/"historical_candidates.csv",historical)
    write_csv(out/"controlled_complexity.csv",controlled)
    write_csv(out/"refinement_paths.csv",refinements)
    complexity_plots(out,controlled)
    comparison=[];importance=[];cache={};chosen=[]
    with np.load(private,allow_pickle=False) as original,threadpool_limits(limits=4):
        require(np.array_equal(original["validation_ids"],vids) and np.array_equal(original["validation_actual"],v),
                "Saved validation identities mismatch")
        for name in MODELS:
            print("REPLAY_AND_IMPORTANCE "+name,flush=True)
            entry=q2["local_model_cache"][name];sel=selected[name]
            config=next(c for c in cfg["models"] if c["name"]==name)
            require(entry["candidate_id"]==sel["candidate_id"]==val[name]["candidate_id"]==config["candidate_id"]
                    and config["candidate"]==sel["candidate"],"Candidate mismatch "+name)
            chosen.append(config)
            path=Q2_LOCAL/"models"/(name+".joblib")
            require(sha(path)==entry["pipeline_sha256"],"Pipeline hash mismatch "+name)
            model=joblib.load(path)
            pred,score=predict(model,V);k=list(original["models"]).index(name)
            require(np.array_equal(pred,original["validation_pred"][k])
                    and np.allclose(score,original["validation_score"][k],rtol=1e-12,atol=1e-12),
                    "Validation replay mismatch "+name)
            observed=flat(metrics(v,pred,score))
            require(all(np.isclose(observed[k],float(val[name][k]),rtol=1e-10,atol=1e-12)
                        for k in observed),"Published metrics mismatch "+name)
            comparison.append(dict(model=name,candidate_id=sel["candidate_id"],scaler=sel["candidate"]["scaler"],
                params=canonical_params(sel["candidate"]["params"]),
                fold_train_accuracy=sel["train_scalar_metrics"]["accuracy"]["mean"],
                cv_accuracy=sel["mean"],cv_accuracy_sd=sel["sd"],
                cv_macro_f1=sel["cv_scalar_metrics"]["macro_f1"]["mean"],
                validation_accuracy=observed["accuracy"],validation_macro_f1=observed["macro_f1"],
                fit_seconds=float(val[name]["fit_seconds"]),
                inference_seconds_median_5=float(val[name]["inference_seconds_median_5"]),
                inference_rows=158))
            z=None
            if name in TREES:
                require(list(model.named_steps)==["scale","model"] and isinstance(model.named_steps["scale"],Normalizer)
                        and model.named_steps["scale"].norm=="l2","Unexpected tree feature space")
                z=model[:-1].transform(V)
                require(z.shape==V.shape,"Transformed feature count mismatch")
                require(np.array_equal(model.named_steps["model"].predict(z),pred),"Transformed prediction mismatch")
            if name=="decision_tree":
                est=model.named_steps["model"];tx=model[:-1].transform(X)
                rows=tree_paths(est,tx,y,z,v,features)
                write_csv(out/"decision_paths.csv",rows)
                small_tree_plot(out,est,features)
            importance.extend(importance_rows(model,name,V,v,features,z))
            require(sha(path)==entry["pipeline_sha256"],"Pipeline modified")
            cache[name]=entry["pipeline_sha256"]
    write_csv(out/"model_comparison.csv",comparison)
    write_csv(out/"feature_importance.csv",importance)
    importance_plot(out,importance)
    mdi_plot(out,importance)
    save_json(out/"candidate_configs.json",{"models":chosen,"reference":"logistic_regression",
              "permutation":{"repeats":REPEATS,"seed":SEED,"scoring":"macro_f1","n_jobs":1,
              "raw":"permute original input column then predict with frozen pipeline",
              "normalized":"permute normalized column after row L2 transform; may break unit norm; compare MDI in same feature space",
              "caveat":"Raw vs normalized permutations answer different questions; neither is causal. SD uses sklearn population convention."},
              "tree":{"visualization_max_depth":2,"path_selection":"three distinct leaves with largest validation support; tie lower node id"},
              "curves":{"anchor":"historical baseline CV winner, vary one parameter at a time","fold_sd":"not confidence interval"}})
    require([sha(p) for p in paths]==hashes,"Fit ledger changed")
    manifest=dict(source_commit=git("rev-parse","HEAD").decode().strip(),frozen_evidence_commit=FREEZE,
                  new_fits=0,cumulative_completed=10869,models_reused=5,train_rows=736,validation_rows=158,
                  historical_candidates=len(historical),baseline_candidates=216,controlled_rows=len(controlled),
                  decision_paths=3,permutation_repeats=REPEATS,permutation_model_spaces=9,
                  permutation_scoring_calls=9*(1+41*REPEATS),
                  candidate_selection_changed=False,test_access="NONE_QSAR_LOCKED_CCPP_CONSUMED",
                  local_pipeline_sha256=cache,ledger_sha256=hashes,elapsed_seconds=time.perf_counter()-started,
                  files={p.name:sha(p) for p in sorted(out.iterdir())})
    save_json(out/"manifest.json",manifest);verify_output(out)
    print("Q4_COMPARISON "+json.dumps(comparison),flush=True)
    print(PASS,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--authorize-q4",action="store_true")
    p.add_argument("--verify-only",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();out=a.output.resolve()
    require(out.name=="publish" and out.parent.parent==(ROOT/"scratch").resolve(),"Invalid output path")
    if a.verify_only:
        verify_output(out);return
    require(a.authorize_q4,"Explicit authorization required")
    with (WORK/"controller.lock").open("a+b") as ctl:
        fcntl.flock(ctl.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (WORK/"workers.lock").open("a+b") as guard:
            fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(out)


if __name__=="__main__":
    main()
