"""Synthetic Q4 tests only. No real dataset or saved pipeline accessed."""
import sys
from pathlib import Path
from xml.etree import ElementTree as ET
import json
import numpy as np
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_q4_evidence import AXES,MODELS,TREES,controlled_rows,tree_paths,importance_rows,complexity_plots,small_tree_plot,importance_plot,mdi_plot


def test_matched_complexity_never_mix_scalers_or_other_parameters(tmp_path):
    rows=[]
    for name,axes in AXES.items():
        params={a:1 for a in axes}
        for i,axis in enumerate(("anchor",)+axes):
            p=params.copy()
            if axis!="anchor":
                p[axis]=2
            rows.append(dict(model=name,phase="baseline",candidate_id=f"{name}-{i}",scaler="fixed",
                params=json.dumps(p),train_accuracy=.9,cv_accuracy=.8,cv_sd=.04,gap=.1,baseline_rank=i+1))
        wrong=dict(rows[-1],candidate_id=name+"-wrong",scaler="other")
        rows.append(wrong)
    result=controlled_rows(rows)
    assert len(result)==2*sum(len(x) for x in AXES.values())
    assert all(r["scaler"]=="fixed" for r in result)
    complexity_plots(tmp_path,result)
    assert len(list(tmp_path.glob("*.svg")))==4
    assert all(ET.parse(p).getroot().tag=="{http://www.w3.org/2000/svg}svg" for p in tmp_path.glob("*.svg"))


def test_paths_and_importance_are_inference_only():
    rng=np.random.default_rng(42)
    X=rng.normal(size=(180,4));y=np.where((X[:,0]>0)==(X[:,1]>0),"RB","NRB")
    model=Pipeline([("scale",Normalizer()),("model",DecisionTreeClassifier(max_depth=4,random_state=42))]).fit(X,y)
    V=X.copy();v=y.copy()
    z=model[:-1].transform(V)
    est=model.named_steps["model"]
    features=["a","b","c","d"]
    before=model.predict(V).copy()
    a=tree_paths(est,z,y,z,v,features)
    assert len(a)==3 and len({r["leaf_node"] for r in a})==3
    assert all(r["rules"] and r["validation_support"]>0 and r["train_support"]>0 for r in a)
    assert all(r["validation_NRB"]+r["validation_RB"]==r["validation_support"] for r in a)
    assert all(r["depth"]>=1 for r in a)
    r=importance_rows(model,"decision_tree",V,v,features,z,repeats=3)
    assert len(r)==4 and abs(sum(x["mdi_normalized"] for x in r)-1)<1e-10
    assert all(np.isfinite(x["raw_permutation_mean"]) and np.isfinite(x["normalized_permutation_mean"]) for x in r)
    assert np.array_equal(before,model.predict(V))

def test_dependency_free_tree_and_importance_svgs(tmp_path):
    rng=np.random.default_rng(17)
    X=rng.normal(size=(100,6));y=np.where(X[:,0]+X[:,1]>0,"RB","NRB")
    est=DecisionTreeClassifier(max_depth=3,random_state=42).fit(X,y)
    features=["f"+str(i) for i in range(6)]
    small_tree_plot(tmp_path,est,features)
    rows=[]
    for name in MODELS:
        for i,feature in enumerate(features):
            rows.append(dict(model=name,feature=feature,mdi_normalized=(i+1)/21 if name in TREES else "",
                raw_permutation_mean=(i-2)*.02,raw_permutation_sd=.01,
                normalized_permutation_mean=(i-3)*.03 if name in TREES else "",
                normalized_permutation_sd=.02 if name in TREES else ""))
    importance_plot(tmp_path,rows)
    mdi_plot(tmp_path,rows)
    files=list(tmp_path.glob("*.svg"))
    assert len(files)==3
    assert all(ET.parse(p).getroot().tag=="{http://www.w3.org/2000/svg}svg" for p in files)
    assert "Thresholds are in row L2 normalized feature space" in (tmp_path/"decision_tree_small.svg").read_text()
