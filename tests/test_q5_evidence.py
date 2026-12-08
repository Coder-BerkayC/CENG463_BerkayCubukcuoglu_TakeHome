"""Q5 synthetic-only regression tests; no real partition/model cache accessed."""
import sys
from pathlib import Path
from xml.etree import ElementTree as ET
import itertools
from fractions import Fraction

import numpy as np
from sklearn.metrics import f1_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_q5_evidence import NAMES,KEYS,corruption_context,corrupt,half_up,class_metrics,paired_bootstrap,rank_utility,robustness_summary,selection,plots


def test_corruption_shared_nested_integer_and_train_only():
    rng=np.random.default_rng(17)
    X=np.column_stack((rng.normal(size=(80,2)),rng.integers(0,4,size=80)))
    V=np.column_stack((rng.normal(size=(40,2)),rng.integers(0,4,size=40)))
    orig=V.copy();ctx=corruption_context(X,V,[True,True,False])
    clean,a=corrupt(V,ctx,0,0,0)
    assert np.array_equal(clean,V) and a["changed_cells"]==0
    z,a=corrupt(V,ctx,.1,0,3)
    assert np.array_equal(z[:,2],V[:,2]) and a["outlier_selected_cells"]==4
    assert np.array_equal(z,corrupt(V,corruption_context(X,V,[True,True,False]),.1,0,3)[0])
    low,b=corrupt(V,ctx,.1,10,3);high,c=corrupt(V,ctx,.1,30,3)
    assert b["missing_imputed_cells"]==12 and c["missing_imputed_cells"]==36
    idx=ctx["miss_order"][:12];r,j=np.unravel_index(idx,V.shape)
    assert np.array_equal(low[r,j],high[r,j]) and np.array_equal(high[r,j],ctx["fill"][j])
    assert np.array_equal(V,orig) and np.all(high[:,2]==np.rint(high[:,2]))
    assert half_up(2.5)==3


def test_macro_f1_and_paired_bootstrap():
    y=np.array(["NRB","RB","NRB","RB","NRB","RB"])
    p=np.array(["NRB","NRB","NRB","RB","RB","RB"])
    assert np.isclose(class_metrics(y,p)["macro_f1"],f1_score(y,p,labels=["NRB","RB"],average="macro"))
    assert class_metrics(np.array(["NRB"]),np.array(["NRB"]))["macro_f1"]==.5
    predictions={m:p.copy() for m in NAMES}
    rows,hash1=paired_bootstrap(y,predictions,resamples=100)
    assert len(rows)==28 and all(r["ci_95_low"]==r["ci_95_high"]==0 for r in rows)
    assert paired_bootstrap(y,predictions,resamples=100)[1]==hash1
    predictions[NAMES[0]]=y
    rows,_=paired_bootstrap(y,predictions,resamples=100)
    assert rows[0]["observed_macro_f1_difference"]>0
    assert rows[0]["ci_95_high"]>=rows[0]["ci_95_low"]


def test_exact_rank_and_sensitivity():
    assert rank_utility({"a":5,"b":5,"c":2})=={"a":Fraction(3,4),"b":Fraction(3,4),"c":Fraction(0)}
    cv=[dict(model=m,cv_accuracy_mean=.5+i*.05) for i,m in enumerate(NAMES)]
    rob=[dict(model=m,overall_relative_robustness_pct=50+i*5,clean_macro_f1=.7) for i,m in enumerate(NAMES)]
    cost=[dict(model=m,cv_fit_seconds_median=1,inference_seconds_median_10=1) for m in NAMES]
    rubric=[dict(model=m,interpretability=3,implementation_difficulty=2) for m in NAMES]
    rows,sens,winner=selection(cv,rob,cost,rubric)
    assert len(rows)==8 and len(sens)==88 and winner==NAMES[-1]
    assert all(abs(sum(v for k,v in r.items() if k.startswith("weight_"))-1)<1e-12 for r in sens)
    assert all(r["winner"]==winner for r in sens)


def test_approved_group_weighting_and_svg(tmp_path):
    rows=[]
    for m in NAMES:
        for i,key in enumerate(itertools.product([0,.01,.05,.1,.2,.5,1],[0,1,5,10,20,30,50],[0,1,2,3,5,10])):
            group="+".join(n for n,v in zip(("noise","missing","outlier"),key) if v) or "clean"
            n=sum(v>0 for v in key)
            f={0:.8,1:.8,2:.4,3:.2}[n]
            rows.append(dict(model=m,scenario_id=f"R{i}",group=group,interaction_order=n,
                             macro_f1=f,relative_retention_pct=100*f/.8,**dict(zip(KEYS,key))))
    summary=robustness_summary(rows)
    assert all(np.isclose(r["overall_relative_robustness_pct"],175/3) for r in summary)
    y=np.array(["NRB","RB","NRB","RB"])
    boot,_=paired_bootstrap(y,{m:y.copy() for m in NAMES},resamples=10)
    ranked=[dict(model=m,score=.5) for m in NAMES]
    plots(tmp_path,rows,boot,ranked)
    assert len(list(tmp_path.glob("*.svg")))==5
    assert all(ET.parse(p).getroot().tag=="{http://www.w3.org/2000/svg}svg" for p in tmp_path.glob("*.svg"))
