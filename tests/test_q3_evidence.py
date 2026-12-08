"""Synthetic Q3 tests; never access real train, validation or test files."""
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge, Lasso
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_q3_evidence import audit,audit_plots,coefficient_stats,density_plot,residual_cases,curve_plot

def synthetic():
    rng=np.random.default_rng(42)
    X=rng.normal(size=(100,4))
    y=450+2*X[:,0]+X[:,1]**2
    return X,y

def test_audit_histogram_counts_and_correlation():
    X,y=synthetic()
    stats,hist,corr=audit(X,y)
    assert len(stats)==5 and len(hist)==150 and len(corr)==25
    assert all(sum(r["count"] for r in hist if r["variable"]==s["variable"])==100 for s in stats)
    assert all(np.isclose(r["pearson_r"],1) for r in corr if r["variable_a"]==r["variable_b"])

def test_q3_svg_and_constant_dummy(tmp_path):
    X,y=synthetic()
    audit_plots(tmp_path,*audit(X,y))
    p=np.repeat(np.median(y),len(y))
    density_plot(tmp_path,"dummy",y,p,True)
    density_plot(tmp_path,"dummy",y,p,False)
    rows=[{"alpha":.01,"a":4.,"b":5.},{"alpha":1.,"a":3.,"b":4.}]
    curve_plot(tmp_path,"curve.svg","Test",rows,"alpha",[("A",rows,"a","#336699"),("B",rows,"b","#994411")],"alpha","RMSE",True)
    files=list(tmp_path.glob("*.svg"))
    assert len(files)==6
    assert all(ET.parse(p).getroot().tag=="{http://www.w3.org/2000/svg}svg" for p in files)

def test_coefficients_common_polynomial_basis():
    X,y=synthetic()
    for estimator in (Ridge(alpha=1),Lasso(alpha=.1,max_iter=5000)):
        model=Pipeline([("scale",StandardScaler()),("poly",PolynomialFeatures(degree=2,include_bias=False)),
           ("expanded_scale",StandardScaler()),("model",estimator)]).fit(X,y)
        row,terms=coefficient_stats(model,"model",estimator.alpha,"id","synthetic")
        assert row["terms"]==len(terms)==14
        assert np.isclose(row["l2_norm"],np.linalg.norm(model.named_steps["model"].coef_))
        assert row["exact_zero_count"]<=row["near_zero_count_abs_le_1e_8"]

def test_unique_largest_residuals_and_train_only_z():
    X,y=synthetic()
    V=X[:12].copy(); v=y[:12].copy()
    V[11,0]=X[:,0].mean()+8*X[:,0].std()
    vp=np.tile(v,(10,1))+np.arange(12)
    ids,rows,context=residual_cases(X,V,v,vp)
    assert ids.tolist()==list(range(11,1,-1))
    assert len(rows)==10 and len(context)==40
    assert rows[0]["signed_residual_MW"]==11
    assert rows[0]["snapshot_prediction_sd_MW"]==0
    assert context[0]["training_z"]==8 and context[0]["outside_training_minmax"]
