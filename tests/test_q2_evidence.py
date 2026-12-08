"""Synthetic-only tests of Q2 controls, no real held-out data."""
import sys
from pathlib import Path
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_q2_evidence import ros_indices,fit_ros,predict,flat,error_context,curves,counts
from cv_engine import metrics

def synthetic():
    rng=np.random.default_rng(42)
    X=rng.normal(size=(30,4))
    y=np.array(["NRB"]*20+["RB"]*10)
    return X,y

def test_ros_preserves_original_rows_and_balances_deterministically():
    X,y=synthetic()
    idx=ros_indices(y)
    np.testing.assert_array_equal(idx,ros_indices(y))
    np.testing.assert_array_equal(idx[:len(y)],np.arange(len(y)))
    assert len(idx)==40 and counts(y[idx])=={"NRB":20,"RB":20}
    assert np.all(y[idx[len(y):]]=="RB")

def test_ros_scaler_fits_original_training_only():
    X,y=synthetic()
    pipe=Pipeline([("scale",StandardScaler()),("model",LogisticRegression(random_state=42))])
    pipe,idx=fit_ros(pipe,X,y)
    np.testing.assert_allclose(pipe.named_steps["scale"].mean_,X.mean(axis=0))
    np.testing.assert_allclose(pipe.named_steps["scale"].scale_,X.std(axis=0))
    assert pipe.named_steps["scale"].n_samples_seen_==30 and len(idx)==40
    expected=LogisticRegression(random_state=42).fit(pipe.named_steps["scale"].transform(X)[idx],y[idx])
    np.testing.assert_allclose(pipe.predict_proba(X),expected.predict_proba(pipe.named_steps["scale"].transform(X)))

def test_flat_metrics_and_curves_handle_dummy_scores():
    X,y=synthetic()
    model=DummyClassifier(strategy="prior").fit(X,y)
    p,s=predict(model,X)
    m=flat(metrics(y,p,s))
    assert m["true_NRB_pred_NRB"]==20 and m["true_RB_pred_NRB"]==10
    assert m["roc_auc"]==.5 and m["RB_recall"]==0
    rows=curves(y,{"dummy_classifier":(p,s)})
    assert {r["curve"] for r in rows}=={"ROC","PR"}
    assert all(np.isfinite(r["x"]) and np.isfinite(r["y"]) for r in rows)

def test_error_context_uses_train_statistics_and_excludes_constant():
    X,y=synthetic();X[:,3]=7
    V=X[:3].copy();V[1,0]=X[:,0].mean()+10*X[:,0].std()
    actual=np.array(["NRB","RB","NRB"])
    pred=np.array(["NRB","NRB","NRB"])
    bad,cases,context=error_context(X,V,actual,pred,np.array([.1,.2,.3]),["A","B","C","constant"])
    assert bad.tolist()==[1] and cases[0]["case_id"]=="E001"
    assert context[0]["feature"]=="A" and context[0]["training_z"]==10
    assert all(r["feature"]!="constant" for r in context)

def test_svg_plots_without_matplotlib(tmp_path):
    from xml.etree import ElementTree as ET
    from run_q2_evidence import NAMES, plots
    X,y=synthetic()
    model=DummyClassifier(strategy="prior").fit(X,y)
    p,s=predict(model,X)
    m=flat(metrics(y,p,s))
    rows=[{"model":name,**m} for name in NAMES]
    curve_rows=curves(y,{name:(p,s) for name in NAMES})
    ros=[{"arm":arm,**{key+suffix:value for key in ("accuracy","macro_f1","balanced_accuracy","NRB_recall","RB_recall") for suffix,value in (("_mean",m[key]),("_sd",.01))}} for arm in ("original","oversampled")]
    plots(tmp_path,rows,curve_rows,ros)
    expected={"validation_confusion.svg","roc.svg","pr.svg","validation_metrics.svg","imbalance_comparison.svg"}
    assert {p.name for p in tmp_path.iterdir()}==expected
    for path in tmp_path.iterdir():
        root=ET.parse(path).getroot()
        assert root.tag=="{http://www.w3.org/2000/svg}svg"
        assert len(root.findall(".//{http://www.w3.org/2000/svg}text"))>0
