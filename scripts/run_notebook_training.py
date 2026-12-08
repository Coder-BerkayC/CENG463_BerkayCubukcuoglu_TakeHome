"""Portable development-only replication using the original model factories.

The historical results are immutable. This is an independent, explicitly
authorized replication, not a continuation of the historical fit ledger.
No raw archive, full cleaned dataset, private test file or test runner is read.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
import importlib.metadata as metadata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from cv_engine import folds, metrics, digest
from model_factory import candidate_plan, make_pipeline, specs
from refinement_factory import refinement_plan, make_refinement_pipeline
from round2_factory import load_round2, make_round2_pipeline
from mlp_sensitivity_engine import load_sensitivity_plan, train_monitor, partitions, predict_snapshot
from fit_ledger import FitLedger, fit_key

CONFIRM = "DEVELOPMENT_ONLY_NEW_FITS"
EVIDENCE = {"qsar": "results/q2/classification_evidence", "ccpp": "results/q3/regression_evidence"}
PARTS = ("train", "validation")
SIZES = {"qsar": (736, 158), "ccpp": (6630, 1421)}


def read(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_development(dataset, data_dir):
    """Require byte-identical development CSVs in their original row order."""
    expected = read(EVIDENCE[dataset] + "/manifest.json")
    manifest = ROOT / "data/splits" / (dataset + "_manifest.csv")
    if sha(manifest) != expected["split_manifest_sha256"]:
        raise ValueError("Frozen split manifest changed")
    ids = pd.read_csv(manifest)
    if not ids.source_row_id.is_unique:
        raise ValueError("Invalid split IDs")
    target = "class" if dataset == "qsar" else "PE"
    result = []
    provenance = {}
    for part, n in zip(PARTS, SIZES[dataset]):
        path = Path(data_dir) / (dataset + "_" + part + ".csv")
        if not path.is_file():
            raise FileNotFoundError(f"Required development file: {path}. No raw/test fallback.")
        observed = sha(path)
        if observed != expected[part + "_sha256"]:
            raise ValueError(f"Development CSV changed: {path.name}; original row ordering is required")
        frame = pd.read_csv(path)
        subset = set(ids.loc[ids.partition == part, "source_row_id"])
        if len(frame) != n or not frame.source_row_id.is_unique or set(frame.source_row_id) != subset:
            raise ValueError("Development partition mismatch")
        if subset & set(ids.loc[ids.partition == "test", "source_row_id"]):
            raise ValueError("Test ID in development partition")
        features = frame.drop(columns=["source_row_id", target])
        if features.shape[1] != (41 if dataset == "qsar" else 4):
            raise ValueError("Feature width mismatch")
        X = features.to_numpy(dtype=np.float64)
        y = frame[target].to_numpy()
        if not np.isfinite(X).all():
            raise ValueError("Nonfinite predictors")
        result.append((X, y, frame.source_row_id.to_numpy(), features.columns.tolist()))
        provenance[part + "_sha256"] = observed
    if result[0][3] != result[1][3]:
        raise ValueError("Train/validation feature schema mismatch")
    if dataset == "qsar":
        for data, counts in zip(result, ({"NRB":488,"RB":248}, {"NRB":105,"RB":53})):
            if pd.Series(data[1]).value_counts().to_dict() != counts:
                raise ValueError("Unexpected class counts")
    return result[0], result[1], provenance


def plan(dataset, mode):
    if mode == "selected":
        source = (EVIDENCE["qsar"] + "/candidate_configs.json" if dataset == "qsar"
                  else "configs/q3_evidence.json")
        records = read(source)["models"]
        return [("selected", r["candidate"], make_round2_pipeline)
                for r in records if r["candidate"]["model"] != "mlp_regressor"]
    entries = [("baseline", c, make_pipeline) for c in candidate_plan(ROOT)]
    entries += [("refinement1", c, make_refinement_pipeline) for c in refinement_plan(ROOT)]
    _, round2 = load_round2(ROOT)
    entries += [("refinement2", c, make_round2_pipeline) for c in round2.values()]
    entries = [r for r in entries if r[1]["dataset"] == dataset]
    if len({digest(r[1]) for r in entries}) != len(entries):
        raise ValueError("Duplicate search candidate")
    return entries


def trade05_candidate():
    # Exact construction used by entries_from in run_mlp_tradeoff_refinement.py:
    # TRADE_01..04 are L2 refinements; TRADE_05 is SENS_10 dropout=.125.
    _, old = load_sensitivity_plan(ROOT)
    original = old["SENS_10"]["refit"]
    q = dict(original["sensitivity"], axis="dropout", value=.125,
             l2_lambda=0., dropout=.125)
    candidate = dict(original, sensitivity=q, params=dict(original["params"]))
    frozen = read("configs/trade05_selected_recipe.json")
    if (candidate["params"]["hidden_architectures"] != frozen["architecture"][1:-1]
            or candidate["params"]["optimizer"] != frozen["optimizer"]
            or q["dropout"] != frozen["dropout"]):
        raise ValueError("TRADE_05 frozen recipe mismatch")
    return candidate, frozen


def score(model, X, y, classification):
    p = model.predict(X)
    if classification:
        s = model.predict_proba(X)[:, list(model.classes_).index("RB")]
        return metrics(y, p, s)
    return metrics(y, p)


def emit(out, row):
    with (out / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
        f.flush()


def run(dataset, mode, data_dir):
    train, validation, provenance = load_development(dataset, data_dir)
    X, y, ids, features = train
    V, v, _, _ = validation
    classification = dataset == "qsar"
    splits = folds(X, y, classification)
    recipes = plan(dataset, mode)
    model_specs = specs(ROOT)
    # Only the original selected regression recipe gets the fixed 10 snapshot refits.
    trade = trade05_candidate() if dataset == "ccpp" and mode == "selected" else None
    total = len(recipes) * (11 if mode == "selected" else 10) + (10 if trade else 0)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = ROOT / "reproduction_runs" / (dataset + "_" + mode + "_" + stamp)
    out.mkdir(parents=True, exist_ok=False)
    ledger = FitLedger(out / "fit_ledger.json", cap=total)
    package_names = ("numpy","pandas","scipy","scikit-learn","torch","threadpoolctl")
    import torch
    if torch.version.cuda is not None:
        raise RuntimeError("Use the original CPU-only PyTorch build")
    meta = dict(dataset=dataset, mode=mode, status="STARTED", planned_fits=total,
                original_study_fit_count=10869, test_access="NONE", provenance=provenance,
                features=features, python=sys.version,
                packages={p:metadata.version(p) for p in package_names},
                recipes=[dict(stage=stage,candidate=c) for stage,c,_ in recipes],
                note="New independent replication; no overwrite or update of historical results or selection.")
    if trade:
        meta["fixed_trade05_recipe"], meta["fixed_trade05_epochs"] = trade[0], trade[1]["folds"]
    (out / "run_manifest.json").write_text(json.dumps(meta,indent=2)+"\n", encoding="utf-8")
    print(f"DEVELOPMENT REPLICATION: {dataset} {mode}; {total} new fits; output {out}", flush=True)
    records = []
    def fit_recipe(stage,c,factory,fold_id,tr,va,holdout=False):
        key = fit_key(dataset=dataset, model=c["model"], scaler=c["scaler"],
                      candidate={"stage":stage,"recipe":c}, fold=fold_id)
        ledger.reserve(key)
        start=time.perf_counter()
        try:
            with warnings.catch_warnings(record=True) as captured, threadpool_limits(limits=4):
                warnings.simplefilter("always")
                m=factory(c,model_specs)
                m.fit(X[tr], y[tr])
                tr_metric=score(m,X[tr],y[tr],classification)
                test_metric=score(m,V,v,classification) if holdout else score(m,X[va],y[va],classification)
            row=dict(stage=stage,model=c["model"],candidate_id=digest(c),fold=fold_id,
                     partition="validation" if holdout else "cv",train_metrics=tr_metric,
                     metrics=test_metric,fit_and_score_seconds=time.perf_counter()-start,
                     warnings=[str(w.message) for w in captured])
            emit(out,row)
            records.append(row)
            ledger.finish(key,success=True)
            print(f"{ledger.summary()['completed']}/{total} {c['model']} {row['partition']} fold={fold_id}",flush=True)
        except Exception as exc:
            if ledger.status(key)=="reserved":
                ledger.finish(key,success=False,error=str(exc))
            raise
    try:
        for stage,c,factory in recipes:
            for fold_id,(tr,va) in enumerate(splits):
                fit_recipe(stage,c,factory,fold_id,tr,va)
            if mode=="selected":
                fit_recipe(stage,c,factory,10,np.arange(len(X)),None,True)
        if trade:
            candidate,frozen=trade
            for f in frozen["folds"]:
                fold_id=int(f["fold"])
                tr,va,_,_=partitions(candidate,X,y,fold_id)
                key=fit_key(dataset="ccpp",model="mlp_regressor",scaler=candidate["scaler"],
                            candidate={"stage":"fixed_TRADE_05","recipe":candidate,
                                       "epochs":f["epochs"]},fold=fold_id)
                ledger.reserve(key)
                start=time.perf_counter()
                try:
                    with threadpool_limits(limits=4):
                        snapshot, diag=train_monitor(candidate,model_specs,X,y,tr,None,ids,
                                                     fixed_epochs=int(f["epochs"]))
                        if diag["optimizer_steps_total"]!=f["expected_optimizer_steps"]:
                            raise ValueError("TRADE_05 optimizer step count differs")
                        train_metrics=metrics(y[tr],predict_snapshot(snapshot,X[tr],model_specs))
                        for partition, xx, yy in (("cv",X[va],y[va]),("validation",V,v)):
                            row=dict(stage="selected",model="TRADE_05 AdamW",candidate_id=digest(candidate),
                                     fold=fold_id,partition=partition,train_metrics=train_metrics,
                                     metrics=metrics(yy,predict_snapshot(snapshot,xx,model_specs)),
                                     fit_and_score_seconds=time.perf_counter()-start,epochs=int(f["epochs"]))
                            emit(out,row)
                            records.append(row)
                    ledger.finish(key,success=True)
                except Exception as exc:
                    if ledger.status(key)=="reserved":
                        ledger.finish(key,success=False,error=str(exc))
                    raise
        if ledger.summary()["completed"] != total:
            raise RuntimeError("Fit count mismatch")
        metric="accuracy" if classification else "rmse"
        rows=[{k:r[k] for k in ("stage","model","candidate_id","fold","partition")} |
              {metric:r["metrics"][metric]} for r in records]
        values=pd.DataFrame(rows)
        summary=values.groupby(["stage","model","candidate_id","partition"])[metric].agg(["mean","std","count"]).reset_index()
        summary=summary.sort_values(["partition","model","mean","std","candidate_id"],
                                    ascending=[True,True,not classification,True,True])
        summary.to_csv(out/"summary.csv",index=False)
        meta["status"]="PASS"
    except BaseException:
        meta["status"]="FAILED"
        raise
    finally:
        meta["ledger"]=ledger.summary()
        (out/"run_manifest.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print("DEVELOPMENT_REPLICATION_PASS",out,flush=True)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("qsar","ccpp"),required=True)
    p.add_argument("--mode",choices=("selected","search"),default="selected")
    p.add_argument("--data-dir",type=Path,default=ROOT/"data/prepared")
    p.add_argument("--confirm",default="")
    p.add_argument("--check-only",action="store_true",help="Verify exact development data and instantiate all planned recipes; no fit.")
    a=p.parse_args()
    if a.check_only:
        load_development(a.dataset,a.data_dir)
        recipes=plan(a.dataset,a.mode)
        model_specs=specs(ROOT)
        for _,candidate,factory in recipes:
            factory(candidate,model_specs)
        if a.dataset=="ccpp" and a.mode=="selected":
            candidate,frozen=trade05_candidate()
            make_round2_pipeline(candidate,model_specs)
            assert len(frozen["folds"])==10
        print("NOTEBOOK_TRAIN_PREFLIGHT_PASS",a.dataset,a.mode,"recipes",len(recipes),"ZERO FITS; NO TEST ACCESS")
        return
    if a.confirm!=CONFIRM:
        p.error("Explicit new-fit confirmation required")
    run(a.dataset,a.mode,a.data_dir)

if __name__=="__main__":
    main()
