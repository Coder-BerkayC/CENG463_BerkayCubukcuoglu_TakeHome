"""Refinement-only artifact namespace; reuse original sensitivity training and identity functions."""
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from cv_engine import digest, metrics, publish_json
from experiment_control import PreflightError
from grid_controller import read_checkpoint
from mlp_sensitivity_engine import partitions, identity_for, key_for, train_monitor, read_model, predict_snapshot

def model_path(checkpoint_dir,key):
    return Path(checkpoint_dir).parent/"mlp_tradeoff_refinement"/"models"/(key+".json")

def evaluate_tradeoff_fold(candidate,model_specs,X,y,row_ids,fold,ledger,checkpoint_dir,
                        *,provenance,partition="train"):
    if partition!="train" or not provenance or candidate["epoch_stage"] not in {"monitor","refit"}:
        raise PreflightError("Training-only epoch study")
    X=np.asarray(X,dtype=np.float64);y=np.asarray(y,dtype=np.float64);ids=np.asarray(row_ids)
    if (X.shape!=(len(y),4) or y.ndim!=1 or ids.ndim!=1 or len(ids)!=len(y)
            or len(set(ids.tolist()))!=len(ids) or not np.isfinite(X).all()
            or not np.isfinite(y).all() or not 0<=fold<10):
        raise PreflightError("Invalid training pool")
    tr,va,opt,monitor=partitions(candidate,X,y,fold)
    identity=identity_for(candidate,model_specs,X,y,ids,fold,provenance)
    key=key_for(identity)
    path=Path(checkpoint_dir)/(key+".json")
    artifact=model_path(checkpoint_dir,key)
    if ledger.status(key)=="completed":
        row=read_checkpoint(checkpoint_dir,key)
        if row["identity"]!=identity:
            raise PreflightError("Epoch checkpoint identity mismatch")
        read_model(artifact,row["model_checksum"])
        return row
    if ledger.status(key) is not None or path.exists() or artifact.exists():
        raise PreflightError("Unresolved epoch artifact; stop and review")
    stage=candidate["epoch_stage"]
    inner=None
    if stage=="refit":
        inner_identity={**identity,"candidate":{**candidate,"epoch_stage":"monitor"}}
        inner_key=key_for(inner_identity)
        if ledger.status(inner_key)!="completed":
            raise PreflightError("Inner epoch search must complete first")
        inner=read_checkpoint(checkpoint_dir,inner_key)
        if inner["identity"]!=inner_identity:
            raise PreflightError("Monitor identity mismatch")
        read_model(model_path(checkpoint_dir,inner_key),inner["model_checksum"])
    ledger.reserve(key)
    try:
        with threadpool_limits(limits=4):
            start=time.perf_counter()
            if stage=="monitor":
                value,diag=train_monitor(candidate,model_specs,X,y,opt,monitor,ids,
                    emit=lambda line:print(f"fold={fold} "+line,flush=True))
                fit_rows,score_rows=opt,monitor
                loss_history=diag
            else:
                epoch=inner["epoch_diagnostics"]["best_epoch"]
                value,diag=train_monitor(candidate,model_specs,X,y,tr,None,ids,
                    fixed_epochs=epoch,emit=lambda line:print(f"fold={fold} "+line,flush=True))
                fit_rows,score_rows=tr,va
                loss_history={"best_epoch":epoch,"monitor_key":inner_key,
                    "monitor_checksum":inner["checksum"],
                    "history":diag["history"]}
            fit_seconds=time.perf_counter()-start
            # Save fitted state before any scoring; score only by reloading that state.
            publish_json(artifact,value)
            saved=read_model(artifact,value["checksum"])
            pred_train=predict_snapshot(saved,X[fit_rows],model_specs)
            start=time.perf_counter()
            pred=predict_snapshot(saved,X[score_rows],model_specs)
            inference=time.perf_counter()-start
            if not np.isfinite(pred).all() or not np.isfinite(pred_train).all():
                raise FloatingPointError("Nonfinite epoch predictions")
            row={"key":key,"identity":identity,"metrics":metrics(y[score_rows],pred),
                 "train_metrics":metrics(y[fit_rows],pred_train),"actual":y[score_rows].tolist(),
                 "predictions":pred.tolist(),"positive_scores":None,"fit_seconds":fit_seconds,
                 "inference_seconds":inference,"warnings":[],"model_checksum":saved["checksum"],
                 "epoch_diagnostics":loss_history,"trainable_parameters":saved["trainable_parameters"],
                 "weight_squared_norm":float(sum(np.square(v).sum() for k,v in saved["state_dict"].items() if k.endswith(".weight"))),
                 "fit_row_ids":ids[fit_rows].tolist(),"score_row_ids":ids[score_rows].tolist(),
                 "score_scope":"inner_monitor" if stage=="monitor" else "outer_cv"}
            if stage=="monitor" and not np.isclose(row["metrics"]["mse"],diag["best_monitor_mse"],rtol=1e-10,atol=1e-10):
                raise PreflightError("Restored best weights do not reproduce monitor minimum")
            row["checksum"]=digest(row)
            publish_json(path,row)
        ledger.finish(key,success=True)
    except Exception as exc:
        if ledger.status(key)=="reserved":
            ledger.finish(key,success=False,error=str(exc))
        raise
    return row
