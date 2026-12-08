"""Two-stage epoch-study scheduling; completed fits are never replayed by training."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

from cv_engine import canonical,digest
from experiment_control import PreflightError
from grid_controller import (_worker_init,_worker_fold,GridPaused,aggregate_candidate,
                             read_checkpoint,save_or_verify,rank_key)
from mlp_sensitivity_engine import evaluate_sensitivity_fold,read_model,model_path


def audit_models(work,completed):
    work=Path(work)
    present={p.stem for p in (work/"mlp_overfitting_sensitivity/models").glob("*.json")}
    if present!=set(completed):
        raise PreflightError("Missing or orphaned epoch model artifacts")
    for key in completed:
        row=read_checkpoint(work/"folds",key)
        value=read_model(model_path(work/"folds",key),row["model_checksum"])
        if (value["candidate"]!=row["identity"]["candidate"]
                or value["epoch"]!=row["epoch_diagnostics"]["best_epoch"]
                or value["training_ids_sha256"]!=digest(row["fit_row_ids"])):
            raise PreflightError("Persisted model does not match fit checkpoint")
        if row["score_scope"]=="outer_cv":
            inner_key=row["epoch_diagnostics"]["monitor_key"]
            if inner_key not in completed:
                raise PreflightError("Outer refit missing completed monitor")
            inner=read_checkpoint(work/"folds",inner_key)
            if (inner["score_scope"]!="inner_monitor"
                    or row["epoch_diagnostics"]["monitor_checksum"]!=inner["checksum"]
                    or row["epoch_diagnostics"]["best_epoch"]!=inner["epoch_diagnostics"]["best_epoch"]):
                raise PreflightError("Refit monitor linkage mismatch")


def aligned_curves(monitors):
    histories=[m["epoch_diagnostics"]["history"] for m in monitors]
    result=[]
    for i in range(max(map(len,histories))):
        observed=[h[i] for h in histories if i<len(h)]
        if any(x["epoch"]!=i+1 for x in observed):
            raise PreflightError("Invalid epoch alignment")
        result.append({"epoch":i+1,"n":len(observed),
            "train_mse":float(np.mean([x["train_mse"] for x in observed])),
            "monitor_mse":float(np.mean([x["monitor_mse"] for x in observed]))})
    return result


def summarize_recipe(rid, stages, monitors, refits):
    row=aggregate_candidate(stages["refit"],refits)
    diag=[m["epoch_diagnostics"] for m in monitors]
    best=[int(x["best_epoch"]) for x in diag]
    stop=[int(x["stop_epoch"]) for x in diag]
    def describe(x):
        return {"mean":float(np.mean(x)),"median":float(np.median(x)),
                "min":min(x),"max":max(x),"fold_values":x}
    row.update(recipe_id=rid,monitor_fold_keys=[m["key"] for m in monitors],
        best_epochs=describe(best),stop_epochs=describe(stop),
        monitor_mse_mean=float(np.mean([x["best_monitor_mse"] for x in diag])),
        max_epoch_hits=sum(x["stop_reason"]=="MAX_EPOCHS" for x in diag),
        patience_stops=sum(x["stop_reason"]=="PATIENCE" for x in diag),
        trainable_parameters=refits[0]["trainable_parameters"],
        weight_squared_norm_mean=float(np.mean([r["weight_squared_norm"] for r in refits])),
        sensitivity=stages["refit"]["sensitivity"],
        eligible_for_original_cv_ranking=stages["refit"]["sensitivity"]["axis"] not in {"split_seed_diagnostic","available_training_data"},
        generalization_gap=row["mean"]-row["train_scalar_metrics"]["rmse"]["mean"],
        mse_gap=row["cv_scalar_metrics"]["mse"]["mean"]-row["train_scalar_metrics"]["mse"]["mean"],
        total_monitor_seconds=sum(m["fit_seconds"] for m in monitors),
        total_refit_seconds=sum(m["fit_seconds"] for m in refits),
        model_checksums=[r["model_checksum"] for r in refits],
        monitor_model_checksums=[r["model_checksum"] for r in monitors])
    return row


def run_sensitivity_study(entries, specs, pools, provenance, work, index, completed,
                    *, workers=2, should_stop=lambda:False, emit=print):
    if workers not in (1,2):
        raise ValueError("One or two workers required")
    work=Path(work)
    out=work/"mlp_overfitting_sensitivity"
    completed=set(completed)
    initial=len(completed)
    if not completed<=set(index.values()):
        raise PreflightError("Unexpected completed epoch study keys")
    started=time.monotonic()
    rows=[]
    def check_stop():
        if should_stop():
            raise GridPaused("Pause after active fit batch")
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),
         initializer=_worker_init,
         initargs=(str(work),specs,pools,provenance,os.getpid(),evaluate_sensitivity_fold,None)) as executor:
        for rid,stages in entries.items():
            results={}
            for stage in ("monitor","refit"):
                check_stop()
                c=stages[stage]
                cid=digest(c)
                by_fold={}
                pending=[]
                for i in range(10):
                    key=index[cid,i]
                    if key in completed:
                        by_fold[i]=read_checkpoint(work/"folds",key)
                    else:
                        pending.append(i)
                for start in range(0,len(pending),workers):
                    check_stop()
                    batch=pending[start:start+workers]
                    futures=[(i,executor.submit(_worker_fold,c,i,index[cid,i])) for i in batch]
                    for i,future in futures:
                        by_fold[i]=future.result()
                        completed.add(by_fold[i]["key"])
                    emit("SENS_PROGRESS "+canonical({
                        "recipe":rid,"stage":stage,"completed":len(completed),
                        "total":len(index),"new_this_run":len(completed)-initial,
                        "elapsed_seconds":round(time.monotonic()-started,2)}))
                results[stage]=[by_fold[i] for i in range(10)]
            row=summarize_recipe(rid,stages,results["monitor"],results["refit"])
            curves=aligned_curves(results["monitor"])
            save_or_verify(out/"candidates"/(rid+".json"),row)
            save_or_verify(out/"curves"/(rid+".json"),curves)
            rows.append(row)
            emit("SENS_CANDIDATE "+canonical(row))
            # Compact observed-epoch aggregates for remote plots. Exact per-fold
            # histories remain in immutable local fold checkpoints.
            emit("SENS_CURVE "+canonical({"recipe":rid,"columns":["epoch","n","train_mse","monitor_mse"],
                "rows":[[x["epoch"],x["n"],round(x["train_mse"],8),round(x["monitor_mse"],8)]
                        for x in curves]}))
    if completed!=set(index.values()) or len(rows)!=len(entries):
        raise PreflightError("Incomplete epoch study")
    result={"candidate_count":len(rows),"new_fits":len(completed),
            "candidates":rows,"best":min((r for r in rows if r["eligible_for_original_cv_ranking"]),key=rank_key)}
    save_or_verify(out/"summary.json",result)
    return result
