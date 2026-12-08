"""Ordered round-2 CV controller, with a shared uncapped ledger and safe replay."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

from cv_engine import canonical, digest
from experiment_control import PreflightError
from grid_controller import (_worker_init, _worker_fold, GridPaused, aggregate_candidate,
                             read_checkpoint, save_or_verify, rank_key)
from round2_engine import evaluate_round2_fold


def summarize(candidate, results):
    s = aggregate_candidate(candidate, results)
    train, cv = s["train_scalar_metrics"], s["cv_scalar_metrics"]
    s["warning_counts"] = {}
    for result in results:
        for message in result["warnings"]:
            counts = s["warning_counts"]
            counts[message] = counts.get(message, 0) + 1
    if s["objective"] == "accuracy":
        s["generalization_gap"] = train["accuracy"]["mean"]-s["mean"]
        for part in ("train_metrics", "metrics"):
            s[part+"_per_class"] = {
                metric: {label: float(np.mean([r[part][metric][label] for r in results]))
                         for label in ("NRB","RB")}
                for metric in ("per_class_precision","per_class_recall","per_class_f1")}
    else:
        s["generalization_gap"] = s["mean"]-train["rmse"]["mean"]
        s["mse_gap"] = cv["mse"]["mean"]-train["mse"]["mean"]
    if candidate["model"] == "mlp_regressor":
        sizes = {r["optimizer_diagnostics"]["trainable_parameters"] for r in results}
        if len(sizes) != 1:
            raise PreflightError("Inconsistent MLP parameter count")
        s["trainable_parameters"] = sizes.pop()
        s["hidden_neurons"] = sum(candidate["params"]["hidden_architectures"])
        s["hidden_layers"] = len(candidate["params"]["hidden_architectures"])
    return s


def accuracy_pair(row):
    if row["objective"] != "accuracy":
        raise ValueError("Accuracy stopping rule applies only to classifiers")
    return row["train_scalar_metrics"]["accuracy"]["mean"], row["mean"]


def path_decision(previous, current, endpoint):
    """Joint strict decline stops a path; crossing also stops. No arbitrary tolerance."""
    pt, pv = accuracy_pair(previous)
    t, v = accuracy_pair(current)
    et, ev = accuracy_pair(endpoint)
    joint = t < pt and v < pv
    crossed = t <= v
    # A step that reduces the absolute gap without lowering CV versus the
    # previous reached candidate may replace the retained endpoint.
    promote = not joint and v >= pv and abs(t-v) < abs(et-ev)
    if joint:
        reason = "JOINT_DECLINE"
    elif crossed:
        reason = "GAP_CROSSING"
    elif promote:
        reason = "GAP_NARROWED"
    else:
        reason = "CONTINUE_NO_PROMOTION"
    return {"stop":joint or crossed,"promote":promote,"reason":reason,
            "train_delta":t-pt,"cv_delta":v-pv,"gap":t-v}


def run_round2(cfg, entries, specs, pools, provenance, work, index, completed,
               prior, *, workers=2, should_stop=lambda:False, emit=print):
    """One persistent executor; fully evaluate reached candidates, replay on resume.

    The controller guard is owned by the caller. Each path decision is
    deterministic from completed checkpoint metrics. No within-fold pruning.
    """
    if workers not in (1,2):
        raise ValueError("One or two workers required")
    work = Path(work)
    out = work/"refinement_round2"
    old_completed = set(completed)
    completed = set(completed)
    expected = set(index.values())
    if not completed <= expected:
        raise PreflightError("Unexpected round-2 completed key")
    planned_paths = cfg["rules"]["ordered_regularization"]["paths"]
    path_members = {(p["family"],rid) for p in planned_paths for rid in p["steps"]}
    done, skipped, paths = {}, {}, []
    visited = set()
    started = time.monotonic()

    def check_stop():
        if should_stop():
            raise GridPaused("Cooperative stop at a fold batch boundary")

    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),
            initializer=_worker_init,
            initargs=(str(work),specs,pools,provenance,os.getpid(),
                      evaluate_round2_fold,None)) as executor:
        def evaluate(entry_key):
            check_stop()
            if entry_key in done or entry_key in skipped:
                raise PreflightError("Duplicate scheduling decision")
            c = entries[entry_key]
            cid = digest(c)
            results, pending = {}, []
            for i in range(10):
                key = index[cid,i]
                if key in completed:
                    results[i] = read_checkpoint(work/"folds",key)
                else:
                    pending.append(i)
            for start in range(0,len(pending),workers):
                check_stop()
                batch = pending[start:start+workers]
                futures = [(i,executor.submit(_worker_fold,c,i,index[cid,i])) for i in batch]
                for i,future in futures:
                    result = future.result()
                    completed.add(result["key"])
                    results[i] = result
                emit("ROUND2_PROGRESS "+canonical({
                    "completed":len(completed),"max_planned":len(expected),
                    "skipped_fits":10*len(skipped),"new_this_run":len(completed)-len(old_completed),
                    "elapsed_seconds":round(time.monotonic()-started,2),
                    "family":entry_key[0],"recipe":entry_key[1],"workers":workers}))
            row = summarize(c,list(results.values()))
            save_or_verify(out/"candidates"/(cid+".json"),row)
            done[entry_key] = row
            visited.update(row["fold_keys"])
            emit("ROUND2_CANDIDATE "+canonical({"recipe":entry_key[1],**row}))
            return row

        for path in planned_paths:
            family = path["family"]
            anchor = prior[family]
            previous = endpoint = anchor
            record = {"family":family,"axis":path["axis"],"baseline_id":anchor["candidate_id"],
                      "steps":[],"skipped":[]}
            stopped = False
            for rid in path["steps"]:
                entry_key = (family,rid)
                if stopped:
                    cid = digest(entries[entry_key])
                    if any(index[cid,i] in completed for i in range(10)):
                        raise PreflightError("Previously fitted candidate lies after stop boundary")
                    skipped[entry_key] = "NOT_RUN_STOP_RULE"
                    record["skipped"].append(rid)
                    emit("ROUND2_SKIPPED "+canonical({"family":family,"recipe":rid,
                                                       "reason":"NOT_RUN_STOP_RULE"}))
                    continue
                row = evaluate(entry_key)
                decision = path_decision(previous,row,endpoint)
                if decision["promote"]:
                    endpoint = row
                record["steps"].append({"recipe":rid,"candidate_id":row["candidate_id"],
                    "cv":row["mean"],"train":accuracy_pair(row)[0],
                    "paired_cv_differences":[a-b for a,b in zip(row["fold_scores"],
                                                                previous["fold_scores"])],
                    **decision})
                emit("ROUND2_PATH_STEP "+canonical({"family":family,"axis":path["axis"],
                    "recipe":rid,"endpoint_id":endpoint["candidate_id"],**decision}))
                previous = row
                stopped = decision["stop"]
            record["endpoint_id"] = endpoint["candidate_id"]
            record["endpoint_cv"] = endpoint["mean"]
            et,ev = accuracy_pair(endpoint)
            record["endpoint_gap"] = et-ev
            paths.append(record)
            save_or_verify(out/"paths"/(family+"__"+path["axis"]+".json"),record)

        # Remaining recipes are a fixed list, including every MLP shape.
        for entry_key in entries:
            if entry_key not in path_members:
                evaluate(entry_key)

    if set(done)|set(skipped) != set(entries) or set(done)&set(skipped):
        raise PreflightError("Round-2 candidate scheduling coverage mismatch")
    if completed != visited or len(completed) != 10*len(done):
        raise PreflightError("Round-2 fold reconciliation mismatch")
    rows = list(done.values())
    result = {"scope":"training-only CV; descriptive ranking, not finalist freeze",
              "candidate_count":len(rows),"skipped_candidate_count":len(skipped),
              "completed_cv_fits":len(completed),"paths":paths,
              "skipped":[{"family":m,"recipe":r,"reason":reason}
                         for (m,r),reason in skipped.items()],
              "candidates":sorted(rows,key=lambda x:x["candidate_id"])}
    save_or_verify(out/"grid_summary.json",result)
    return result


def family_comparisons(previous_rows, new_rows):
    """Keep CV maxima separate from regularization path endpoints."""
    result = {}
    for family in sorted({r["candidate"]["model"] for r in previous_rows}):
        before = [r for r in previous_rows if r["candidate"]["model"] == family]
        after = [r for r in new_rows if r["candidate"]["model"] == family]
        base = min(before,key=rank_key)
        best = min(before+after,key=rank_key)
        result[family] = {"previous_cv_best":base,"current_cv_best":best,
            "round2_cv_best":min(after,key=rank_key) if after else None,
            "cv_delta":best["mean"]-base["mean"]}
    return result
