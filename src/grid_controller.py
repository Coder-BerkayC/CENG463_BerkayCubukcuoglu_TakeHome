"""Exhaustive Optuna controller with process-isolated fold workers.

Only a caller holding the exclusive controller lock and a verified training-pool
provenance may use this module. The existing cv_engine is unchanged so its
published pilot fold identities remain reusable. No external holdout access.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import time

import numpy as np
import optuna

from cv_engine import canonical, digest, evaluate_fold, folds, publish_json
from experiment_control import PreflightError
from fit_ledger import FitLedger, fit_key
from model_factory import REGRESSION


class GridPaused(RuntimeError):
    """A cooperative stop, never an instruction to retry failed fits."""


def bucket(candidate):
    return (candidate["model"], candidate["params"].get("optimizer", ""))


def candidate_id(candidate):
    return digest(candidate)


def build_index(plan, specs, pools, provenance):
    """Reproduce cv_engine's exact identity construction without any fit."""
    cache = {}
    for dataset, (X, y, ids) in pools.items():
        X = np.asarray(X, dtype=np.float64)
        y, ids = np.asarray(y), np.asarray(ids)
        classification = dataset == "qsar"
        pool = hashlib.sha256(np.ascontiguousarray(X).tobytes())
        pool.update(canonical({"shape": list(X.shape), "y": y.tolist(),
                               "ids": ids.tolist()}).encode())
        cache[dataset] = (pool.hexdigest(), [
            (ids[tr].tolist(), ids[va].tolist())
            for tr, va in folds(X, y, classification)])
    index = {}
    for c in plan:
        cid = candidate_id(c)
        pool_digest, partitions = cache[c["dataset"]]
        for fold, (tr, va) in enumerate(partitions):
            identity = {"candidate": c, "spec": specs[c["model"]],
                        "provenance": provenance[c["dataset"]],
                        "pool_digest": pool_digest, "train_ids": tr,
                        "cv_ids": va, "fold": fold}
            index[cid, fold] = fit_key(dataset=c["dataset"], model=c["model"],
                scaler=c["scaler"], candidate={"identity": digest(identity)}, fold=fold)
    if len(index) != 10 * len(plan) or len(set(index.values())) != len(index):
        raise PreflightError("Grid fit identities are not unique and complete")
    return index


def read_checkpoint(directory, key):
    result = json.loads((Path(directory) / (key + ".json")).read_text())
    body = dict(result)
    checksum = body.pop("checksum", None)
    identity = result["identity"]
    c = identity["candidate"]
    reconstructed = fit_key(dataset=c["dataset"], model=c["model"],
        scaler=c["scaler"], candidate={"identity": digest(identity)}, fold=identity["fold"])
    if result["key"] != key or reconstructed != key or digest(body) != checksum:
        raise PreflightError("Checkpoint identity/checksum mismatch: " + key)
    return result


def audit_existing(work, index, required_keys=(), *, cap=9000):
    """Run only at a quiescent controller boundary, never during worker writes."""
    work = Path(work)
    ledger = FitLedger(work / "ledger.json", cap=cap)
    ledger.assert_resume_ready()
    state = json.loads(ledger.path.read_text()) if ledger.path.exists() else {
        "version": 1, "cap": cap, "attempts": [], "active": {}}
    attempts = state["attempts"]
    keys = {a["key"] for a in attempts}
    expected = set(index.values())
    if (state["version"] != 1 or state["cap"] != cap or state["active"]
            or len(keys) != len(attempts) or not keys <= expected
            or not set(required_keys) <= keys
            or any(a["id"] != i or a["status"] != "completed" or a["partition"] != "train"
                   for i, a in enumerate(attempts, 1))):
        raise PreflightError("Ledger does not reconcile with the frozen grid and pilot")
    present = {p.stem for p in (work / "folds").glob("*.json")}
    if present != keys:
        raise PreflightError("Orphan/missing checkpoint; stop and review")
    for key in keys:
        read_checkpoint(work / "folds", key)
    return keys


def aggregate_candidate(candidate, results):
    if len(results) != 10:
        raise PreflightError("A candidate requires ten completed folds")
    objective = "rmse" if candidate["model"] in REGRESSION else "accuracy"
    ordered = sorted(results, key=lambda r: r["identity"]["fold"])
    if [r["identity"]["fold"] for r in ordered] != list(range(10)):
        raise PreflightError("Fold coverage mismatch")
    if any(r["identity"]["candidate"] != candidate for r in ordered):
        raise PreflightError("Candidate mismatch")
    scores = np.asarray([r["metrics"][objective] for r in ordered], dtype=float)
    if not np.isfinite(scores).all():
        raise PreflightError("Nonfinite fold objective")
    def scalar_metrics(field):
        first = ordered[0][field]
        return {k: {"mean": float(np.mean([r[field][k] for r in ordered])),
                    "sd": float(np.std([r[field][k] for r in ordered], ddof=1))}
                for k, v in first.items() if isinstance(v, (int, float))}
    return {"candidate_id": candidate_id(candidate), "candidate": candidate,
            "objective": objective, "mean": float(scores.mean()),
            "sd": float(scores.std(ddof=1)), "fold_scores": scores.tolist(),
            "fold_keys": [r["key"] for r in ordered],
            "cv_scalar_metrics": scalar_metrics("metrics"),
            "train_scalar_metrics": scalar_metrics("train_metrics"),
            "fit_seconds_median": float(np.median([r["fit_seconds"] for r in ordered]))}


def rank_key(summary):
    return ((summary["mean"] if summary["objective"] == "rmse" else -summary["mean"]),
            summary["sd"], summary["candidate_id"])


def save_or_verify(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise PreflightError("Immutable manifest/summary differs: " + str(path))
    else:
        publish_json(path, value)


_WORKER = {}


def _worker_init(work, specs, pools, provenance, controller_pid, evaluator, cap):
    # Ctrl-C is handled cooperatively by the controller. An actual crash leaves
    # a reservation for review rather than creating a silent retry.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _WORKER.update(work=Path(work), specs=specs, pools=pools,
                   provenance=provenance, controller_pid=controller_pid, evaluator=evaluator, cap=cap)


def _worker_fold(candidate, fold, expected_key):
    work = _WORKER["work"]
    # A new controller must acquire this guard exclusively before audit. A dead
    # parent cannot cause a queued worker to start after a new controller.
    with (work / "workers.lock").open("a+b") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_SH)
        if os.getppid() != _WORKER["controller_pid"]:
            raise PreflightError("Controller parent no longer alive")
        dataset = candidate["dataset"]
        X, y, ids = _WORKER["pools"][dataset]
        result = _WORKER["evaluator"](candidate, _WORKER["specs"], X, y, ids, fold,
            FitLedger(work / "ledger.json", cap=_WORKER["cap"]), work / "folds",
            provenance=_WORKER["provenance"][dataset])
        if result["key"] != expected_key:
            raise PreflightError("Worker identity differs from frozen grid")
        return result


def run_studies(plan, specs, pools, provenance, work, index, completed, *,
                workers, pilot_seconds, should_stop=lambda: False, emit=print,
                evaluator=evaluate_fold, output_dir=None, summarizer=aggregate_candidate,
                cap=9000):
    """Sequential Optuna trials, at most two separate fold processes.

    Rebuild the ephemeral Optuna studies from immutable fold checkpoints on
    restart. A completed fold is never submitted to the executor again.
    """
    if workers not in (1, 2):
        raise ValueError("Only one or two workers allowed")
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    output_dir = work if output_dir is None else Path(output_dir)
    total = len(index)
    completed = set(completed)
    remaining = Counter(bucket(c) for c in plan for i in range(10)
                        if index[candidate_id(c), i] not in completed)
    observed_time = defaultdict(float)
    observed_count = Counter()
    initial = len(completed)
    started = time.monotonic()
    summaries = []
    groups = defaultdict(list)
    for c in plan:
        groups[c["model"]].append(c)
    optuna.logging.set_verbosity(optuna.logging.ERROR)

    def progress(label, batch_size, elapsed):
        observed_time[label] += elapsed
        observed_count[label] += batch_size
        remaining[label] -= batch_size
        eta = sum(n * (observed_time[k] / observed_count[k]
                      if observed_count[k] else pilot_seconds.get(k, 1.) / workers)
                  for k, n in remaining.items())
        emit("GRID_PROGRESS " + canonical({
            "completed": len(completed), "total": total,
            "percent": round(100 * len(completed) / total, 2),
            "new_this_run": len(completed) - initial,
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "eta_seconds_approx": round(max(0., eta), 2),
            "model": label[0], "optimizer": label[1], "workers": workers}))

    def stop_if_requested():
        if should_stop():
            raise GridPaused("Cooperative pause at a completed-fold boundary")

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
            initializer=_worker_init,
            initargs=(str(work), specs, pools, provenance, os.getpid(), evaluator, cap)) as executor:
        for model, candidates in groups.items():
            stop_if_requested()
            by_id = {candidate_id(c): c for c in candidates}
            if len(by_id) != len(candidates):
                raise PreflightError("Duplicate candidate in family")
            ids = list(by_id)
            seen = set()
            study = optuna.create_study(
                direction="minimize" if model in REGRESSION else "maximize",
                sampler=optuna.samplers.BruteForceSampler(seed=42, avoid_premature_stop=True),
                pruner=optuna.pruners.NopPruner())

            def objective(trial):
                stop_if_requested()
                cid = trial.suggest_categorical("candidate_id", ids)
                if cid in seen:
                    raise PreflightError("Optuna repeated a candidate")
                c = by_id[cid]
                results = {}
                pending = []
                for fold in range(10):
                    key = index[cid, fold]
                    if key in completed:
                        results[fold] = read_checkpoint(work / "folds", key)
                    else:
                        pending.append(fold)
                for offset in range(0, len(pending), workers):
                    stop_if_requested()
                    batch = pending[offset:offset + workers]
                    t = time.monotonic()
                    futures = [(fold, executor.submit(_worker_fold, c, fold, index[cid, fold]))
                               for fold in batch]
                    # No further submissions until both tasks resolve; on
                    # failure executor shutdown waits for already active tasks.
                    for fold, future in futures:
                        result = future.result()
                        results[fold] = result
                        completed.add(result["key"])
                    progress(bucket(c), len(batch), time.monotonic() - t)
                summary = summarizer(c, list(results.values()))
                save_or_verify(output_dir / "candidates" / (cid + ".json"), summary)
                seen.add(cid)
                summaries.append(summary)
                trial.set_user_attr("fold_sd", summary["sd"])
                emit("GRID_CANDIDATE " + canonical(summary))
                return summary["mean"]

            study.optimize(objective, n_trials=len(ids), n_jobs=1,
                           show_progress_bar=False)
            if seen != set(ids) or len(study.trials) != len(ids) or any(
                    t.state != optuna.trial.TrialState.COMPLETE for t in study.trials):
                raise PreflightError("Optuna exhaustive family coverage mismatch: " + model)
    if len(summaries) != len(plan) or completed != set(index.values()):
        raise PreflightError("Incomplete grid")
    winners = {model: min((s for s in summaries if s["candidate"]["model"] == model),
                         key=rank_key) for model in groups}
    result = {"scope": "training-only CV; provisional per-family candidates, not final selection",
              "candidate_count": len(summaries), "completed_cv_fits": len(completed),
              "candidates": sorted(summaries, key=lambda s: s["candidate_id"]),
              "per_family_cv_best": winners}
    save_or_verify(output_dir / "grid_summary.json", result)
    return result
