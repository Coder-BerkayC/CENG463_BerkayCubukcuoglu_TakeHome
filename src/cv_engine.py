"""Training-pool CV fold evaluation with immutable result checkpoints.

No file loader, CLI, final-test entry point or automatic training authorization.
Caller owns the controller lock and must call ledger.assert_resume_ready first.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import warnings

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_recall_curve, precision_recall_fscore_support,
    roc_auc_score, auc, mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import KFold, StratifiedKFold
from threadpoolctl import threadpool_limits

from experiment_control import PreflightError
from fit_ledger import fit_key
from model_factory import make_pipeline, REGRESSION


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def folds(X, y, classification):
    cls = StratifiedKFold if classification else KFold
    return list(cls(n_splits=10, shuffle=True, random_state=42).split(X, y))


def metrics(y, pred, score=None):
    if score is None:
        mse = float(mean_squared_error(y, pred))
        return {"mse": mse, "rmse": float(np.sqrt(mse)),
                "mae": float(mean_absolute_error(y, pred)), "r2": float(r2_score(y, pred))}
    labels = ["NRB", "RB"]
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    precision, recall, _ = precision_recall_curve(y, score, pos_label="RB")
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "per_class_precision": dict(zip(labels, p.tolist())),
            "per_class_recall": dict(zip(labels, r.tolist())),
            "per_class_f1": dict(zip(labels, f.tolist())),
            "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
            "roc_auc": float(roc_auc_score(np.asarray(y) == "RB", score)),
            "pr_auc": float(auc(recall, precision)),
            "average_precision": float(average_precision_score(np.asarray(y) == "RB", score))}


def publish_json(path, payload):
    """Atomically publish a new checkpoint without replacing an existing one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".cv_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(canonical(payload) + "\n")
            out.flush()
            os.fsync(out.fileno())
        os.link(tmp, path)  # exclusive destination creation, same filesystem
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def evaluate_fold(candidate, model_specs, X, y, row_ids, fold, ledger,
                  checkpoint_dir, *, provenance, partition="train"):
    """One fit on a fixed training-pool CV fold, never external validation/test.

    provenance must identify the verified source/config/runtime and be unchanged
    on restart. Only callers with an approved data gate may supply real data.
    """
    if partition != "train" or not isinstance(provenance, dict) or not provenance:
        raise PreflightError("Training-only CV and explicit provenance required")
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    ids = np.asarray(row_ids)
    if X.ndim != 2 or y.ndim != 1 or ids.ndim != 1 or len(X) != len(y) or len(y) != len(ids):
        raise ValueError("Training-pool dimensions mismatch")
    if not np.isfinite(X).all() or len(set(ids.tolist())) != len(ids):
        raise ValueError("Invalid predictors or duplicate training IDs")
    classification = candidate["model"] not in REGRESSION
    if classification:
        if set(y.tolist()) != {"NRB", "RB"}:
            raise ValueError("Expected NRB/RB binary training labels")
    elif not np.isfinite(y.astype(float)).all():
        raise ValueError("Nonfinite regression target")
    if not isinstance(fold, int) or isinstance(fold, bool) or not 0 <= fold < 10:
        raise ValueError("Invalid CV fold")
    tr, va = folds(X, y, classification)[fold]
    pool = hashlib.sha256(np.ascontiguousarray(X).tobytes())
    pool.update(canonical({"shape": list(X.shape), "y": y.tolist(), "ids": ids.tolist()}).encode())
    identity = {"candidate": candidate, "spec": model_specs[candidate["model"]],
                "provenance": provenance, "pool_digest": pool.hexdigest(),
                "train_ids": ids[tr].tolist(), "cv_ids": ids[va].tolist(), "fold": fold}
    key = fit_key(dataset=candidate["dataset"], model=candidate["model"],
                  scaler=candidate["scaler"], candidate={"identity": digest(identity)}, fold=fold)
    path = Path(checkpoint_dir) / (key + ".json")
    status = ledger.status(key)
    if status == "completed":
        if not path.is_file():
            raise PreflightError("Completed ledger entry missing checkpoint")
        result = json.loads(path.read_text())
        if result["key"] != key or result["identity"] != identity:
            raise PreflightError("Checkpoint identity mismatch")
        body = dict(result)
        checksum = body.pop("checksum")
        if digest(body) != checksum:
            raise PreflightError("Checkpoint checksum mismatch")
        return result
    if status is not None or path.exists():
        raise PreflightError("Unresolved ledger/checkpoint state; stop and review")
    pipeline = make_pipeline(candidate, model_specs)
    ledger.reserve(key)
    try:
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=4):
            warnings.simplefilter("always")
            t = time.perf_counter()
            pipeline.fit(X[tr], y[tr])
            elapsed = time.perf_counter() - t
            pred_train = pipeline.predict(X[tr])
            t = time.perf_counter()
            pred = pipeline.predict(X[va])
            inference = time.perf_counter() - t
            if classification:
                col = list(pipeline.classes_).index("RB")
                score = pipeline.predict_proba(X[va])[:, col]
                score_train = pipeline.predict_proba(X[tr])[:, col]
                if not np.isfinite(score).all() or not np.isfinite(score_train).all():
                    raise FloatingPointError("Nonfinite classification score")
            else:
                score = score_train = None
                if not np.isfinite(pred).all() or not np.isfinite(pred_train).all():
                    raise FloatingPointError("Nonfinite prediction")
            result = {"key": key, "identity": identity,
                      "metrics": metrics(y[va], pred, score),
                      "train_metrics": metrics(y[tr], pred_train, score_train),
                      "predictions": pred.tolist(), "actual": y[va].tolist(),
                      "positive_scores": None if score is None else score.tolist(),
                      "fit_seconds": elapsed, "inference_seconds": inference,
                      "warnings": [str(w.message) for w in caught]}
            model = pipeline.named_steps["model"]
            if candidate["model"] == "mlp_regressor":
                result["optimizer_diagnostics"] = {
                    "loss_history_standardized": model.loss_curve_,
                    "optimizer_steps": model.optimizer_step_calls_,
                    "closure_evaluations": model.closure_evaluations_}
            result["checksum"] = digest(result)
            publish_json(path, result)
        ledger.finish(key, success=True)
    except Exception as exc:
        # Preserve the original exception. A failed ledger write leaves an
        # unresolved reservation and the next startup guard refuses training.
        if ledger.status(key) == "reserved":
            ledger.finish(key, success=False, error=str(exc))
        raise
    return result
