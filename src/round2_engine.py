"""Round-2 fold evaluation; same checkpoint/identity protocol, new recipe factory."""
import hashlib
import json
from pathlib import Path
import time
import warnings
import numpy as np
from threadpoolctl import threadpool_limits
from cv_engine import canonical, digest, folds, metrics, publish_json
from experiment_control import PreflightError
from fit_ledger import fit_key
from model_factory import REGRESSION
from round2_factory import make_round2_pipeline, parameter_count

def evaluate_round2_fold(candidate, model_specs, X, y, row_ids, fold, ledger,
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
    pipeline = make_round2_pipeline(candidate, model_specs)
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
                actual_parameters = sum(p.numel() for p in model.model_.parameters() if p.requires_grad)
                if actual_parameters != parameter_count(candidate["params"]["hidden_architectures"]):
                    raise PreflightError("MLP parameter count mismatch")
                result["optimizer_diagnostics"] = {
                    "trainable_parameters": actual_parameters,
                    "epochs": model.epochs if model.optimizer == "AdamW" else None,
                    "weight_decay": model.weight_decay,
                    "target_scale_MW": model.y_scale_,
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
