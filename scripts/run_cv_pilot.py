"""Explicitly authorized, bounded real training-only pilot (14 existing grid folds).

No external validation or final test access. Never launches an entire grid.
Run only after new synthetic suite passes and student explicitly authorizes.
"""
import argparse
import fcntl
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import sys
import time
import re
import subprocess
import resource

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cv_engine import evaluate_fold, publish_json
from experiment_control import preflight
from fit_ledger import FitLedger
from model_factory import candidate_plan, specs


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_train(name):
    split = json.loads((ROOT / "results/split/split_summary.json").read_text())["datasets"][name]
    manifest_path = ROOT / "data/splits" / (name + "_manifest.csv")
    if sha(manifest_path) != split["manifest_sha256"]:
        raise ValueError("Frozen manifest hash mismatch")
    # This file contains only IDs and partition names, not held-out labels.
    manifest = pd.read_csv(manifest_path)
    ids = set(manifest.loc[manifest.partition == "train", "source_row_id"])
    train_path = ROOT / "data/prepared" / (name + "_train.csv")
    frame = pd.read_csv(train_path)
    if (not frame.source_row_id.is_unique or set(frame.source_row_id) != ids
            or len(frame) != split["sizes"]["train"]):
        raise ValueError("Training rows differ from frozen manifest")
    target = "class" if name == "qsar" else "PE"
    X = frame.drop(columns=["source_row_id", target])
    if X.shape[1] != (41 if name == "qsar" else 4):
        raise ValueError("Unexpected training feature width")
    if name == "qsar" and frame[target].value_counts().to_dict() != {"NRB": 488, "RB": 248}:
        raise ValueError("Unexpected classification counts")
    return X.to_numpy(), frame[target].to_numpy(), frame.source_row_id.to_numpy(), {
        "manifest_sha256": sha(manifest_path), "train_sha256": sha(train_path),
        "features": X.columns.tolist()}


def verify_synthetic_evidence(name):
    if not re.fullmatch(r"g2_local_\d{8}T\d{6}Z\.txt", name):
        raise ValueError("Expected published G2 log filename")
    log = ROOT / "logs" / name
    subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", str(log)],
                   check=True, capture_output=True)
    text = log.read_text()
    match = re.search(r"^source=([0-9a-f]{40})$", text, re.M)
    counts = re.search(r"(\d+) passed(?:,| in )", text)
    if (not match or not counts or int(counts[1]) < 67
            or not all(f"{stage}_EXIT=0" in text for stage in ("environment", "config", "tests"))
            or "RUN_STATUS=0" not in text):
        raise ValueError("New CV synthetic gate not verified")
    source = match[1]
    subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", source, "HEAD"], check=True)
    subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", source, "HEAD", "--",
                    "src", "configs", "tests", "scripts/run_cv_pilot.py"], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--authorize-pilot", action="store_true")
    parser.add_argument("--evidence", required=True)
    args = parser.parse_args()
    if not args.authorize_pilot:
        parser.error("Explicit student pilot authorization required")
    verify_synthetic_evidence(args.evidence)
    preflight(ROOT)
    plan, model_specs = candidate_plan(ROOT), specs(ROOT)
    candidates = [next(c for c in plan if c["model"] == m)
                  for m in model_specs if m != "mlp_regressor"]
    for opt in ("AdamW", "LBFGS"):
        candidates.append(next(c for c in plan if c["model"] == "mlp_regressor"
                               and c["scaler"] == "standardization"
                               and c["params"]["optimizer"] == opt
                               and c["params"]["hidden_architectures"] == [64, 32]))
    if len(candidates) != 14:
        raise ValueError("Unexpected pilot scope")
    work = ROOT / "scratch" / "real_cv"
    work.mkdir(parents=True, exist_ok=True)
    with (work / "controller.lock").open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = FitLedger(work / "ledger.json", cap=9000)
        ledger.assert_resume_ready()
        if ledger.summary()["attempts"] > 14:
            raise ValueError("Pilot cannot run on a ledger beyond its approved scope")
        packages = {p: md.version(p) for p in ("numpy", "pandas", "scipy",
                    "scikit-learn", "torch", "optuna", "threadpoolctl")}
        import torch
        if torch.version.cuda is not None:
            raise ValueError("CPU-only torch required")
        files = ["src/model_factory.py", "src/cv_engine.py", "src/torch_mlp_adapter.py",
                 "configs/split.json", "configs/evaluation_metrics.json"] + [
                 f"configs/search_spaces_batch{i}.json" for i in range(1, 5)]
        version = {f: sha(ROOT / f) for f in files}
        pools = {d: load_train(d) for d in ("qsar", "ccpp")}
        manifest = {"candidates": candidates, "code_config_hashes": version,
                    "packages": packages, "python": sys.version,
                    "data": {d: pool[3] for d, pool in pools.items()}}
        plan_path = work / "pilot_manifest.json"
        if plan_path.exists():
            if json.loads(plan_path.read_text()) != manifest:
                raise ValueError("Pilot provenance changed; stop and review")
        elif ledger.summary()["attempts"]:
            raise ValueError("Existing fit attempts without frozen pilot manifest")
        else:
            publish_json(plan_path, manifest)
        print("REAL_CV_PILOT: 14 existing grid folds; sequential; fold 0; no test", flush=True)
        print("LEDGER_BEFORE=" + json.dumps(ledger.summary()), flush=True)
        for i, c in enumerate(candidates, 1):
            x, y, ids, source = pools[c["dataset"]]
            label = " ".join(filter(None, (c["model"], c["params"].get("optimizer", ""))))
            print(f"PILOT {i}/14 {label}", flush=True)
            start = time.perf_counter()
            result = evaluate_fold(c, model_specs, x, y, ids, 0, ledger,
                                   work / "folds", provenance={
                                       "data": source, "code_config_hashes": version,
                                       "packages": packages, "python": sys.version})
            print(json.dumps({"key": result["key"], "model": c["model"],
                "params": c["params"], "scaler": c["scaler"],
                "fit_seconds": result["fit_seconds"], "inference_seconds": result["inference_seconds"],
                "wall_seconds": time.perf_counter() - start,
                "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "warnings": result["warnings"],
                "ledger": ledger.summary()}, allow_nan=False), flush=True)
        print("LEDGER_AFTER=" + json.dumps(ledger.summary()), flush=True)
        if ledger.summary()["completed"] != 14:
            raise ValueError("Pilot ledger completeness mismatch")
        print("REAL_CV_PILOT_PASS; FINAL TEST LOCKED; FULL GRID NOT LAUNCHED", flush=True)


if __name__ == "__main__":
    main()
