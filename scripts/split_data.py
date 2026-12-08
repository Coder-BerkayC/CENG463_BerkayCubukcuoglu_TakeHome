"""Create fixed student-approved partitions. No model or fitted preprocessing."""
import hashlib
import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("train", "validation", "test")


def allocate(n):
    holdout = round(n * 0.15)
    return {"train": n - 2 * holdout, "validation": holdout, "test": holdout}


def partition(frame, seed, stratified=False):
    if not frame.source_row_id.is_unique:
        raise ValueError("Duplicate source row IDs")
    sizes = allocate(len(frame))
    strata = frame["class"] if stratified else None
    remaining, test = train_test_split(
        frame, test_size=sizes["test"], random_state=seed,
        shuffle=True, stratify=strata
    )
    train, validation = train_test_split(
        remaining, test_size=sizes["validation"], random_state=seed,
        shuffle=True, stratify=remaining["class"] if stratified else None
    )
    parts = {"train": train, "validation": validation, "test": test}
    observed = set()
    for key, part in parts.items():
        ids = set(part.source_row_id)
        if len(part) != sizes[key] or observed & ids:
            raise AssertionError("Invalid partition size or overlap")
        observed.update(ids)
    if observed != set(frame.source_row_id):
        raise AssertionError("Partition coverage mismatch")
    return parts


def class_distribution(frame):
    count = frame["class"].value_counts()
    return {str(k): {"count": int(v), "proportion": float(v / len(frame))}
            for k, v in count.items()}


def sampling_audit(frame, parts):
    reference = class_distribution(frame)
    details = {}
    for name, part in parts.items():
        counts = part["class"].value_counts()
        details[name] = {
            label: {"count": int(counts.get(label, 0)),
                    "proportion": float(counts.get(label, 0) / len(part)),
                    "abs_deviation_pp": abs(float(counts.get(label, 0) / len(part))
                                            - ref["proportion"]) * 100}
            for label, ref in reference.items()
        }
    return details


def main():
    cfg = json.loads((ROOT / "configs" / "split.json").read_text())
    if cfg["ratios"] != {"train": 0.7, "validation": 0.15, "test": 0.15}:
        raise ValueError("Unexpected ratios; review the design before changing partitions")
    seed = cfg["seed"]
    if seed != 42 or cfg["classification"]["method"] != "stratified" or cfg["regression"]["method"] != "random":
        raise ValueError("Unexpected approved split settings")
    expected = {"qsar": 1052, "ccpp": 9472}
    report = {"seed": seed, "ratios": cfg["ratios"], "cv": cfg["cv"],
              "resampling_applied": False, "datasets": {}}
    outputs = {}
    for name, n in expected.items():
        path = ROOT / "data" / "prepared" / (name + ".csv")
        frame = pd.read_csv(path)
        if len(frame) != n:
            raise ValueError(f"{name}: unexpected cleaned count")
        strat = name == "qsar"
        parts = partition(frame, seed, stratified=strat)
        manifest = pd.concat([pd.DataFrame({"source_row_id": part.source_row_id,
                              "partition": key}) for key, part in parts.items()])
        manifest = manifest.sort_values("source_row_id")
        manifest_bytes = manifest.to_csv(index=False).encode()
        outputs[ROOT / "data" / "splits" / (name + "_manifest.csv")] = manifest_bytes
        info = {"method": "stratified" if strat else "random",
                "sizes": {key: len(part) for key, part in parts.items()},
                "prepared_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "disjoint": True, "complete_coverage": True}
        if strat:
            info["overall_class_distribution"] = class_distribution(frame)
            info["stratified"] = sampling_audit(frame, parts)
            info["ordinary_random_comparison"] = sampling_audit(
                frame, partition(frame, seed, stratified=False))
        report["datasets"][name] = info
        for key, part in parts.items():
            directory = ROOT / "data" / ("private_test" if key == "test" else "prepared")
            outputs[directory / (name + "_" + key + ".csv")] = part.to_csv(index=False).encode()
    # Never silently remap existing manifests. Only IDs, no held-out labels, are tracked.
    for path, payload in outputs.items():
        if path.parent.name == "splits" and path.exists() and path.read_bytes() != payload:
            raise ValueError(f"Frozen manifest differs: {path.name}")
    for path, payload in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    out = ROOT / "results" / "split" / "split_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    out.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
