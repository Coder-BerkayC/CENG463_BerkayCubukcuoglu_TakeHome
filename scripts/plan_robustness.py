"""Verify the student approved full factorial robustness scenario catalog.

No dataset access, estimator training, feature corruption or metric computation.
"""
import csv
import io
import itertools
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["scenario_id", "noise_sigma", "missing_pct", "outlier_sigma", "interaction_order", "group"]


def enumerate_scenarios(spec):
    levels = spec["scenarios"]["levels"]
    for idx, (noise, missing, outlier) in enumerate(itertools.product(
        levels["noise_sigma"], levels["missing_pct"], levels["outlier_sigma"]
    )):
        active = [name for name, on in (
            ("noise", noise > 0), ("missing", missing > 0), ("outlier", outlier > 0)
        ) if on]
        yield {
            "scenario_id": f"Q5_R{idx:03d}",
            "noise_sigma": noise,
            "missing_pct": missing,
            "outlier_sigma": outlier,
            "interaction_order": len(active),
            "group": "+".join(active) if active else "clean",
        }


def catalog_bytes(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator=chr(10))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def verify_catalog(spec, path):
    rows = list(enumerate_scenarios(spec))
    count = Counter(r["interaction_order"] for r in rows)
    if len(rows) != 294 or dict(count) != {0: 1, 1: 17, 2: 96, 3: 180}:
        raise AssertionError(f"Unexpected robustness factorial: {dict(count)}")
    if len({r["scenario_id"] for r in rows}) != len(rows):
        raise AssertionError("Duplicate scenario IDs")
    if len(spec["models"]) != 8 or len(rows) * len(spec["models"]) != 2352:
        raise AssertionError("Unexpected model x scenario evaluation count")
    expected = catalog_bytes(rows)
    if not path.exists() or path.read_bytes() != expected:
        raise ValueError("Frozen robustness scenario manifest missing or changed")
    return dict(count)


def main():
    spec = json.loads((ROOT / "configs/robustness.json").read_text(encoding="utf-8"))
    counts = verify_catalog(spec, ROOT / "configs/robustness_scenario_manifest.csv")
    print(json.dumps({"scenario_counts_by_order": counts, "scenarios": 294,
                      "model_scenario_evaluations": 2352,
                      "new_model_fits": 0}, sort_keys=True))


if __name__ == "__main__":
    main()
