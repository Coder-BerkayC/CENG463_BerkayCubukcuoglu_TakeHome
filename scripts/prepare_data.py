"""Apply student-approved fixed row exclusions; no fitting or resampling."""
import json
import pandas as pd


def clean_frame(frame, name):
    if name not in {"qsar", "ccpp"}:
        raise ValueError(name)
    if not frame.index.is_unique or "source_row_id" in frame.columns:
        raise ValueError("Expected unique original row index, no ID column")
    duplicate = frame.duplicated(keep="first")
    rh_invalid = ~frame["RH"].between(0, 100) if name == "ccpp" else pd.Series(False, index=frame.index)
    if name == "ccpp" and frame["RH"].isna().any():
        raise ValueError("Unexpected missing RH; review rather than silently exclude")
    clean = frame.loc[~(duplicate | rh_invalid)].copy()
    summary = {
        "original_rows": len(frame),
        "duplicate_rows_removed": int(duplicate.sum()),
        "rh_flagged_before_deduplication": int(rh_invalid.sum()),
        "rh_rows_removed_after_deduplication": int((rh_invalid & ~duplicate).sum()),
        "overlap": int((duplicate & rh_invalid).sum()),
        "remaining_rows": len(clean),
    }
    if name == "qsar":
        summary["class_counts"] = {str(k): int(v) for k, v in clean["class"].value_counts().items()}
    assert len(frame) == len(clean) + int((duplicate | rh_invalid).sum())
    clean.insert(0, "source_row_id", clean.index)
    return clean, summary


def main():
    from audit_data import ROOT, RAW, load, sha256
    hashes = {
        "qsar": "b5f7cf1b05564d94d65265a9a4aeae5fffcd15b8d3bcafe4225a8827d7ae08ac",
        "ccpp": "cc7b2a4977c0a44e8221c91d9a7e5746b3c68186cff7e5c61c70af6432b98c7a",
    }
    out = ROOT / "results" / "data_treatment"
    prepared = ROOT / "data" / "prepared"
    results = {}
    frames = {}
    for name, expected in hashes.items():
        payload = (RAW / (name + ".zip")).read_bytes()
        if sha256(payload) != expected:
            raise ValueError(f"Source hash changed: {name}")
        frame, _, target, _ = load(name, payload)
        clean, summary = clean_frame(frame, name)
        summary.update(archive_sha256=expected, target=target)
        results[name] = summary
        frames[name] = clean
    out.mkdir(parents=True, exist_ok=True)
    prepared.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(prepared / (name + ".csv"), index=False)
    result = {"stage": "fixed exclusions before split", "resampling_applied": False, "datasets": results}
    (out / "treatment_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
