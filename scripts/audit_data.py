"""Acquire the two selected UCI datasets and produce mechanical pre-split audit outputs.

Run from any directory. No models, split, fitted transformations or row removal.
Detailed distributions/correlations/outlier thresholds must be computed on training
data after the split decision; this script reports only structural diagnostics.
"""
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "audit"
DATASETS = {
    "qsar": "https://archive.ics.uci.edu/static/public/254/qsar+biodegradation.zip",
    "ccpp": "https://archive.ics.uci.edu/static/public/294/combined+cycle+power+plant.zip",
}
QSAR = ["SpMax_L","J_Dz(e)","nHM","F01[N-N]","F04[C-N]","NssssC","nCb-","C%","nCp","nO","F03[C-N]","SdssC","HyWi_B(m)","LOC","SM6_L","F03[C-O]","Me","Mi","nN-N","nArNO2","nCRX3","SpPosA_B(p)","nCIR","B01[C-Br]","B03[C-Cl]","N-073","SpMax_A","Psi_i_1d","B04[C-Br]","SdO","TI2_L","nCrt","C-026","F02[C-N]","nHDon","SpMax_B(m)","Psi_i_A","nN","SM6_B(m)","nArCOOR","nX"]

def sha256(payload):
    return hashlib.sha256(payload).hexdigest()

def acquire(name):
    file = RAW / (name + ".zip")
    if not file.exists():
        with urllib.request.urlopen(DATASETS[name], timeout=60) as response:
            payload = response.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            if archive.testzip() is not None:
                raise ValueError("Invalid archive CRC for " + name)
        file.write_bytes(payload)
    return file.read_bytes()

def member_bytes(payload, basename):
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [n for n in archive.namelist() if Path(n).name == basename]
        if len(names) != 1:
            raise ValueError(f"Expected one {basename}, found {names}")
        return archive.read(names[0])

def load(name, payload):
    if name == "qsar":
        raw = member_bytes(payload, "biodeg.csv")
        frame = pd.read_csv(io.BytesIO(raw), sep=";", header=None, na_values=["?"])
        if frame.shape != (1055, 42):
            raise ValueError(f"Unexpected QSAR shape: {frame.shape}")
        frame.columns = QSAR + ["class"]
        if set(frame["class"].dropna().unique()) != {"RB", "NRB"}:
            raise ValueError("Unexpected QSAR class labels")
        return frame, QSAR, "class", {"member":"biodeg.csv", "member_sha256":sha256(raw)}
    if name != "ccpp":
        raise ValueError(name)
    raw = member_bytes(payload, "Folds5x2_pp.xlsx")
    with pd.ExcelFile(io.BytesIO(raw), engine="openpyxl") as workbook:
        sheet_names = workbook.sheet_names
        frame = pd.read_excel(workbook, sheet_name=0)
    features = ["AT", "V", "AP", "RH"]
    if frame.shape != (9568,5) or set(frame.columns) != set(features + ["PE"]):
        raise ValueError(f"Unexpected CCPP shape/schema: {frame.shape}, {frame.columns.tolist()}")
    return frame, features, "PE", {"member":"Folds5x2_pp.xlsx", "member_sha256":sha256(raw), "sheets":sheet_names, "selected_sheet":sheet_names[0], "policy":"first supplied ordering only; other sheets not concatenated"}

def audit(frame, features, target):
    numeric = frame[features].apply(pd.to_numeric, errors="coerce")
    parse_fail = (numeric.isna() & frame[features].notna()).sum()
    finite = np.isfinite(numeric.to_numpy(dtype=float))
    infinite = np.isinf(numeric.to_numpy(dtype=float))
    feature_summary = pd.DataFrame({
        "feature":features,
        "dtype":[str(frame[c].dtype) for c in features],
        "missing":frame[features].isna().sum().to_numpy(),
        "parse_failures":parse_fail.to_numpy(),
        "infinite":infinite.sum(axis=0),
    })
    dup_features = frame.duplicated(subset=features, keep=False)
    conflicts = frame.groupby(features, dropna=False)[target].nunique(dropna=False)
    summary = {
        "rows":len(frame), "features":len(features), "target":target,
        "missing_cells":int(frame.isna().sum().sum()),
        "target_missing":int(frame[target].isna().sum()),
        "exact_duplicate_extra_rows":int(frame.duplicated().sum()),
        "rows_in_duplicate_feature_groups":int(dup_features.sum()),
        "feature_groups_with_multiple_target_values":int((conflicts > 1).sum()),
        "numeric_parse_failures":int(parse_fail.sum()),
        "infinite_feature_values":int(infinite.sum()),
        "nonfinite_feature_values_including_missing":int((~finite).sum()),
    }
    if target == "class":
        counts = frame[target].value_counts(dropna=False)
        summary["class_counts"] = {str(k):int(v) for k,v in counts.items()}
        summary["class_proportions"] = {str(k):float(v/len(frame)) for k,v in counts.items()}
    else:
        target_numeric = pd.to_numeric(frame[target], errors="coerce")
        summary["target_parse_failures"] = int((target_numeric.isna() & frame[target].notna()).sum())
        summary["target_infinite"] = int(np.isinf(target_numeric.to_numpy(dtype=float)).sum())
        # Source defines RH as percent. Flag rather than drop/clip.
        summary["RH_outside_0_100_count"] = int(((numeric["RH"] < 0) | (numeric["RH"] > 100)).sum())
    return summary, feature_summary

def main():
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, url in DATASETS.items():
        payload = acquire(name)
        frame, features, target, provenance = load(name, payload)
        summary, feature_summary = audit(frame, features, target)
        summary["source_url"] = url
        summary["archive_sha256"] = sha256(payload)
        summary["provenance"] = provenance
        summary["stage"] = "pre-split structural audit only; no row removal or fitted transforms"
        (OUT / (name + "_summary.json")).write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        feature_summary.to_csv(OUT / (name + "_features.csv"), index=False)
        print(name, summary)

if __name__ == "__main__":
    main()
