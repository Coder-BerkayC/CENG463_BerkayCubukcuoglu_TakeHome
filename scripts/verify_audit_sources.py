"""Verify archive integrity and CCPP sheet equivalence; no row mutation or split."""
from collections import Counter
import io
import json
import zipfile
import pandas as pd
from audit_data import RAW, OUT, member_bytes, sha256


def main():
    result = {"archives": {}}
    for name in ("qsar", "ccpp"):
        payload = (RAW / (name + ".zip")).read_bytes()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise ValueError(f"CRC failure: {name}: {bad}")
        result["archives"][name] = {"sha256": sha256(payload), "crc_ok": True}
    workbook = member_bytes((RAW / "ccpp.zip").read_bytes(), "Folds5x2_pp.xlsx")
    sheets = []
    base = None
    with pd.ExcelFile(io.BytesIO(workbook), engine="openpyxl") as book:
        for name in book.sheet_names:
            frame = pd.read_excel(book, sheet_name=name)
            rows = Counter(frame.itertuples(index=False, name=None))
            if base is None:
                base = rows
                result["ccpp_rh"] = {
                    "below_0": int((frame.RH < 0).sum()),
                    "above_100": int((frame.RH > 100).sum()),
                    "max": float(frame.RH.max()),
                }
            sheets.append({"sheet": name, "rows": len(frame), "same_row_multiset_as_first": rows == base})
    result["ccpp_sheets"] = sheets
    if not all(item["same_row_multiset_as_first"] for item in sheets):
        raise AssertionError("CCPP workbook sheets are not equivalent")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "source_verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
