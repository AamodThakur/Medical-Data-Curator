"""Normalise, dedupe and write the dataset."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

from schema import CSV_COLUMNS, EMPTY_VALUES, FIELDS

_THOUSANDS = re.compile(r"^([-+]?\d{1,3})(,\d{3})+(\.\d+)?$")


def _value(v):
    """Numbers as numbers, everything else as trimmed text ("1 in 68" survives)."""
    if isinstance(v, (int, float)):
        return v
    s = str(v).strip()
    if _THOUSANDS.match(s):
        s = s.replace(",", "")
    try:
        f = float(s)
    except ValueError:
        return s
    return int(f) if f.is_integer() and "." not in s and "e" not in s.lower() else f


def normalise(recs):
    out = []
    for r in recs:
        rec = {k: r.get(k, "") for k in FIELDS}
        rec["value"] = _value(rec["value"])
        if str(rec["value"]).strip().lower() in EMPTY_VALUES:
            continue
        for k in ("cancer_site", "region", "registry", "population_scope", "icd10"):
            rec[k] = " ".join(str(rec[k]).split())
        out.append(rec)
    return out


def _key(r):
    """Chunk overlap and repeated headers duplicate rows; this is the identity."""
    return (r["source_id"], str(r["cancer_site"]).lower(), str(r["icd10"]).lower(),
            r["sex"], r["metric"], str(r["value"]), str(r["year"]),
            str(r["region"]).lower(), str(r["registry"]).lower(),
            str(r["population_scope"]).lower())


def dedupe(recs):
    seen, out = set(), []
    for r in recs:
        k = _key(r)
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


def write(recs, out_dir, name="cancer_dataset", per_source_stats=None):
    """Write CSV + JSON + a run report. Returns the report dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = normalise(recs)
    unique = dedupe(rows)

    with (out_dir / f"{name}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(unique)
    (out_dir / f"{name}.json").write_text(json.dumps(unique, indent=1, default=str))

    report = {
        "records_raw": len(rows),
        "records_unique": len(unique),
        "sources": sorted({r["source_id"] for r in unique}),
        "metrics": dict(Counter(r["metric"] for r in unique).most_common()),
        "sites": len({str(r["cancer_site"]).lower() for r in unique if r["cancer_site"]}),
        "by_sex": dict(Counter(r["sex"] or "(unset)" for r in unique).most_common()),
        "by_source_ref": dict(Counter(
            str(r["source_ref"]).split(",")[0] for r in unique).most_common()),
        "per_source": per_source_stats or {},
    }
    (out_dir / "run_report.json").write_text(json.dumps(report, indent=1))
    return report
