"""Fingerprint pipeline outputs so an old run can be diffed against a new one.

Motivation: after the stimulus-onset correction the whole pipeline is re-run, and we
need to show the conclusions are unchanged. Byte-comparing parquet is useless (writer
metadata/compression differ run to run), so we fingerprint CONTENT: row counts, schema,
and per-column min/max/null-count. For parquet these come from the file's own row-group
statistics, so a 3.5 GB tree fingerprints in seconds without reading a single data page.

Usage
-----
    python code/qc/output_manifest.py build data/processed data/r_stats \
        -o data/archive/baseline_prestimfix_2026-09-01/manifest.json
    python code/qc/output_manifest.py diff old_manifest.json new_manifest.json
"""
import argparse, hashlib, json, sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

TABULAR = {".parquet", ".csv"}


def _combine(stats, lo, hi, nulls):
    """Fold one row-group's column statistics into the running (min, max, nulls)."""
    if stats is None or not stats.has_min_max:
        return lo, hi, nulls
    lo = stats.min if lo is None else min(lo, stats.min)
    hi = stats.max if hi is None else max(hi, stats.max)
    return lo, hi, nulls + (stats.null_count or 0)


def fingerprint_parquet(path):
    f = pq.ParquetFile(path)
    md = f.metadata
    cols = {}
    for i, name in enumerate(md.schema.names):
        lo = hi = None
        nulls = 0
        for rg in range(md.num_row_groups):
            lo, hi, nulls = _combine(md.row_group(rg).column(i).statistics, lo, hi, nulls)
        cols[name] = {
            "dtype": str(f.schema_arrow.field(name).type),
            "min": _jsonable(lo),
            "max": _jsonable(hi),
            "nulls": nulls,
        }
    return {"rows": md.num_rows, "cols": cols}


def fingerprint_csv(path):
    df = pd.read_csv(path, low_memory=False)
    cols = {}
    for name in df.columns:
        s = df[name]
        entry = {"dtype": str(s.dtype), "nulls": int(s.isna().sum())}
        if pd.api.types.is_numeric_dtype(s) and s.notna().any():
            entry["min"] = _jsonable(s.min())
            entry["max"] = _jsonable(s.max())
        else:
            entry["nunique"] = int(s.nunique(dropna=True))
        cols[name] = entry
    return {"rows": int(len(df)), "cols": cols}


def _jsonable(v):
    if v is None:
        return None
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, (bytes, bytearray)):
        return v.decode("utf-8", "replace")
    if isinstance(v, float):
        return round(v, 10)
    if isinstance(v, (int, str, bool)):
        return v
    return str(v)


def build(roots, repo):
    entries = {}
    for root in roots:
        root = Path(root)
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            key = str(path.relative_to(repo)) if repo in path.parents or path.is_relative_to(repo) else str(path)
            rec = {"bytes": path.stat().st_size}
            if path.suffix in TABULAR:
                try:
                    rec.update(fingerprint_parquet(path) if path.suffix == ".parquet"
                               else fingerprint_csv(path))
                except Exception as exc:                     # unreadable / not really tabular
                    rec["error"] = f"{type(exc).__name__}: {exc}"
            else:
                rec["md5"] = hashlib.md5(path.read_bytes()).hexdigest()
            entries[key] = rec
            print(f"  {key}  rows={rec.get('rows', '-')}", flush=True)
    return entries


def diff(old, new):
    """Report structural drift first (files/rows/columns), then value-range drift."""
    o, n = old["files"], new["files"]
    gone, added = sorted(set(o) - set(n)), sorted(set(n) - set(o))
    for label, items in (("MISSING in new", gone), ("ADDED in new", added)):
        for k in items:
            print(f"[{label}] {k}")

    changed = 0
    for k in sorted(set(o) & set(n)):
        a, b = o[k], n[k]
        msgs = []
        if a.get("rows") != b.get("rows"):
            msgs.append(f"rows {a.get('rows')} -> {b.get('rows')}")
        if a.get("md5") and a["md5"] != b.get("md5"):
            msgs.append("bytes differ")
        ac, bc = a.get("cols", {}), b.get("cols", {})
        if set(ac) - set(bc):
            msgs.append(f"cols dropped: {sorted(set(ac) - set(bc))}")
        if set(bc) - set(ac):
            msgs.append(f"cols added: {sorted(set(bc) - set(ac))}")
        for c in sorted(set(ac) & set(bc)):
            for stat in ("min", "max", "nulls"):
                va, vb = ac[c].get(stat), bc[c].get(stat)
                if va != vb:
                    msgs.append(f"{c}.{stat} {va} -> {vb}")
        if msgs:
            changed += 1
            print(f"\n[CHANGED] {k}")
            for m in msgs:
                print(f"    {m}")
    print(f"\n{len(gone)} missing, {len(added)} added, {changed} changed, "
          f"{len(set(o) & set(n)) - changed} identical")
    return 1 if (gone or changed) else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("roots", nargs="+"); b.add_argument("-o", "--out", required=True)
    d = sub.add_parser("diff"); d.add_argument("old"); d.add_argument("new")
    args = ap.parse_args()

    if args.cmd == "build":
        repo = Path(__file__).resolve().parents[2]
        payload = {"repo": str(repo), "roots": [str(Path(r).resolve()) for r in args.roots],
                   "files": build(args.roots, repo)}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=1, sort_keys=True))
        print(f"\nWrote {args.out}  ({len(payload['files'])} files)")
    else:
        sys.exit(diff(json.loads(Path(args.old).read_text()),
                      json.loads(Path(args.new).read_text())))
