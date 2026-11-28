# -*- coding: utf-8 -*-
"""Column-by-column fingerprint of the feature table.

Why this exists
---------------
The feature table (``data/features.parquet``) is 357 MB and is not committed, so
a reader cannot compare it byte for byte with ours. This fingerprint is small,
committed, and sensitive to the content of every column: if the rebuild in
``run_all.py`` produces a different table - even one value in one row - the
fingerprint changes and the pipeline stops.

Algorithm (deliberately simple; one column in memory at a time, under 1 GB)
--------------------------------------------------------------------------
For each column, in schema order:

* string column: every value to text (missing becomes an empty string), joined
  with a NUL byte ``"\\x00"``, encoded as UTF-8;
* anything else: a 1-D float64 array (little-endian, missing becomes NaN; integer
  columns convert losslessly), stored as the raw C-contiguous bytes;

then SHA-256 of those bytes. The table-level ``sha256`` is SHA-256 of
``"column:hash"`` lines, joined with ``"\\n"``, in schema order.

Usage
-----
    python src/features_fingerprint.py                     # data/features.parquet
    python src/features_fingerprint.py path/to/features.parquet [--out out.json]

Prints the JSON to stdout; ``--out`` also writes it to a file.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


def fingerprint(path):
    """Return {"n_rows", "n_cols", "columns": {name: sha256}, "sha256"}."""
    pf = pq.ParquetFile(path)
    names = list(pf.schema_arrow.names)
    n_rows = int(pf.metadata.num_rows)
    cols = {}
    for name in names:
        col = pf.read(columns=[name]).column(0)
        if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
            vals = ["" if v is None else str(v) for v in col.to_pylist()]
            data = "\x00".join(vals).encode("utf-8")
        else:
            arr = np.ascontiguousarray(np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.float64))
            data = arr.tobytes()
        cols[name] = hashlib.sha256(data).hexdigest()
    joined = "\n".join("%s:%s" % (n, cols[n]) for n in names)
    return {"n_rows": n_rows, "n_cols": len(names), "columns": cols,
            "sha256": hashlib.sha256(joined.encode("utf-8")).hexdigest()}


def compare(theirs, mine):
    """Return a list of differences between two fingerprints (empty = identical)."""
    bad = []
    if mine["n_rows"] != theirs.get("n_rows"):
        bad.append("n_rows: %s vs %s" % (mine["n_rows"], theirs.get("n_rows")))
    if mine["n_cols"] != theirs.get("n_cols"):
        bad.append("n_cols: %s vs %s" % (mine["n_cols"], theirs.get("n_cols")))
    tc = theirs.get("columns") or {}
    for name, h in mine["columns"].items():
        if name not in tc:
            bad.append("column missing in the reference file: %s" % name)
        elif tc[name] != h:
            bad.append("column differs: %s" % name)
    for name in tc:
        if name not in mine["columns"]:
            bad.append("extra column in the reference file: %s" % name)
    if theirs.get("sha256") != mine["sha256"]:
        bad.append("table sha256: %s vs %s" % (mine["sha256"][:16], str(theirs.get("sha256"))[:16]))
    return bad


def main():
    ap = argparse.ArgumentParser(description="Fingerprint the feature table column by column")
    ap.add_argument("path", nargs="?", default=str(C.FEATURES_PARQUET), help="path to features.parquet")
    ap.add_argument("--out", default="", help="also write the JSON here")
    args = ap.parse_args()
    fp = fingerprint(args.path)
    text = json.dumps(fp, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
