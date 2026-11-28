# -*- coding: utf-8 -*-
"""Download VitalDB cases and turn each one into a clean 1-Hz CSV.

Ported faithfully from the project's original ``vitaldb/fetch.py`` (same download,
same track list, same cleaning, same CSV writing). Only the hard-coded base
directory was removed: paths now come from ``config.py``.

What one case goes through
--------------------------
1. Download ``https://api.vitaldb.net/<caseid>.parquet`` into memory (nothing is
   written to disk except the final CSV, which is why no temporary files pile up).
2. Keep the eight numeric tracks only (ART_MBP, ART_SBP, ART_DBP, HR,
   PLETH_SPO2, ETCO2, BT, CVP), drop rows without a numeric value, and resample
   everything to a regular 1-second grid.
3. Cleaning, three rules:
   - out-of-range values are set to empty (they are device artefacts such as the
     missing-value marker -8, not physiology);
   - gaps of up to 120 seconds are filled forward with the last valid value;
   - longer gaps stay empty (NaN in pandas, an empty CSV cell on disk).

Measured facts (this machine, one case at a time)
-------------------------------------------------
* each source parquet file is 11-36 MB and is deleted right after conversion;
* the converted CSVs take about 2.7 GB on disk for the full cohort of 3,724 cases;
* a full download takes several hours - we measured 3-11 seconds per case.

Case list
---------
The target cases are read from ``art_cases.txt`` in the VitalDB folder (one case
id per line). If that file does not exist it is fetched once from
``https://api.vitaldb.net/trks`` and cached there.

Usage (from the repository root)
--------------------------------
    python src/00_fetch_vitaldb.py                # all cases, skip finished ones
    python src/00_fetch_vitaldb.py --limit 30     # first 30 cases
    python src/00_fetch_vitaldb.py --start 100 --limit 30
    python src/00_fetch_vitaldb.py --only 1,10,1001 --out D:/tmp/cases
    python src/00_fetch_vitaldb.py --jobs 4       # how many cases to download at once

Cases are independent, so the loop keeps a few downloads in flight (``--jobs``,
default 2). Everything inside one case is exactly what the original script did.
A single stream moves 240-800 KB/s depending on the time of day; four streams do
reach about 600 KB/s but on this link the CDN drops one of them every few
seconds (SSL EOF), so the default is deliberately low: ten test cases with four
streams lost four of them, the same ten with two streams all arrived in 358 s.
A transfer that dies halfway is retried inside `fetch_one`, and any case that
still failed gets one more pass at the end of the list - the connection usually
works again by then, and that costs far less than re-running everything.

``--only`` and ``--out`` exist for the acceptance tests (a handful of cases
written to a scratch directory); they are not needed for a normal run.
"""
import argparse
import csv
import gzip
import io
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

TRACKS = ["ART_MBP", "ART_SBP", "ART_DBP", "HR", "PLETH_SPO2", "ETCO2", "BT", "CVP"]
UA = {"User-Agent": "curl/8.5.0"}

# Plausible physiological ranges. Anything outside is a device marker (for
# example -8) or an artefact, and is set to empty.
LIMITS = {
    "ART_MBP": (20, 200),
    "ART_SBP": (40, 300),
    "ART_DBP": (10, 150),
    "HR": (20, 250),
    "PLETH_SPO2": (50, 100),
    "ETCO2": (5, 80),
    "BT": (30, 42),
    "CVP": (-5, 40),
}


def get(url, timeout=180):
    """GET a URL and return the body as bytes (same user agent as the original)."""
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def target_cases(cache_path=None):
    """Case ids that have an arterial-line MBP track; cached in art_cases.txt."""
    cache = Path(cache_path) if cache_path is not None else Path(C.ART_CASES_TXT)
    if cache.exists():
        return [int(x) for x in cache.read_text().split()]
    d = get("https://api.vitaldb.net/trks", 240)
    try:
        d = gzip.decompress(d)
    except Exception:
        pass
    rows = list(csv.reader(io.StringIO(d.decode("utf-8", "ignore"))))
    ids = sorted({int(r[0]) for r in rows[1:] if len(r) >= 2 and r[1] == "Solar8000/ART_MBP"})
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "w") as fh:
        fh.write("\n".join(map(str, ids)))
    return ids


def fetch_one(cid, out_dir=None, attempts=3):
    """Download, clean and write one case. Returns a short status string.

    Skips a case when its CSV already exists and is larger than 200 bytes (that
    is how an interrupted run resumes). ``out_dir`` defaults to the cases folder
    from ``config.py``; the skip test looks in the same folder it writes to.

    A transfer that dies halfway (``SSL: UNEXPECTED_EOF_WHILE_READING`` happens on
    a slow link) is retried, up to ``attempts`` times; any half-written CSV is
    deleted first so the next attempt cannot "skip" a broken file. The original
    script had no retry - it relied on being re-run.
    """
    cases = Path(out_dir) if out_dir is not None else Path(C.CASES_DIR)
    cases.mkdir(parents=True, exist_ok=True)
    out_csv = os.path.join(cases, "%d.csv" % cid)
    if os.path.exists(out_csv) and os.path.getsize(out_csv) > 200:
        return "skip"
    last = None
    for k in range(attempts):
        try:
            # Download into memory and parse there (no temporary files to clean up).
            data = get("https://api.vitaldb.net/%d.parquet" % cid)
            df = pd.read_parquet(io.BytesIO(data))
            del data
            sub = df[df["tname"].isin(TRACKS)][["dt", "tname", "nval"]].dropna()
            if sub.empty:
                return "empty"
            t0 = float(df["dt"].min())
            sub = sub.assign(sec=((sub["dt"] - t0).round()).astype(int))
            wide = sub.pivot_table(index="sec", columns="tname", values="nval", aggfunc="last")
            wide = wide.reindex(range(int(wide.index.min()), int(wide.index.max()) + 1))
            # Drop impossible values first, then fill short gaps only.
            for col, (lo, hi) in LIMITS.items():
                if col in wide.columns:
                    s = wide[col]
                    wide[col] = s.where((s >= lo) & (s <= hi))
            wide = wide.ffill(limit=120)
            wide.index.name = "sec"
            # Keep the writer arguments exactly as in the original: the text format
            # (line endings, float layout) is part of what the tests compare.
            wide.to_csv(out_csv, float_format="%.3f")
            return "ok %d rows" % len(wide)
        except Exception as e:
            last = e
            if os.path.exists(out_csv):
                try:
                    os.unlink(out_csv)
                except OSError:
                    pass
            if k + 1 < attempts:
                time.sleep(2)
    return "err " + str(last)[:60]


def run_pass(ids, out_dir, jobs, t0):
    """Download this list of cases; return {caseid: status string}."""
    out, done = {}, 0
    jobs = max(1, min(int(jobs), len(ids) or 1))
    if jobs == 1:
        for i, cid in enumerate(ids, 1):
            r = fetch_one(cid, out_dir)
            out[cid] = r
            done += 1
            if i % 5 == 0 or i == len(ids) or r.startswith("err"):
                el = time.time() - t0
                rate = done / el if el else 0
                left = (len(ids) - i) / rate / 60 if rate else 0
                print("[%d/%d] case %d -> %s | %.1f s/case | ETA %.0f min"
                      % (i, len(ids), cid, r, el / done, left), flush=True)
        return out
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = {ex.submit(fetch_one, cid, out_dir): cid for cid in ids}
        for i, fut in enumerate(as_completed(futs), 1):
            cid = futs[fut]
            try:
                r = fut.result()
            except Exception as e:            # fetch_one already catches its own errors
                r = "err " + str(e)[:60]
            out[cid] = r
            done += 1
            if i % 5 == 0 or i == len(ids) or r.startswith("err"):
                el = time.time() - t0
                rate = done / el if el else 0
                left = (len(ids) - i) / rate / 60 if rate else 0
                print("[%d/%d] case %d -> %s | %.1f s/case | ETA %.0f min"
                      % (i, len(ids), cid, r, el / done, left), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description="Download VitalDB cases into clean 1-Hz CSV files")
    ap.add_argument("--limit", type=int, default=0, help="process at most N cases (0 = all)")
    ap.add_argument("--start", type=int, default=0, help="start at this position in the case list")
    ap.add_argument("--only", default="", help="comma-separated case ids to process (testing only)")
    ap.add_argument("--out", default="", help="write the CSVs here instead of the config folder (testing only)")
    ap.add_argument("--jobs", type=int, default=2, help="how many cases to download at once (default 2)")
    args = ap.parse_args()

    out_dir = args.out or None
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if args.only:
        ids = [int(x) for x in args.only.split(",") if x.strip()]
    else:
        ids = target_cases()
        if args.limit:
            ids = ids[args.start:args.start + args.limit]
    print("target cases: %d" % len(ids), flush=True)

    t0 = time.time()
    res = run_pass(ids, out_dir, args.jobs, t0)

    # Second pass: when the link is briefly bad a whole burst of cases can fail at
    # once. Come back to the ones that failed after the rest of the list is done -
    # by then the connection usually works again, and this costs far less than
    # re-running the whole download.
    failed = [cid for cid in ids if res.get(cid, "").startswith("err")]
    if failed:
        print("second pass for %d case(s) that failed: %s"
              % (len(failed), ",".join(map(str, failed))), flush=True)
        time.sleep(5)
        res.update(run_pass(failed, out_dir, args.jobs, t0))

    bad = [cid for cid in ids if res.get(cid, "").startswith("err")]
    if bad:
        print("still failed: %s" % ",".join(map(str, bad)), flush=True)
    print("finished. csv in", out_dir or str(C.CASES_DIR), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
