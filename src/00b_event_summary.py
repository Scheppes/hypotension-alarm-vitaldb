# -*- coding: utf-8 -*-
"""Summarise hypotension events from the per-case CSV files.

Ported faithfully from the project's original ``vitaldb/events.py``: same reading
of ``cases/*.csv`` (columns ``sec`` and ``ART_MBP``), same rule, same output
columns, same writer call.

Rule
----
One event = mean arterial pressure below 65 mmHg for at least 60 consecutive
seconds. A missing value breaks the run (in pandas, NaN is never below 65).
Cases with fewer than 600 seconds of valid MAP are skipped.

Output
------
``event_summary.csv`` with one row per usable case:
``caseid, dur_h, n_events, ev_secs, med_ev_len_s, map_median``.
By default it is written next to the cases folder (the VitalDB folder), which is
where the rest of the pipeline expects it.

Usage (from the repository root)
--------------------------------
    python src/00b_event_summary.py
    python src/00b_event_summary.py --cases D:/tmp/cases --out D:/tmp/event_summary.csv

``--cases`` and ``--out`` exist for the acceptance tests; a normal run needs no
arguments.
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

THR = 65
MIN_DUR = 60


def summarise(cases_dir, out_csv, quiet=False):
    files = sorted(glob.glob(os.path.join(cases_dir, "*.csv")))
    print("files:", len(files), flush=True)

    rows = []
    for i, f in enumerate(files, 1):
        try:
            d = pd.read_csv(f, usecols=["sec", "ART_MBP"])
        except Exception:
            continue
        if "ART_MBP" not in d.columns or d["ART_MBP"].notna().sum() < 600:
            continue
        mbp = d["ART_MBP"].values
        low = mbp < THR                      # NaN compares as False, which breaks a run
        if low.any():
            grp = (low != pd.Series(low).shift().fillna(False).values).cumsum()
            s = pd.Series(low)
            runs = s.groupby(grp).agg(["sum", "first"])
            ev = runs[(runs["first"]) & (runs["sum"] >= MIN_DUR)]
            n_ev = len(ev)
            ev_secs = int(ev["sum"].sum()) if n_ev else 0
            med_len = float(ev["sum"].median()) if n_ev else 0.0
        else:
            n_ev, ev_secs, med_len = 0, 0, 0.0
        valid_secs = int(d["ART_MBP"].notna().sum())
        rows.append({
            "caseid": os.path.basename(f).replace(".csv", ""),
            "dur_h": round(valid_secs / 3600, 2),
            "n_events": n_ev,
            "ev_secs": ev_secs,
            "med_ev_len_s": med_len,
            "map_median": round(float(d["ART_MBP"].median()), 1),
        })
        if i % 500 == 0:
            print("  processed", i, flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    # Keep the writer arguments exactly as in the original (the text format is
    # part of what the tests compare).
    df.to_csv(out_csv, index=False)

    if not quiet:
        print("\n===== summary =====")
        print("usable cases:", len(df))
        print("total anaesthesia hours: %.0f" % df["dur_h"].sum())
        print("total hypotension events:", int(df["n_events"].sum()))
        print("cases with events:", int((df["n_events"] > 0).sum()),
              "(%.1f%%)" % ((df["n_events"] > 0).mean() * 100))
        print("cases without events:", int((df["n_events"] == 0).sum()))
        print("\nevents per case:")
        print(df["n_events"].describe().round(1).to_string())
        print("\nevent density (per hour): %.2f" % (df["n_events"].sum() / df["dur_h"].sum()))
        print("median event length (s): %.0f" % df.loc[df["n_events"] > 0, "med_ev_len_s"].median())
    print("\nwritten to:", out_csv)
    return df


def main():
    ap = argparse.ArgumentParser(description="Summarise hypotension events per case")
    ap.add_argument("--cases", default=str(C.CASES_DIR), help="folder with the per-case CSV files")
    ap.add_argument("--out", default=str(C.EVENT_SUMMARY_CSV), help="where to write event_summary.csv")
    args = ap.parse_args()
    summarise(args.cases, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
