#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""12 - External check on MOVER: replay the frozen blood-pressure comparator.

What this is
------------
The written description reports an external check on MOVER, a US operating-room
database. This script is the one that produces those numbers. It does **not**
retrain anything: it takes the logistic regression on 21 blood-pressure features
that was fitted on the VitalDB training split (``models/lr_map.joblib``, whose
coefficients are also shipped as ``results/phase2_lr_map_coefficients.csv``),
applies it with its medians and its standardisation frozen, and replays our own
evaluation rules on MOVER waveforms.

Everything except the data is reused, not rewritten:

* judgement times, the three exclusion conditions and the event definition come
  from ``config.py`` and are implemented exactly as in ``02_build_features.py``;
* the alarm rule and the true-alarm test are imported from ``05_alarm_sim.py``
  (fixed-type alarms: fire when score >= threshold, then stay silent 600 s);
* the six false-alarm budgets, the 401-point threshold sweep and the tie-break
  rule (most events detected, then fewest false alarms, then higher threshold)
  are the ones fixed in the protocol.

Input
-----
``--cache`` (or the ``MOVER_CACHE`` environment variable) points at a folder of
one ``<case>.npz`` per patient, each holding ``map`` (1 Hz mean arterial pressure
in mmHg, NaN where there was no usable frame), optionally ``hr`` (the same time
axis) and ``t0``. Those files are the output of the optional decoder
``src/12_mover_decode.py``; the waveform package itself is 404 GB and needs site
credentials, so it is neither shipped nor downloaded here.

Run
---
::

    export MOVER_CACHE=/path/to/mover_series          (Windows: set MOVER_CACHE=...)
    python src/12_mover_external.py                    # writes results/mover_external.json
    python src/12_mover_external.py --out /tmp/x.json --bootstrap 0

Exit codes: 0 wrote the JSON, 2 no usable input (with a readable message, no
traceback), 3 the shipped coefficients disagree with the model file.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402  (constants only; same file the pipeline uses)

BUDGETS = config.P3_BUDGETS                       # 0.25, 0.5, 1, 2, 4, 6 per hour
N_QUANTILES = config.P3_N_QUANTILES                # 401
N_BOOT = 1000                                      # patient-level bootstrap, same as phase 3
SEED = 2026
COEF_CSV = ROOT / "results" / "phase2_lr_map_coefficients.csv"
MODEL_PATH = ROOT / "models" / "lr_map.joblib"
PHASE2_CURVE_VAL = ROOT / "results" / "phase2_curve_val.csv"

# Columns of the blood-pressure-only comparator: identical to LR_COLS in
# 06_baselines.py (21 features, all of them statistics of the past 10 minutes).
LR_COLS = ["MAP_w60_mean", "MAP_w60_min", "MAP_w60_std", "MAP_w60_slope",
           "MAP_w180_mean", "MAP_w180_min", "MAP_w180_std", "MAP_w180_slope",
           "MAP_w300_mean", "MAP_w300_min", "MAP_w300_std", "MAP_w300_slope",
           "MAP_w600_mean", "MAP_w600_min", "MAP_w600_std", "MAP_w600_slope",
           "MAP_w600_max", "MAP_cv_w600", "MAP_drop_from_w600",
           "MAP_below70_sec_w600", "MAP_below75_sec_w600"]

# Screening figures from the decoding pass (2026-11-30). They describe the
# archive, not the cache: 15 GB of a 404 GB package were scanned, so they cannot
# be recomputed from the per-case series alone. Written here as a record, and
# overwritten by a manifest if the folder has one.
SCREENING_RECORDED = {
    "patients_scanned": 1992,
    "records_with_waveform": 27991,
    "frames_distributed": 33488527,
    "frames_usable": 1281901,
    "fraction_frames_usable_pct": 3.83,
    "patients_with_usable_ap": 479,
    "fraction_patients_with_usable_ap_pct": 24.0,
    "archive_read_gb": 15,
    "archive_total_gb": 404,
}


def fail(msg, code=2):
    """One readable sentence on stderr, no traceback."""
    print(msg, file=sys.stderr)
    return code


def num(x, digits):
    """Round for the JSON, but write null instead of NaN (NaN is not valid JSON)."""
    x = float(x)
    return round(x, digits) if np.isfinite(x) else None


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SIM = load_module(HERE / "05_alarm_sim.py", "alarm_sim05")


# ---------------------------------------------------------------- events
def event_starts(map_values):
    """Seconds at which MAP first falls below 65 for at least 60 s.

    Same definition as 02_build_features.py: the run has to be strictly below
    the threshold for 60 s or more, and the start is the first low second.
    """
    low = (~np.isnan(map_values)) & (map_values < config.HYPOTENSION_THRESHOLD_MMHG)
    if not low.any():
        return np.empty(0, dtype=np.int64)
    d = np.diff(low.astype(np.int8))
    starts = np.flatnonzero(d == 1) + 1
    ends = np.flatnonzero(d == -1) + 1
    if low[0]:
        starts = np.concatenate(([0], starts))
    if low[-1]:
        ends = np.concatenate((ends, [len(low)]))
    keep = (ends - starts) >= config.EVENT_MIN_DURATION_SEC
    return starts[keep].astype(np.int64)


# ---------------------------------------------------------------- features
def window_features(values, idx):
    """The 21 blood-pressure features at judgement times ``idx`` (seconds).

    Ported line by line from 02_build_features.py (windows of 60/180/300/600 s,
    at least 10 valid points, slope per minute, missing when too few points).
    """
    ok = ~np.isnan(values)
    x = np.where(ok, values, 0.0)
    secf = np.arange(len(values), dtype=np.float64)
    ones = np.concatenate(([0], np.cumsum(ok.astype(np.int64))))
    px = np.concatenate(([0.0], np.cumsum(x)))
    px2 = np.concatenate(([0.0], np.cumsum(x * x)))
    psx = np.concatenate(([0.0], np.cumsum(np.where(ok, secf, 0.0))))
    psxx = np.concatenate(([0.0], np.cumsum(np.where(ok, secf, 0.0) * secf)))
    psxy = np.concatenate(([0.0], np.cumsum(np.where(ok, secf, 0.0) * x)))

    out = {}
    for w in config.WINDOWS_SEC:
        lo = np.maximum(idx - w + 1, 0)
        hi = idx + 1
        cnt = ones[hi] - ones[lo]
        cs = np.where(cnt > 0, cnt, 1)
        s = px[hi] - px[lo]
        q = px2[hi] - px2[lo]
        sx = psx[hi] - psx[lo]
        sxx = psxx[hi] - psxx[lo]
        sxy = psxy[hi] - psxy[lo]
        mean = s / cs
        var = (q - s * s / cs) / np.maximum(cs - 1, 1)
        std = np.sqrt(np.maximum(var, 0.0))
        num = cs * sxy - sx * s
        den = cs * sxx - sx * sx
        slope = np.where(den != 0, num / np.where(den != 0, den, 1.0), np.nan) \
            * config.SLOPE_TO_PER_MINUTE
        good = cnt >= config.MIN_POINTS_IN_WINDOW
        for nm, arr in (("mean", mean), ("std", std), ("slope", slope)):
            arr = np.asarray(arr, dtype=float).copy()
            arr[~good] = np.nan
            out["MAP_w%d_%s" % (w, nm)] = arr
        mn = np.full(len(idx), np.nan)
        mx = np.full(len(idx), np.nan)
        for k, i in enumerate(idx):
            seg = values[max(0, i - w + 1):i + 1]
            seg = seg[~np.isnan(seg)]
            if len(seg) >= config.MIN_POINTS_IN_WINDOW:
                mn[k] = seg.min()
                mx[k] = seg.max()
        out["MAP_w%d_min" % w] = mn
        if w == 600:
            out["MAP_w600_max"] = mx

    m600 = out["MAP_w600_mean"]
    out["MAP_cv_w600"] = np.where((~np.isnan(m600)) & (m600 > 0),
                                  out["MAP_w600_std"] / m600, np.nan)
    out["MAP_drop_from_w600"] = out["MAP_w60_mean"] - m600
    for tag, level in (("70", 70.0), ("75", 75.0)):
        below = ((~np.isnan(values)) & (values < level)).astype(np.int64)
        cb = np.concatenate(([0], np.cumsum(below)))
        lo = np.maximum(idx - 600 + 1, 0)
        out["MAP_below%s_sec_w600" % tag] = (cb[idx + 1] - cb[lo]).astype(float)
    return out


def build_cases(series):
    """Per patient: judgement times, features, label and event starts.

    The three exclusion conditions are those of the protocol: (a) fewer than 300
    valid seconds in the preceding 10 minutes, (b) fewer than 300 seconds of
    record left after the judgement, (c) MAP already below 65 at that moment.
    """
    cases = []
    ex = {"candidates": 0, "excluded_a": 0, "excluded_b": 0, "excluded_c": 0, "kept": 0}
    for s in series:
        v = s["map"]
        sec = np.arange(len(v), dtype=np.int64)
        starts = event_starts(v)
        valid = ~np.isnan(v)
        if valid.sum() < config.BASELINE_MIN_VALID:
            continue
        last_valid = int(sec[valid].max())
        cand = np.arange(config.CANDIDATE_FIRST_SEC, int(sec[-1]) + 1,
                         config.CANDIDATE_STEP_SEC, dtype=np.int64)
        if len(cand) == 0:
            continue
        pref = np.concatenate(([0], np.cumsum(valid.astype(np.int64))))
        lo = np.maximum(cand - config.INPUT_WINDOW_SEC + 1, 0)
        n_valid_in = pref[cand + 1] - pref[lo]
        v_at_t = v[cand]
        bad_a = n_valid_in < config.INPUT_MIN_VALID_SEC
        bad_b = (~bad_a) & ((last_valid - cand) < config.MIN_REMAINING_SEC)
        bad_c = (~bad_a) & (~bad_b) & (~np.isnan(v_at_t)) & (v_at_t < config.MIN_MAP_AT_T)
        keep = ~(bad_a | bad_b | bad_c)
        ex["candidates"] += len(cand)
        ex["excluded_a"] += int(bad_a.sum())
        ex["excluded_b"] += int(bad_b.sum())
        ex["excluded_c"] += int(bad_c.sum())
        ex["kept"] += int(keep.sum())
        if keep.sum() == 0:
            continue
        t = cand[keep]
        y = (np.searchsorted(starts, t + config.HORIZON_SEC, side="right")
             > np.searchsorted(starts, t, side="right")).astype(int)
        cases.append({"case": s["case"], "t": t, "feat": window_features(v, t),
                      "y": y, "starts": starts, "hours": s["n_valid"] / 3600.0})
    return cases, ex


# ---------------------------------------------------------------- scoring
def check_coefficients():
    """The shipped CSV and the shipped model must agree, or we stop.

    Returns the maximum absolute difference and the CSV fingerprint. Both are
    written into the provenance block, so a reader can see that the numbers come
    from the frozen coefficient file rather than from a refit.
    """
    import joblib
    d = joblib.load(MODEL_PATH)
    csv = np.loadtxt(COEF_CSV, delimiter=",", skiprows=1, usecols=(1,))
    order = {}
    with open(COEF_CSV, encoding="utf-8") as f:
        next(f)
        for i, line in enumerate(f):
            order[line.split(",")[0]] = i
    coef = np.array([d["model"].coef_[0][list(d["columns"]).index(k)] for k in order])
    csv_in_order = np.array([csv[order[k]] for k in order])
    diff = float(np.max(np.abs(coef - csv_in_order)))
    sha = hashlib.sha256(COEF_CSV.read_bytes()).hexdigest()
    return d, diff, sha


def score_frozen(cases, bundle):
    """Score every judgement time with the frozen model.

    Missing features take the training medians, then the training mean and
    standard deviation are applied - both read from the joblib, never refitted.
    """
    cols = bundle["columns"]
    med, mu, sd = bundle["median"], bundle["mean"], bundle["std"]
    clf = bundle["model"]
    for c in cases:
        x = np.column_stack([c["feat"][k] for k in cols])
        x = np.where(np.isnan(x), med, x)
        z = (x - mu) / np.where(sd == 0, 1.0, sd)
        c["score"] = clf.predict_proba(z)[:, 1]


# ---------------------------------------------------------------- sweep
def summarize(groups, hours):
    n_false = n_ev = n_det = 0
    leads = []
    for g in groups:
        r = SIM.simulate_alarms(g["t"], g["score"], g["starts"], g["tau"], mode="fixed")
        n_false += r["n_false"]
        n_ev += r["n_events"]
        n_det += r["n_detected"]
        leads.extend(d["lead_sec"] for d in r["detected"])
    return {"false_alarms_per_hour": n_false / hours if hours else float("nan"),
            "n_false": n_false, "n_events": n_ev, "n_detected": n_det,
            "detection_rate": n_det / n_ev if n_ev else float("nan"),
            "median_lead_min": float(np.median(leads) / 60.0) if leads else float("nan")}


def sweep(groups, hours):
    finite = np.concatenate([g["score"][np.isfinite(g["score"])] for g in groups])
    q = np.quantile(finite, np.linspace(0.0, 1.0, N_QUANTILES))
    taus = np.unique(np.concatenate([q, [float(finite.min() - 1.0)]]))
    rows = []
    for tau in taus.tolist():
        for g in groups:
            g["tau"] = tau
        rows.append(summarize(groups, hours))
    return taus, rows


def pick(taus, rows, budget):
    """Most events within the budget; ties to fewer false alarms, then higher tau."""
    best_key, best = None, (None, None)
    for tau, s in zip(taus.tolist(), rows):
        if s["false_alarms_per_hour"] <= budget + 1e-9:
            key = (s["n_detected"], -s["n_false"], float(tau))
            if best_key is None or key > best_key:
                best_key, best = key, (float(tau), s)
    return best


def bootstrap(groups, hours, boot, seed=SEED):
    """95% interval from resampling patients (not judgement times), as in phase 3.

    The generator is seeded for every call, so each budget gets the same draw
    sequence and the result does not depend on the order the budgets are run in.
    """
    if boot <= 0:
        return None
    rng = np.random.default_rng(seed)
    n = len(groups)
    det, fa = [], []
    for k in range(boot):
        d = e = f = 0
        hrs = 0.0
        for i in rng.integers(0, n, n):
            g = groups[i]
            r = SIM.simulate_alarms(g["t"], g["score"], g["starts"], g["tau"], mode="fixed")
            d += r["n_detected"]
            e += r["n_events"]
            f += r["n_false"]
            hrs += g["hours"]
        det.append(d / e if e else np.nan)
        fa.append(f / hrs if hrs else np.nan)
        if (k + 1) % 200 == 0:
            print("    bootstrap %d/%d" % (k + 1, boot), file=sys.stderr)
    a, b = np.array(det), np.array(fa)
    return {"detection_rate_pct": [round(100 * float(np.nanpercentile(a, 2.5)), 2),
                                   round(100 * float(np.nanpercentile(a, 97.5)), 2)],
            "false_alarms_per_hour": [round(float(np.nanpercentile(b, 2.5)), 3),
                                      round(float(np.nanpercentile(b, 97.5)), 3)]}


# ---------------------------------------------------------------- reference
def validation_reference():
    """The same comparator on the internal validation split (frozen table)."""
    import csv as _csv
    rows = []
    with open(PHASE2_CURVE_VAL, encoding="utf-8", newline="") as f:
        for r in _csv.DictReader(f):
            if r["mode"] == "fixed" and r["model"] == "lr_map":
                rows.append((float(r["budget"]), float(r["detection_rate"])))
    rows.sort()
    return {"source": "results/phase2_curve_val.csv (mode=fixed, model=lr_map)",
            "budgets": [b for b, _ in rows],
            "detection_rate_pct": [round(100 * v, 2) for _, v in rows]}


def load_cache(folder, limit=0):
    """Read every <case>.npz that holds a 1 Hz pressure trace.

    The series files also carry a heart-rate array; the comparator here is
    blood-pressure-only, so it is not read.
    """
    files = sorted(folder.glob("*.npz"))
    if limit:
        files = files[:limit]
    series = []
    for p in files:
        with np.load(p, allow_pickle=False) as d:
            if "map" not in d.files:
                continue
            m = np.asarray(d["map"], dtype=float)
            t0 = float(d["t0"]) if "t0" in d.files else float("nan")
        n_valid = int(np.sum(~np.isnan(m)))
        if n_valid < config.BASELINE_MIN_VALID:
            continue
        series.append({"case": p.stem, "map": m, "n_valid": n_valid, "t0": t0})
    return series, files


def cache_fingerprint(files):
    """A listing fingerprint: names are hashed, no patient identifiers leave here."""
    h = hashlib.sha256()
    total = 0
    for p in files:
        st = p.stat()
        total += st.st_size
        h.update(("%s:%d\n" % (p.name, st.st_size)).encode("utf-8"))
    return {"n_files": len(files), "bytes": total, "listing_sha256": h.hexdigest()}


def git_head():
    """Short commit hash of the working copy, or None outside a git tree."""
    import subprocess
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None
    except Exception:
        return None


def screening_block(folder):
    """The screening figures: from the decoder's manifest if there is one."""
    man = folder / "manifest.json"
    if man.exists():
        try:
            d = json.loads(man.read_text(encoding="utf-8"))
            d["source"] = "manifest.json in the cache folder (from the decoding pass)"
            return d
        except Exception:
            pass
    d = dict(SCREENING_RECORDED)
    d["source"] = ("recorded from the decoding pass of 2026-11-30; the archive itself "
                   "is not shipped, so these describe the package, not this folder")
    return d


# ---------------------------------------------------------------- main
def run(folder, out_path, subset_folder=None, boot=N_BOOT, limit=0):
    t_start = time.time()
    bundle, coef_diff, coef_sha = check_coefficients()
    if coef_diff > 1e-9:
        return fail("The shipped coefficients (results/phase2_lr_map_coefficients.csv) "
                    "disagree with models/lr_map.joblib by %.3g. Refusing to run: one of "
                    "the two frozen files has been edited." % coef_diff, 3)
    if len(bundle["columns"]) != len(LR_COLS):
        return fail("models/lr_map.joblib holds %d columns, expected %d."
                    % (len(bundle["columns"]), len(LR_COLS)), 3)

    series, files = load_cache(folder, limit)
    if not series:
        return fail("No usable series in %s. Each file must be a <case>.npz with a "
                    "'map' array at 1 Hz holding at least %d valid seconds."
                    % (folder, config.BASELINE_MIN_VALID), 2)

    cases, ex = build_cases(series)
    if not cases:
        return fail("Read %d series from %s but none had a legal judgement time."
                    % (len(series), folder), 2)

    hours = sum(c["hours"] for c in cases)
    n_events = sum(len(c["starts"]) for c in cases)
    n_judge = sum(len(c["t"]) for c in cases)
    score_frozen(cases, bundle)

    groups = [{"case": c["case"], "t": c["t"], "score": np.asarray(c["score"], dtype=float),
               "starts": c["starts"], "tau": 0.0, "hours": c["hours"]} for c in cases]
    taus, rows = sweep(groups, hours)

    rng_note = "one seeded generator per budget, same draws at every budget"
    budgets = []
    for b in BUDGETS:
        tau, s = pick(taus, rows, b)
        if tau is None:
            continue
        for g in groups:
            g["tau"] = tau
        ci = bootstrap(groups, hours, boot)
        row = {"budget_per_hour": b,
               "threshold": num(tau, 6),
               "detection_rate": num(s["detection_rate"], 6),
               "detection_rate_pct": num(100 * s["detection_rate"], 2),
               "n_detected": int(s["n_detected"]),
               "n_events": int(s["n_events"]),
               "false_alarms_per_hour": num(s["false_alarms_per_hour"], 4),
               "n_false_alarms": int(s["n_false"]),
               "median_lead_min": num(s["median_lead_min"], 3)}
        if ci:
            row["ci95_patients"] = ci
        budgets.append(row)

    # Current practice (1-minute mean below 65) on the same cohort, for contrast.
    for g, c in zip(groups, cases):
        s = -np.asarray(c["feat"]["MAP_w60_mean"], dtype=float)
        g["score"] = np.where(np.isnan(s), -np.inf, s)
        g["tau"] = -float(config.HYPOTENSION_THRESHOLD_MMHG)
    cur = summarize(groups, hours)

    result = {
        "what": "external check on MOVER: the frozen blood-pressure-only comparator "
                "(lr_map, 21 features) replayed under the protocol's rules",
        "rules": {"judgement_from_sec": config.CANDIDATE_FIRST_SEC,
                  "judgement_step_sec": config.CANDIDATE_STEP_SEC,
                  "input_window_sec": config.INPUT_WINDOW_SEC,
                  "input_min_valid_sec": config.INPUT_MIN_VALID_SEC,
                  "min_remaining_sec": config.MIN_REMAINING_SEC,
                  "event_threshold_mmhg": config.HYPOTENSION_THRESHOLD_MMHG,
                  "event_min_duration_sec": config.EVENT_MIN_DURATION_SEC,
                  "horizon_sec": config.HORIZON_SEC,
                  "refractory_sec": 600,
                  "true_window_sec": 300,
                  "budgets_per_hour": list(BUDGETS),
                  "threshold_sweep_points": N_QUANTILES},
        "n_patients": len(cases),
        "n_series_in_cache": len(series),
        "hours": round(hours, 4),
        "events": int(n_events),
        "judgement_times": int(n_judge),
        "exclusions": ex,
        "budgets": budgets,
        "current_practice": {
            "rule": "alarm when the 1-minute mean MAP is below 65 mmHg",
            "detection_rate_pct": num(100 * cur["detection_rate"], 2),
            "n_detected": int(cur["n_detected"]),
            "false_alarms_per_hour": num(cur["false_alarms_per_hour"], 4),
            "median_lead_min": num(cur["median_lead_min"], 3)},
        "validation_reference": validation_reference(),
        "screening": screening_block(folder),
        "sensitivity_101_cases": None,
        "provenance": {
            "coefficients_csv": {"path": "results/phase2_lr_map_coefficients.csv",
                                 "sha256": coef_sha,
                                 "max_abs_diff_vs_joblib": coef_diff},
            "model_file": {"path": "models/lr_map.joblib", "n_features": len(bundle["columns"]),
                           "refit": False},
            "cache": cache_fingerprint(files),
            "bootstrap": {"replicates": int(boot), "seed": SEED, "unit": "patient",
                          "note": rng_note},
            "run": {"seconds": None, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
            "environment": {"python": platform.python_version(),
                            "numpy": np.__version__,
                            "platform": platform.platform(),
                            "git_head": git_head()}},
    }

    # Sensitivity: rerun on the subset that passed every decoding criterion.
    if subset_folder is not None:
        sub_series, _ = load_cache(subset_folder, limit)
        sub_cases, _ = build_cases(sub_series)
        if sub_cases:
            sub_hours = sum(c["hours"] for c in sub_cases)
            score_frozen(sub_cases, bundle)
            sub_groups = [{"case": c["case"], "t": c["t"],
                           "score": np.asarray(c["score"], dtype=float),
                           "starts": c["starts"], "tau": 0.0, "hours": c["hours"]}
                          for c in sub_cases]
            sub_taus, sub_rows = sweep(sub_groups, sub_hours)
            pct, diff = [], []
            for b in BUDGETS:
                tau, s = pick(sub_taus, sub_rows, b)
                pct.append(round(100 * float(s["detection_rate"]), 2))
                main = [r for r in budgets if r["budget_per_hour"] == b]
                diff.append(round(pct[-1] - main[0]["detection_rate_pct"], 2) if main else None)
            result["sensitivity_101_cases"] = {
                "n_cases": len(sub_cases), "hours": round(sub_hours, 4),
                "events": int(sum(len(c["starts"]) for c in sub_cases)),
                "selection": "every patient that passed all four decoding criteria",
                "detection_rate_pct": pct,
                "difference_vs_full_cohort_pp": diff,
                "difference_at_budget_1_pp": diff[2],
                "maximum_difference_pp": max(abs(x) for x in diff),
                "note": "the written description quotes the budget-1 difference (0.6 pp)"}

    result["provenance"]["run"]["seconds"] = round(time.time() - t_start, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # bytes, not text: the shipped JSON must be byte-identical on Windows and Linux
    out_path.write_bytes((json.dumps(result, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))

    def show(v, spec):
        return "n/a" if v is None else spec % v

    print("MOVER replay: %d patients, %.1f hours, %d events, %d judgement times"
          % (len(cases), hours, n_events, n_judge))
    for r in budgets:
        print("  budget %-4s -> detected %s (%d/%d), %s false alarms/h, median lead %s min"
              % (r["budget_per_hour"], show(r["detection_rate_pct"], "%.2f%%"),
                 r["n_detected"], r["n_events"],
                 show(r["false_alarms_per_hour"], "%.3f"),
                 show(r["median_lead_min"], "%.2f")))
    print("Wrote %s in %.1f s" % (out_path, time.time() - t_start))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Replay the frozen blood-pressure comparator on MOVER "
                    "waveforms and write the external-check JSON.",
        epilog="The waveform package is not shipped: decode it first with "
               "src/12_mover_decode.py, or point --cache at an existing folder "
               "of <case>.npz series.")
    ap.add_argument("--cache", default=os.environ.get("MOVER_CACHE"),
                    help="folder of <case>.npz series (default: $MOVER_CACHE)")
    ap.add_argument("--out", default=str(ROOT / "results" / "mover_external.json"),
                    help="output JSON (default: results/mover_external.json)")
    ap.add_argument("--subset", default=None,
                    help="optional folder of the subset that passed every decoding "
                         "criterion; adds the sensitivity analysis")
    ap.add_argument("--bootstrap", type=int, default=N_BOOT,
                    help="patient-level bootstrap replicates for the 95 percent intervals "
                         "(0 turns them off; default 1000)")
    ap.add_argument("--limit-series", type=int, default=0,
                    help="use only the first N series (debugging; default all)")
    a = ap.parse_args(argv)

    if not a.cache:
        return fail("No MOVER series to read: pass --cache <folder> or set the "
                    "MOVER_CACHE environment variable.\n"
                    "The folder must hold one <case>.npz per patient (a 'map' array at "
                    "1 Hz); src/12_mover_decode.py makes them from the MOVER waveform "
                    "package, which is not redistributed here (see the README).", 2)
    folder = Path(a.cache).expanduser()
    if not folder.is_dir():
        return fail("--cache %s is not a folder." % folder, 2)
    if not any(folder.glob("*.npz")):
        return fail("--cache %s holds no <case>.npz files (looked for *.npz).\n"
                    "Decode the MOVER package first with src/12_mover_decode.py, or "
                    "point --cache at the folder that already holds the series."
                    % folder, 2)
    subset = Path(a.subset).expanduser() if a.subset else None
    if subset is not None and not subset.is_dir():
        return fail("--subset %s is not a folder." % subset, 2)
    return run(folder, Path(a.out), subset, a.bootstrap, a.limit_series)


if __name__ == "__main__":
    sys.exit(main())
