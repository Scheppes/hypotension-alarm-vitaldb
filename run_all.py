# -*- coding: utf-8 -*-
"""One command that rebuilds every shipped number from the raw VitalDB CSV files.

What it does
------------
Runs the whole pipeline in order - download, event summary, patient split,
feature table, phase-1 checks, the two dirty-case repairs, the alarm self-test,
the three comparators, the main model, the held-out evaluation, the two audits,
the demo page and the zoom figure - and then checks that nothing unexpected
changed in the working tree. The fingerprint of the rebuilt feature table is
compared with the shipped one column by column.

Where to run it
---------------
**In a fresh clone only.** The first thing it does is refuse to start unless
``git rev-parse --is-inside-work-tree`` succeeds and ``git status`` is clean; both
are true in a fresh clone and false in the working copy where the results were
made. This matters because the pipeline overwrites the shipped tables: running it
in the main working copy would replace files that must stay frozen.

Setup, in the folder that contains the clone::

    python -m venv .venv
    .venv\\Scripts\\activate
    python -m pip install -r requirements.txt
    python run_all.py --check          # versions, data folder, disk space; writes nothing
    python run_all.py                  # the whole pipeline

The raw data must sit next to the clone: ``<parent>/vitaldb/cases/*.csv`` (see the
README; ``src/00_fetch_vitaldb.py`` downloads them). Existing CSV files are
skipped, so a second run only redoes the computation.

Options
-------
``--check``
    Read-only checks: Python version, the six package versions against
    ``requirements.txt``, how many ``*.csv`` files are in ``../vitaldb/cases``
    (files directly in that folder, sub-folders are not counted), and free disk
    space. Exit code 0 or 1. Works in any folder, including the main working copy.
``--from-step NAME``
    Start at this step (debugging).
``--only a,b,c``
    Run only these steps (debugging). Names are the ones printed in the log.

Each step's return code and duration are recorded; the first non-zero return code
stops the run. At the end ``reports/run_all_summary.json`` records the steps, the
fingerprint check, the held-out re-derivation, and the list of files that changed.

Files that are allowed to change, and why
-----------------------------------------
* ``models/gbt_main.joblib``, ``models/gbt_case_split.joblib``, ``models/lr_map.joblib``:
  the models are refitted, and a serialised scikit-learn object can differ byte for
  byte between runs even when the fitted parameters are identical. That they are
  still the *same* models is proven by the tables they produce: every
  ``results/phase2_*`` and ``results/phase3_*`` table must stay byte-identical.
* ``results/phase4/a_split_case.json``: it records the SHA-256 of the refit
  case-split model, which differs for the same reason.
* ``results/phase3_frozen.json``: it carries a ``frozen_at`` timestamp and the
  SHA-256 of the new model file.
* ``models/gbt_main.json``: it records the SHA-256 of the refitted ``gbt_main.joblib``
  (``source_sha256``). The exported trees, thresholds and preprocessing constants are
  byte-identical; only that hash moves with the joblib. Found by the first full rerun
  after ``export_model_js`` was added to the chain (2026-12-04).
* ``demo/index.html``: its embedded ``data_version`` is that same timestamp, and its
  embedded model carries that same ``source_sha256``.
* ``data/data_dictionary.md``: its header states how many minutes the feature build
  took.
* ``reports/phase*_checks.json`` and ``reports/fix_two_cases.json``: they carry
  timestamps and measured durations.
* ``results/*.png``: matplotlib rendering can differ slightly with fonts.

Every one of these is a timestamp or a hash of a refitted object; none of them is a
reported number. Anything else that changes is a failure: it means the pipeline no
longer reproduces the shipped tables.
"""
import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
REQUIREMENTS = REPO / "requirements.txt"
PKGS = ["pandas", "numpy", "pyarrow", "scikit-learn", "matplotlib", "joblib"]
PY_EXPECT = (3, 13)
DATA_CASES = REPO.parent / "vitaldb" / "cases"
SUMMARY = REPO / "reports" / "run_all_summary.json"
HOLD = REPO / "results" / "phase3_test_record.json.__hold__"
NEW_RECORD_COPY = REPO / "reports" / "run_all_test_record.json"

ALLOWED_EXACT = {"models/gbt_main.joblib", "models/gbt_main.json", "models/gbt_case_split.joblib", "models/lr_map.joblib",
                 "results/phase3_frozen.json", "results/phase4/a_split_case.json", "demo/index.html",
                 "data/data_dictionary.md", "reports/fix_two_cases.json"}
ALLOWED_RE = re.compile(r"^reports/phase\d+[a-z]?_checks\.json$|^results/[^/]+\.png$")

RECORD_FIELDS = ["detection_rate_b2", "false_alarms_per_hour_b2", "envelope_b2", "n_rows", "n_cases",
                 "n_subjects", "n_events", "hours", "cohort"]


# ---------------------------------------------------------------- helpers
def pg(msg):
    print(msg, flush=True)


def allowed_dirty(p):
    p = str(p).replace("\\", "/")
    return p in ALLOWED_EXACT or bool(ALLOWED_RE.match(p))


def git(*args):
    # GIT_OPTIONAL_LOCKS lets `git status` write the refreshed index. Without it,
    # a file whose content is unchanged but whose timestamp moved (which happens
    # on Windows after a script rewrites it) keeps showing up as modified.
    env = dict(os.environ)
    env["GIT_OPTIONAL_LOCKS"] = "1"
    r = subprocess.run(["git"] + list(args), cwd=str(REPO), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       env=env)
    return r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")


def porcelain_paths(text):
    """git status --porcelain -> [(status, path)] with forward slashes."""
    out = []
    for ln in text.splitlines():
        if not ln.strip():
            continue
        status, p = ln[:2], ln[3:].strip()
        if " -> " in p:
            p = p.split(" -> ", 1)[1]
        if len(p) >= 2 and p[0] == p[-1] == '"':
            p = p[1:-1]
        if p:
            out.append((status, p.replace("\\", "/")))
    return out


def run_script(rel, args=()):
    cmd = [sys.executable, str(REPO / rel)] + [str(a) for a in args]
    pg("  $ " + " ".join(os.path.basename(c) if i else c for i, c in enumerate(cmd)))
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(REPO))
    return r.returncode, round(time.time() - t0, 1)


def close(a, b, tol=1e-9):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return False, "keys differ: %s" % sorted(set(a) ^ set(b))[:6]
        for k in a:
            ok, why = close(a[k], b[k], tol)
            if not ok:
                return False, "%s.%s" % (k, why)
        return True, ""
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False, "length %d vs %d" % (len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            ok, why = close(x, y, tol)
            if not ok:
                return False, "[%d].%s" % (i, why)
        return True, ""
    if isinstance(a, bool) or isinstance(b, bool):
        return (a is b), "%r vs %r" % (a, b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return (abs(float(a) - float(b)) <= tol), "%r vs %r" % (a, b)
    return (a == b), "%r vs %r" % (a, b)


def load_requirements():
    out = {}
    for ln in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z0-9_.\-]+)\s*==\s*([A-Za-z0-9_.+]+)\s*$", s)
        if m:
            out[m.group(1).lower().replace("_", "-")] = m.group(2)
    return out


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- --check
def check():
    ok = True
    pg("=" * 72)
    pg("  run_all.py --check (read-only)")
    pg("=" * 72)

    ver = "%d.%d.%d" % sys.version_info[:3]
    good = sys.version_info[:2] == PY_EXPECT
    ok &= good
    pg("  Python %-10s %s (expected %d.%d.x)" % (ver, "OK" if good else "MISMATCH", *PY_EXPECT))

    want = load_requirements()
    try:
        import importlib.metadata as md
        have = {p: md.version(p) for p in PKGS}
    except Exception as e:
        have = {}
        pg("  packages: cannot read installed versions (%s)" % e)
        ok = False
    for p in PKGS:
        good = have.get(p) == want.get(p)
        ok &= good
        pg("  %-13s installed %-10s requirements %-10s %s"
           % (p, have.get(p, "?"), want.get(p, "?"), "OK" if good else "MISMATCH"))

    n = 0
    if DATA_CASES.is_dir():
        n = sum(1 for f in os.listdir(DATA_CASES) if f.lower().endswith(".csv"))
        pg("  raw data     %d CSV files in %s" % (n, DATA_CASES))
        if n < 3000:
            pg("                 warning: a full run needs the whole cohort (3,724 files, of which 3,508 usable)")
    else:
        pg("  raw data     NOT FOUND: %s" % DATA_CASES)
        pg("                 download it with: python src/00_fetch_vitaldb.py")
        ok = False

    try:
        total, used, free = shutil.disk_usage(str(REPO))
        gb = free / float(1 << 30)
        pg("  disk         %.1f GB free on the repository drive (a full run needs about 3.5 GB)" % gb)
        if gb < 3.0:
            ok = False
    except OSError as e:
        pg("  disk         cannot read free space (%s)" % e)

    pg("")
    pg("  result: %s" % ("ready to run" if ok else "NOT ready - see the lines above"))
    return 0 if ok else 1


# ---------------------------------------------------------------- guard
def guard():
    rc, out, err = git("rev-parse", "--is-inside-work-tree")
    if rc != 0 or out.strip() != "true":
        return ("refusing to run: this is not a git working tree.\n"
                "run_all.py must be run in a fresh clone, not in the main working copy.")
    rc, out, err = git("status", "--porcelain")
    if rc != 0 or out.strip():
        return ("refusing to run: the working tree is not clean.\n"
                "This must be a fresh temporary clone, not the main working copy;\n"
                "the pipeline overwrites the shipped tables, so it is only safe there.\n"
                "Uncommitted files:\n" + out.strip()[:600])
    return None


# ---------------------------------------------------------------- steps
def step_fingerprint():
    t0 = time.time()
    fp = load_module("features_fingerprint", REPO / "src" / "features_fingerprint.py")
    mine = fp.fingerprint(str(REPO / "data" / "features.parquet"))
    ref_path = REPO / "data" / "features_fingerprint.json"
    if not ref_path.exists():
        pg("  fingerprint: the reference file data/features_fingerprint.json is missing")
        return 1, round(time.time() - t0, 1), False, ["missing reference file"]
    theirs = json.loads(ref_path.read_text(encoding="utf-8"))
    bad = fp.compare(theirs, mine)
    if bad:
        pg("  fingerprint MISMATCH:")
        for b in bad[:10]:
            pg("    - " + b)
    else:
        pg("  fingerprint OK: %d rows x %d columns, sha256 %s"
           % (mine["n_rows"], mine["n_cols"], mine["sha256"][:16]))
    return (0 if not bad else 1), round(time.time() - t0, 1), (not bad), bad


def step_test_record():
    """Re-derive the held-out record at the frozen thresholds; compare; put the old one back."""
    t0 = time.time()
    rec = REPO / "results" / "phase3_test_record.json"
    if not rec.exists():
        pg("  the shipped record results/phase3_test_record.json is missing - cannot re-derive anything")
        return 1, round(time.time() - t0, 1), False, ["missing shipped record"]
    if HOLD.exists():
        HOLD.unlink()
    rec.replace(HOLD)
    rc, bad, detail = 1, True, ["the script did not get to write a new record"]
    try:
        rc, _sec = run_script("src/07_phase3_test.py")
        if rc == 0 and rec.exists():
            new = json.loads(rec.read_text(encoding="utf-8"))
            old = json.loads(HOLD.read_text(encoding="utf-8"))
            shutil.copyfile(rec, NEW_RECORD_COPY)
            detail = []
            for k in RECORD_FIELDS:
                if k not in new or k not in old:
                    detail.append("%s: missing on one side" % k)
                    continue
                ok, why = close(old[k], new[k])
                if not ok:
                    detail.append("%s: %s" % (k, why))
            bad = bool(detail)
            if bad:
                pg("  the re-derived record does NOT match:")
                for d in detail[:10]:
                    pg("    - " + d)
            else:
                pg("  the re-derived held-out record matches the shipped one (%d fields, tolerance 1e-9)"
                   % len(RECORD_FIELDS))
        elif rc != 0:
            detail = ["src/07_phase3_test.py returned %d" % rc]
    finally:
        if rec.exists():
            rec.unlink()
        HOLD.replace(rec)
        pg("  the shipped record is back in place")
    return rc, round(time.time() - t0, 1), (not bad and rc == 0), detail


def step_wrapup():
    t0 = time.time()
    # Refresh the index first: on Windows a file can keep identical content but get
    # a new timestamp, and without this `git status` sometimes reports it as
    # modified even though `git diff` shows nothing. --refresh re-hashes such files
    # and only keeps the ones whose content really changed.
    git("update-index", "--refresh")
    rc, out, err = git("status", "--porcelain")
    entries = porcelain_paths(out)
    dirty = [p for s, p in entries if s != "??"]
    untracked = [p for s, p in entries if s == "??"]
    unexpected = [p for p in dirty if not allowed_dirty(p)] + [p for p in untracked if not allowed_dirty(p)]
    pg("  changed files: %d (%d modified, %d untracked)" % (len(dirty) + len(untracked), len(dirty), len(untracked)))
    for p in dirty:
        pg("    %s %s" % ("ok " if allowed_dirty(p) else "!! ", p))
    for p in untracked:
        pg("    %s %s (untracked)" % ("ok " if allowed_dirty(p) else "!! ", p))
    if unexpected:
        pg("  UNEXPECTED CHANGES (the pipeline no longer reproduces the shipped tables):")
        for p in unexpected:
            pg("    - " + p)
    return (0 if not unexpected else 1), round(time.time() - t0, 1), unexpected


STEPS = [
    ("00_fetch_vitaldb", lambda: run_script("src/00_fetch_vitaldb.py") + (None,)),
    ("00b_event_summary", lambda: run_script("src/00b_event_summary.py") + (None,)),
    ("01_split_patients", lambda: run_script("src/01_split_patients.py") + (None,)),
    ("02_build_features", lambda: run_script("src/02_build_features.py") + (None,)),
    ("03_check_phase1", lambda: run_script("src/03_check_phase1.py") + (None,)),
    ("04_fix_two_cases", lambda: run_script("src/04_fix_two_cases.py") + (None,)),
    ("05_alarm_sim --selftest", lambda: run_script("src/05_alarm_sim.py", ["--selftest"]) + (None,)),
    ("06_baselines", lambda: run_script("src/06_baselines.py") + (None,)),
    ("07_phase3_train", lambda: run_script("src/07_phase3_train.py") + (None,)),
    ("fingerprint", step_fingerprint),
    ("07_phase3_test (re-derive)", step_test_record),
    ("08a_phase4_audit", lambda: run_script("src/08a_phase4_audit.py") + (None,)),
    ("08b_phase4_audit", lambda: run_script("src/08b_phase4_audit.py") + (None,)),
    ("export_model_js", lambda: run_script("src/export_model_js.py") + (None,)),
    ("09_demo_page", lambda: run_script("src/09_demo_page.py") + (None,)),
    ("11_zoom_figure", lambda: run_script("src/11_zoom_figure.py") + (None,)),
    ("written_description", lambda: run_script("src/written_description.py") + (None,)),
    ("wrap-up", step_wrapup),
]


def run(selected_names):
    t_all = time.time()
    steps_log = []
    fp_ok, rec_ok = False, False
    unexpected = []
    ok = True
    pg("=" * 72)
    pg("  run_all.py - full pipeline in %s" % REPO)
    pg("  interpreter: %s" % sys.executable)
    pg("=" * 72)
    for name, fn in STEPS:
        if selected_names is not None and name not in selected_names:
            continue
        pg("")
        pg("[step] " + name)
        t0 = time.time()
        res = fn()
        rc, sec = res[0], res[1]
        if name in ("00_fetch_vitaldb", "00b_event_summary", "01_split_patients", "02_build_features",
                    "03_check_phase1", "04_fix_two_cases", "05_alarm_sim --selftest", "06_baselines",
                    "07_phase3_train", "08a_phase4_audit", "08b_phase4_audit", "09_demo_page", "11_zoom_figure"):
            sec = res[1] if isinstance(res[1], float) else round(time.time() - t0, 1)
        steps_log.append({"name": name, "returncode": int(rc), "seconds": float(sec)})
        pg("[step] %s -> return code %d, %.1f s" % (name, rc, sec))
        if name == "fingerprint":
            fp_ok = bool(res[2])
        if name == "07_phase3_test (re-derive)":
            rec_ok = bool(res[2])
        if name == "wrap-up":
            unexpected = list(res[2] or [])
        if rc != 0:
            pg("")
            pg("  stopped at step %s (return code %d)" % (name, rc))
            ok = False
            break
    total = round(time.time() - t_all, 1)
    summary = {"finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "repo": str(REPO),
               "python": "%d.%d.%d" % sys.version_info[:3], "executable": sys.executable,
               "steps": steps_log, "features_fingerprint_ok": fp_ok, "test_record_match": rec_ok,
               "dirty_files": [], "untracked_not_ignored": [], "unexpected_changes": unexpected,
               "ok": bool(ok and fp_ok and rec_ok and not unexpected), "compute_seconds": total}
    rc, out, _err = git("status", "--porcelain")
    entries = porcelain_paths(out)
    summary["dirty_files"] = [p for s, p in entries if s != "??"]
    summary["untracked_not_ignored"] = [p for s, p in entries if s == "??"]
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pg("")
    pg("=" * 72)
    pg("  done in %.1f s (%.1f min); summary: %s" % (total, total / 60.0, SUMMARY))
    pg("  fingerprint %s, held-out record %s, unexpected changes %d"
       % ("OK" if fp_ok else "FAILED", "match" if rec_ok else "MISMATCH", len(unexpected)))
    pg("=" * 72)
    return 0 if summary["ok"] else 1


def main():
    ap = argparse.ArgumentParser(
        description="Rebuild every shipped number from the raw data (run this in a fresh clone only).",
        epilog="Run with no arguments for the full pipeline.")
    ap.add_argument("--check", action="store_true",
                    help="read-only checks: Python and package versions, data folder, disk space")
    ap.add_argument("--from-step", default="", metavar="NAME", help="start at this step (debugging)")
    ap.add_argument("--only", default="", metavar="a,b,c", help="run only these steps (debugging)")
    args = ap.parse_args()

    if args.check:
        return check()
    problem = guard()
    if problem:
        pg(problem)
        return 1
    names = [n for n, _ in STEPS]
    selected = None
    if args.only:
        selected = [x.strip() for x in args.only.split(",") if x.strip()]
        unknown = [x for x in selected if x not in names]
        if unknown:
            pg("unknown step(s): %s" % ", ".join(unknown))
            pg("known steps: %s" % ", ".join(names))
            return 1
    elif args.from_step:
        if args.from_step not in names:
            pg("unknown step: %s" % args.from_step)
            pg("known steps: %s" % ", ".join(names))
            return 1
        selected = names[names.index(args.from_step):]
    return run(selected)


if __name__ == "__main__":
    sys.exit(main())
