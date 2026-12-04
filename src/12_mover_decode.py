#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""12b - Decode the MOVER waveform package into per-patient 1 Hz series (optional).

What this is
------------
The external check in ``12_mover_external.py`` reads one ``<case>.npz`` per
patient: a 1 Hz mean arterial pressure trace, the heart rate on the same time
axis, and the start of the record. This script makes those files from the MOVER
waveform package. It is optional and it is **not** part of ``run_all.py``: the
package is 404 GB, needs an account at https://mover.ics.uci.edu/ and carries
its own data-use agreement, so nothing of it is redistributed in this repository
- not the archive, not the decoded series, not the per-patient results.

How it decodes
--------------
``<m name="Wave">`` holds base64 little-endian signed 16-bit samples, 180 per
frame (one second at 180 Hz). Physical value = raw integer x gain; for the
arterial pressure channel the gain in the record is 0.25 mmHg per count, and the
offset is zero (the package carries no baseline constant - this was checked
against the ECG channel of the same record, which decodes to ordinary QRS
complexes at the same rate as the pressure peaks).

Most frames are not blood pressure at all: a large share of the arterial channel
is a constant (line not connected, transducer zeroed), a square wave alternating
sign every sample (input floating or railed), or a railed signal. A frame is kept
only if its within-frame spread is physiological: spread under 3 counts means a
constant, a sample at +/-2040 means a railed input, a sign-alternating wave whose
alternation amplitude exceeds half the spread is rejected, and the mean has to
land in 20-180 mmHg with a 5th-95th percentile spread of 10-150 mmHg. This is
exactly the filter used for the 117 patients in the external check.

Frames are then laid on a 1 Hz grid; gaps of up to 3 s are linearly interpolated,
longer gaps stay missing. Heart rate comes from the ECG channel of the same
record (peaks per second, 60-second sliding window over the seconds that have
ECG), and is stored next to the pressure trace as NaN where it cannot be
estimated. The external check itself is blood-pressure-only and does not read it,
but decoding it costs nothing while the archive is open and re-downloading 404 GB
to get it later would.

Run
---
::

    python src/12_mover_decode.py --archive /data/epic_wave_1_v2.tar.gz --out /tmp/mover_series
    python src/12_mover_decode.py --xml-dir /data/xml --out /tmp/mover_series   # already extracted
    python src/12_mover_external.py --cache /tmp/mover_series

A truncated archive is accepted: reading stops at the last complete member, so a
partial download (``xxx.tar.gz.head``) can be decoded as far as it goes.
``--limit-patients`` stops early, which is how the 15 GB prefix was scanned.

The script writes ``manifest.json`` next to the series: how many records were
read, how many frames existed, how many were usable, and how many patients ended
up with a series. ``12_mover_external.py`` reads that manifest to report the
screening figures instead of quoting them.
"""

import argparse
import base64
import gzip
import json
import re
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

GAIN_ART = 0.25              # mmHg per count, as written in the records
GAIN_ECG = 1.0
RAIL = 2040                  # 12-bit signed range is +/-2047; leave a margin
MAX_GAP_FILL_SEC = 3         # interpolate gaps up to this long, leave longer ones missing
MIN_VALID_SEC = 600          # a patient needs this many valid seconds to be decoded at all
HR_MIN_SECONDS = 30          # a heart-rate window needs this many seconds of ECG

CPC_RE = re.compile(r'<cpc\b[^>]*datetime="([^"]+)"[^>]*>(.*?)</cpc>', re.S)
NAME_RE = re.compile(r"([0-9a-f]+)(IP|CB)-")
DT_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?")


# ---------------------------------------------------------------- primitives
def decode_int16(b64):
    """base64 -> little-endian signed 16-bit integers."""
    raw = base64.b64decode(b64)
    n = len(raw) // 2
    return [int.from_bytes(raw[2 * i:2 * i + 2], "little", signed=True) for i in range(n)]


def iter_frames(xml_text, channel):
    """Yield (datetime string, raw samples) for every frame that carries the channel."""
    mg_re = re.compile(r'<mg name="%s">(.*?)</mg>' % channel, re.S)
    wave_re = re.compile(r'<m name="Wave">([^<]*)</m>')
    for m in CPC_RE.finditer(xml_text):
        dt, body = m.group(1), m.group(2)
        mg = mg_re.search(body)
        if not mg:
            continue
        w = wave_re.search(mg.group(1))
        if not w:
            continue
        try:
            v = decode_int16(w.group(1))
        except Exception:
            continue
        if len(v) >= 20:
            yield dt, v


def parse_dt(dt):
    """'2020-03-20T00:00:01.263Z' -> seconds (only differences are ever used)."""
    m = DT_RE.match(dt)
    if not m:
        return None
    import datetime as _dt
    y, mo, d, hh, mi, ss, frac = m.groups()
    base = _dt.datetime(int(y), int(mo), int(d), int(hh), int(mi), int(ss))
    return base.timestamp() + (float("0." + frac) if frac else 0.0)


def pct(sorted_list, q):
    if not sorted_list:
        return 0.0
    return sorted_list[min(len(sorted_list) - 1, max(0, int(q * (len(sorted_list) - 1))))]


def frame_quality(v):
    """'flat' / 'railed' / 'alternating' / 'ok' plus the within-frame spread."""
    s = sorted(v)
    rng = pct(s, .95) - pct(s, .05)
    ev, od = v[0::2], v[1::2]
    n = min(len(ev), len(od))
    alt = (sum(ev[:n]) / n - sum(od[:n]) / n) / 2.0 if n else 0.0
    if rng < 3:
        return "flat", rng
    if s[-1] >= RAIL or s[0] <= -RAIL:
        return "railed", rng
    if abs(alt) > 0.5 * rng:
        return "alternating", rng
    return "ok", rng


def usable_frame(v, gain):
    """A frame that can be read as arterial pressure (see the module docstring)."""
    q, rng = frame_quality(v)
    if q != "ok":
        return False
    vals = [x * gain for x in v]
    mean = sum(vals) / len(vals)
    s = sorted(vals)
    spread = pct(s, .95) - pct(s, .05)
    return 20.0 <= mean <= 180.0 and 10.0 <= spread <= 150.0


def find_peaks(x, min_gap=65, prominence=0.6):
    """Minimal peak detector: prominence threshold, then a minimum sample gap."""
    if len(x) < 3:
        return []
    lo, hi = min(x), max(x)
    amp = hi - lo
    if amp <= 0:
        return []
    thr = lo + prominence * amp
    cand = [i for i in range(1, len(x) - 1) if x[i] > x[i - 1] and x[i] >= x[i + 1] and x[i] > thr]
    out = []
    for i in cand:
        if out and i - out[-1] < min_gap:
            if x[i] > x[out[-1]]:
                out[-1] = i
            continue
        out.append(i)
    return out


# ---------------------------------------------------------------- readers
def frames_from_archive(archive, channel, want_ip=True):
    """Stream members out of the tar.gz; a truncated archive simply ends."""
    with open(archive, "rb") as f:
        gz = gzip.GzipFile(fileobj=f)
        try:
            tf = tarfile.open(fileobj=gz, mode="r|")
        except Exception as e:
            raise SystemExit("Cannot open %s as a tar.gz stream: %s" % (archive, e))
        try:
            for m in tf:
                if m.isdir():
                    continue
                base = m.name.split("/")[-1]
                mt = NAME_RE.match(base)
                if not mt:
                    continue
                case, kind = mt.group(1), mt.group(2)
                if want_ip and kind != "IP":
                    continue
                try:
                    txt = tf.extractfile(m).read().decode("utf-8", "replace")
                except Exception:
                    continue
                if 'name="%s"' % channel not in txt:
                    continue
                yield case, base, txt
        except (tarfile.ReadError, EOFError, OSError):
            return


def frames_from_folder(folder, channel, want_ip=True):
    """Same, from XML files already sitting on disk."""
    for p in sorted(Path(folder).glob("*.xml")):
        mt = NAME_RE.match(p.name)
        if not mt:
            continue
        case, kind = mt.group(1), mt.group(2)
        if want_ip and kind != "IP":
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if 'name="%s"' % channel not in txt:
            continue
        yield case, p.name, txt


# ---------------------------------------------------------------- main
def decode(source, out_dir, channel="GE_ART", gain=GAIN_ART, limit_patients=0,
           min_valid=MIN_VALID_SEC, quiet=False):
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Records of one patient can be spread over several members; group by case
    # hash, then process the patients in the order their first record appeared.
    order, by_case = [], {}
    n_records = n_frames = n_usable = 0
    for case, name, txt in source:
        c = by_case.get(case)
        if c is None:
            c = by_case[case] = {"paths_text": [], "frames": 0, "usable": 0}
            order.append(case)
        c["paths_text"].append(txt)
        for dt, v in iter_frames(txt, channel):
            c["frames"] += 1
            n_frames += 1
            if usable_frame(v, gain):
                c["usable"] += 1
                n_usable += 1
        n_records += 1
        if not quiet and n_records % 500 == 0:
            print("  %d records, %d patients" % (n_records, len(order)), file=sys.stderr)
        if limit_patients and len(order) > limit_patients:
            break  # the option is for scanning a prefix of the archive, not a census

    n_written = 0
    for case in (order[:limit_patients] if limit_patients else order):
        c = by_case[case]
        if c["usable"] == 0:
            continue
        s = series_from_texts(c["paths_text"], channel, gain)
        if s is None or s["n_valid"] < min_valid:
            continue
        hr = heart_rate_from_texts(c["paths_text"], s["t0"], len(s["map"]))
        np.savez_compressed(out_dir / (case + ".npz"), map=s["map"],
                            hr=(hr if hr is not None else np.full(len(s["map"]), np.nan)),
                            t0=np.float64(s["t0"]))
        n_written += 1
        if limit_patients and n_written >= limit_patients:
            break

    manifest = {
        "what": "MOVER waveform decoding, as used for the external check",
        "channel": channel,
        "gain_mmhg_per_count": gain,
        "records_read": n_records,
        "patients_seen": len(order),
        "frames_read": n_frames,
        "frames_usable": n_usable,
        "fraction_frames_usable_pct": round(100.0 * n_usable / n_frames, 2) if n_frames else 0.0,
        "patients_with_usable_frames": sum(1 for c in by_case.values() if c["usable"]),
        "fraction_patients_with_usable_pct":
            round(100.0 * sum(1 for c in by_case.values() if c["usable"]) / len(order), 1)
            if order else 0.0,
        "patients_with_series": n_written,
        "min_valid_sec": min_valid,
        "seconds": round(time.time() - t_start, 1),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "manifest.json").write_bytes(
        (json.dumps(manifest, indent=1) + "\n").encode("utf-8"))
    return manifest


def series_from_texts(texts, channel, gain):
    """Build the 1 Hz MAP series from XML text that has already been read."""
    pts = []
    for txt in texts:
        for dt, v in iter_frames(txt, channel):
            if not usable_frame(v, gain):
                continue
            t = parse_dt(dt)
            if t is None:
                continue
            pts.append((t, sum(v) / len(v) * gain))
    if not pts:
        return None
    pts.sort()
    t0 = float(int(pts[0][0]))
    n = int(pts[-1][0] - t0) + 2
    arr = np.full(n, np.nan)
    for t, m in pts:
        k = int(round(t - t0))
        if 0 <= k < n:
            arr[k] = m if np.isnan(arr[k]) else 0.5 * (arr[k] + m)
    idx = np.flatnonzero(~np.isnan(arr))
    if len(idx) < 2:
        return None
    filled = arr.copy()
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a <= MAX_GAP_FILL_SEC:
            w = np.arange(1, b - a) / float(b - a)
            filled[a + 1:b] = arr[a] * (1.0 - w) + arr[b] * w
    return {"t0": t0, "map": filled, "n_valid": int(np.sum(~np.isnan(filled)))}


def heart_rate_from_texts(texts, t0, n, channel="GE_ECG"):
    peaks = np.zeros(n)
    seen = np.zeros(n)
    for txt in texts:
        for dt, v in iter_frames(txt, channel):
            q, _ = frame_quality(v)
            if q != "ok":
                continue
            t = parse_dt(dt)
            if t is None:
                continue
            k = int(round(t - t0))
            if not (0 <= k < n):
                continue
            peaks[k] = max(peaks[k], len(find_peaks([float(x) for x in v])))
            seen[k] = 1.0
    if seen.sum() == 0:
        return None
    cp = np.concatenate(([0.0], np.cumsum(peaks)))
    cs = np.concatenate(([0.0], np.cumsum(seen)))
    hr = np.full(n, np.nan)
    for i in range(n):
        lo = max(0, i - 60 + 1)
        s = cs[i + 1] - cs[lo]
        if s >= HR_MIN_SECONDS:
            hr[i] = (cp[i + 1] - cp[lo]) / s * 60.0
    return hr


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Decode the MOVER waveform package into per-patient 1 Hz "
                    "series (map, hr, t0) for 12_mover_external.py.")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--archive", help="the tar.gz package (a truncated .head is fine)")
    src.add_argument("--xml-dir", help="a folder of already extracted XML records")
    ap.add_argument("--out", required=True, help="folder for <case>.npz and manifest.json")
    ap.add_argument("--channel", default="GE_ART", help="waveform channel (default GE_ART)")
    ap.add_argument("--gain", type=float, default=GAIN_ART,
                    help="mmHg per count for that channel (default 0.25)")
    ap.add_argument("--limit-patients", type=int, default=0,
                    help="stop after this many patients (0 = the whole source)")
    ap.add_argument("--min-valid-sec", type=int, default=MIN_VALID_SEC,
                    help="minimum valid seconds for a patient to get a series (default 600)")
    a = ap.parse_args(argv)

    if not a.archive and not a.xml_dir:
        ap.print_help()
        return 2
    if a.archive:
        if not Path(a.archive).is_file():
            print("No such archive: %s" % a.archive, file=sys.stderr)
            return 2
        source = frames_from_archive(a.archive, a.channel)
        label = a.archive
    else:
        if not Path(a.xml_dir).is_dir():
            print("No such folder: %s" % a.xml_dir, file=sys.stderr)
            return 2
        source = frames_from_folder(a.xml_dir, a.channel)
        label = a.xml_dir

    man = decode(source, Path(a.out), a.channel, a.gain, a.limit_patients, a.min_valid_sec)
    print("Source %s" % label)
    for k in ("records_read", "patients_seen", "frames_read", "frames_usable",
              "fraction_frames_usable_pct", "patients_with_usable_frames",
              "patients_with_series"):
        print("  %-32s %s" % (k, man[k]))
    print("Wrote %d series and manifest.json to %s in %.1f s"
          % (man["patients_with_series"], a.out, man["seconds"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
