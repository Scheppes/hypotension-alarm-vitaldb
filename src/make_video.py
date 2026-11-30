# -*- coding: utf-8 -*-
"""Turn the static demo page into a 110-second video.

Frame i is the page at t = i / 10 seconds, captured with headless Chrome or
Edge exactly the way the phase-5a acceptance script captures a frame.  The
frames are then written to an mp4 with OpenCV.  Nothing here is random and
nothing depends on the wall clock: a frame is a function of t alone.

Usage
-----
    python src/make_video.py                 # capture 1,100 frames + compose video/demo.mp4
    python src/make_video.py --verify        # re-capture 10 probe frames and compare with frames/
    python src/make_video.py --out-dir DIR   # second full run into DIR (for the repeatability check)
    python src/make_video.py --out-dir DIR --compare-frames video/frames
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "demo" / "index.html"
DEFAULT_OUT = ROOT / "video"
CHECKS = ROOT / "reports" / "phase6_checks.json"

N_FRAMES, FPS, WIDTH, HEIGHT = 1100, 10, 1920, 1080
PROBE_T = [0, 12, 24, 36, 48, 60, 72, 84, 96, 108]
FLAGS = ["--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
         "--disable-extensions", "--disable-background-networking"]


def find_browser():
    env = os.environ
    pf = env.get("PROGRAMFILES", "C:/Program Files")
    px = env.get("PROGRAMFILES(X86)", "C:/Program Files (x86)")
    la = env.get("LOCALAPPDATA", "")
    for p in (os.path.join(pf, "Google", "Chrome", "Application", "chrome.exe"),
              os.path.join(px, "Google", "Chrome", "Application", "chrome.exe"),
              os.path.join(la, "Google", "Chrome", "Application", "chrome.exe"),
              os.path.join(px, "Microsoft", "Edge", "Application", "msedge.exe"),
              os.path.join(pf, "Microsoft", "Edge", "Application", "msedge.exe")):
        if p and os.path.exists(p):
            return p
    return None


def frame_path(frames_dir, index):
    return Path(frames_dir) / ("frame_%04d.png" % index)


def t_at(index):
    return index / float(FPS)


def shot(exe, page_url, profile, png, index):
    """One screenshot.  Retries three times; returns True when a non-empty PNG exists."""
    url = "%s?mode=show&t=%g" % (page_url, t_at(index))
    for attempt in range(3):
        if os.path.exists(png):
            os.remove(png)
        cmd = [exe] + FLAGS + ["--user-data-dir=" + profile,
                               "--hide-scrollbars", "--window-size=%d,%d" % (WIDTH, HEIGHT),
                               "--screenshot=" + png, url]
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        except subprocess.TimeoutExpired:
            pass
        if os.path.exists(png) and os.path.getsize(png) > 1000:
            return True
        time.sleep(0.5 + attempt)
    return False


def capture(frames_dir, exe, page_url, workers):
    frames_dir = Path(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    profiles = [tempfile.mkdtemp(prefix="p6_profile_%d_" % k) for k in range(workers)]
    failures = []
    done = [0]
    t0 = time.time()

    def work(k):
        for i in range(k, N_FRAMES, workers):
            ok = shot(exe, page_url, profiles[k], str(frame_path(frames_dir, i)), i)
            if not ok:
                failures.append(i)
            done[0] += 1
            if done[0] % 50 == 0 or done[0] == N_FRAMES:
                el = time.time() - t0
                rate = done[0] / el if el else 0
                print("  %4d / %d frames  %.0f s elapsed  %.2f frames/s" % (done[0], N_FRAMES, el, rate),
                      flush=True)

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(work, range(workers)))
    finally:
        for p in profiles:
            shutil.rmtree(p, ignore_errors=True)
    return failures


def size_runs(frames_dir):
    """Consecutive runs of byte-identical file sizes, longest first."""
    sizes = []
    for i in range(N_FRAMES):
        p = frame_path(frames_dir, i)
        sizes.append(os.path.getsize(p) if os.path.exists(p) else -1)
    runs = []
    start = 0
    for i in range(1, len(sizes) + 1):
        if i == len(sizes) or sizes[i] != sizes[start]:
            runs.append((i - start, start, i - 1, sizes[start]))
            start = i
    runs.sort(reverse=True)
    return runs[:3]


def imread_unicode(path):
    """cv2.imread 在 Windows 上读不了中文路径；用 fromfile + imdecode 绕开。"""
    import cv2
    import numpy as np
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def compose(frames_dir, mp4):
    import cv2
    import numpy as np
    # mp4v 解码后比原图系统性偏暗 1-3 个灰阶；编码前补回来，解码结果才和 frames/ 对得上。
    # 只用在这一步，frames/ 本身一个像素都不改。
    offset = np.array([2, 1, 3], dtype=np.int16)
    vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not vw.isOpened():
        raise SystemExit("VideoWriter 打不开：%s" % mp4)
    try:
        for i in range(N_FRAMES):
            im = imread_unicode(frame_path(frames_dir, i))
            if im is None or im.shape[:2] != (HEIGHT, WIDTH):
                raise SystemExit("第 %d 帧读不出来或尺寸不对：%s" % (i, frame_path(frames_dir, i)))
            im = np.clip(im.astype(np.int16) + offset, 0, 255).astype(np.uint8)
            vw.write(im)
    finally:
        vw.release()


def video_facts(mp4):
    import cv2
    cap = cv2.VideoCapture(str(mp4))
    if not cap.isOpened():
        return None
    facts = {"frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
             "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
             "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
             "fps": float(cap.get(cv2.CAP_PROP_FPS))}
    cap.release()
    facts["seconds"] = round(facts["frames"] / facts["fps"], 2) if facts["fps"] else None
    return facts


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- narration (Windows SAPI)
CAP_TIMES = [("T1", 0, 8), ("T2", 8, 18), ("T3", 18, 30), ("T4", 30, 42), ("T5", 42, 54),
             ("T6", 54, 66), ("T7", 66, 78), ("T8", 78, 96), ("T9", 96, 104), ("T10", 104, 110)]
NARR_OFFSET = 0.3
NARR_SR = 22050


def sapi_voice():
    import comtypes.client as cc
    voice = cc.CreateObject("SAPI.SpVoice")
    voices = voice.GetVoices()
    for i in range(voices.Count):
        if "Zira" in voices.Item(i).GetDescription():
            voice.Voice = voices.Item(i)
            return voice, cc
    raise SystemExit("找不到 Microsoft Zira 英文声音")


def synth(cc, voice, text, rate, path):
    stream = cc.CreateObject("SAPI.SpFileStream")
    stream.Format.Type = 22          # 22.05 kHz, 16 bit, mono
    stream.Open(str(path), 3, False)  # SSFMCreateForWrite
    voice.AudioOutputStream = stream
    voice.Rate = rate
    voice.Speak(text)
    stream.Close()


def read_wav(path):
    import numpy as np
    import wave
    with wave.open(str(path), "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if (sr, ch, sw) != (NARR_SR, 1, 2):
        raise SystemExit("SAPI 输出的格式不对：%d Hz, %d 声道, %d 字节" % (sr, ch, sw))
    return np.frombuffer(raw, dtype=np.int16).copy()


def trim_silence(x, threshold=30):
    import numpy as np
    idx = np.where(np.abs(x.astype(np.int32)) > threshold)[0]
    if not len(idx):
        return x
    return x[idx[0]:idx[-1] + 1]


def resample_to(x, n_out):
    import numpy as np
    if n_out >= len(x):
        return x
    pos = np.linspace(0, len(x) - 1, n_out)
    return np.interp(pos, np.arange(len(x)), x.astype(np.float64)).astype(np.int16)


def caption_texts(exe, page_url):
    """Read the ten captions from the page itself, at the midpoint of each caption window."""
    out = []
    for cid, t0, t1 in CAP_TIMES:
        mid = (t0 + t1) / 2.0
        profile = tempfile.mkdtemp(prefix="p6_cap_")
        try:
            cmd = [exe] + FLAGS + ["--user-data-dir=" + profile, "--dump-dom",
                                   "%s?mode=show&t=%g" % (page_url, mid)]
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120)
            dom = r.stdout.decode("utf-8", "replace")
        finally:
            shutil.rmtree(profile, ignore_errors=True)
        m = re.search(r'<div id="caption"[^>]*>(.*?)</div>', dom, re.S)
        if not m:
            raise SystemExit("页面里找不到第 %s 条字幕" % cid)
        text = re.sub(r"<[^>]+>", "", m.group(1))
        text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&#39;", "'").strip()
        if not text:
            raise SystemExit("第 %s 条字幕是空的" % cid)
        out.append(text)
    return out


def make_narration(exe, page_url, out_dir):
    import numpy as np
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    texts = caption_texts(exe, page_url)
    voice, cc = sapi_voice()
    tmp = Path(tempfile.mkdtemp(prefix="p6_narr_"))
    total = int(round(110.0 * NARR_SR))
    track = np.zeros(total + NARR_SR, dtype=np.int32)
    meta = []
    try:
        for k, ((cid, t0, t1), text) in enumerate(zip(CAP_TIMES, texts)):
            window = t1 - t0
            target = window - 0.5
            chosen_rate, chosen = None, None
            for rate in range(0, 11):
                p = tmp / ("%s_%d.wav" % (cid, rate))
                synth(cc, voice, text, rate, p)
                x = read_wav(p)
                dur = len(x) / float(NARR_SR)
                if dur <= target:
                    chosen_rate, chosen = rate, x
                    break
            compressed_to = None
            if chosen is None:
                chosen_rate = 10
                p = tmp / ("%s_10.wav" % cid)
                synth(cc, voice, text, chosen_rate, p)
                chosen = read_wav(p)
                chosen = trim_silence(chosen)
                # A2 allows the sentence to end 0.3 s after the caption window; keep 0.05 s margin.
                limit = t1 + 0.3 - (t0 + NARR_OFFSET) - 0.05
                dur = len(chosen) / float(NARR_SR)
                if dur > limit:
                    chosen = resample_to(chosen, int(limit * NARR_SR))
                    compressed_to = round(limit, 3)
            start = t0 + NARR_OFFSET
            dur = len(chosen) / float(NARR_SR)
            i0 = int(round(start * NARR_SR))
            track[i0:i0 + len(chosen)] += chosen.astype(np.int32)
            meta.append({"id": cid, "t0": t0, "t1": t1, "start": round(start, 3),
                         "duration": round(dur, 3), "rate": chosen_rate,
                         "compressed_to": compressed_to, "text": text})
            print("  %-3s rate=%2d  %.2f s  window %d s%s"
                  % (cid, chosen_rate, dur, window,
                     "  (compressed to %.2f s)" % compressed_to if compressed_to else ""))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    peak = int(np.abs(track).max()) if track.size else 0
    if peak > 32767:
        track = (track.astype(np.float64) * (32767.0 / peak)).astype(np.int32)
    wav_path = out_dir / "narration.wav"
    import wave
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(NARR_SR)
        w.writeframes(track.astype(np.int16).tobytes())
    json_path = out_dir / "narration.json"
    json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote %s and %s" % (wav_path, json_path))
    return {"wav": str(wav_path.relative_to(ROOT)).replace("\\", "/"),
            "duration_seconds": round(track.size / float(NARR_SR), 2),
            "items": meta, "peak": peak}


def compare_probe(frames_a, frames_b):
    import numpy as np
    from PIL import Image
    worst, bad = 0, []
    for t in PROBE_T:
        i = int(round(t * FPS))
        a = np.asarray(Image.open(frame_path(frames_a, i)).convert("RGB"), dtype=np.int16)
        b = np.asarray(Image.open(frame_path(frames_b, i)).convert("RGB"), dtype=np.int16)
        if a.shape != b.shape:
            bad.append(i)
            continue
        d = int(np.abs(a - b).max())
        worst = max(worst, d)
        if d != 0:
            bad.append(i)
    return worst, bad


def verify(exe, page_url, frames_dir, mp4):
    frames_dir = Path(frames_dir)
    tmp = Path(tempfile.mkdtemp(prefix="p6_verify_"))
    profile = tempfile.mkdtemp(prefix="p6_verify_profile_")
    shots = {}
    try:
        for t in PROBE_T:
            i = int(round(t * FPS))
            png = tmp / ("t%03d.png" % t)
            if shot(exe, page_url, profile, str(png), i):
                shots[i] = png
        import numpy as np
        from PIL import Image
        worst, bad = 0, []
        for i, png in shots.items():
            a = np.asarray(Image.open(str(png)).convert("RGB"), dtype=np.int16)
            b = np.asarray(Image.open(str(frame_path(frames_dir, i))).convert("RGB"), dtype=np.int16)
            if a.shape != b.shape:
                bad.append(i)
                continue
            d = int(np.abs(a - b).max())
            worst = max(worst, d)
            if d != 0:
                bad.append(i)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(profile, ignore_errors=True)
    return {"probes": sorted(shots), "max_abs_diff": worst, "mismatched": bad,
            "video": video_facts(mp4)}


def update_checks(section, merge=True):
    data = {}
    if CHECKS.exists():
        try:
            data = json.loads(CHECKS.read_text(encoding="utf-8"))
        except ValueError:
            data = {}
    if merge and isinstance(data.get("video"), dict):
        data["video"].update(section)
    else:
        data["video"] = section
    CHECKS.parent.mkdir(parents=True, exist_ok=True)
    CHECKS.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--compose-only", action="store_true")
    ap.add_argument("--narration", action="store_true")
    ap.add_argument("--compare-frames", default=None)
    ap.add_argument("--no-checks", action="store_true")
    args = ap.parse_args()

    exe = find_browser()
    if not exe:
        raise SystemExit("找不到 Chrome 或 Edge")
    page_url = PAGE.resolve().as_uri()
    out_dir = Path(args.out_dir)
    frames_dir = out_dir / "frames"
    mp4 = out_dir / "demo.mp4"

    if args.verify:
        result = verify(exe, page_url, DEFAULT_OUT / "frames", DEFAULT_OUT / "demo.mp4")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not args.no_checks:
            update_checks({"verify": result})
        return 0 if not result["mismatched"] else 1

    if args.narration:
        info = make_narration(exe, page_url, out_dir)
        if not args.no_checks:
            update_checks({"narration": info})
        return 0

    print("browser: %s" % exe)
    print("page:    %s" % page_url)
    print("frames:  %s" % frames_dir)
    t0 = time.time()
    if args.compose_only:
        missing = [i for i in range(N_FRAMES) if not frame_path(frames_dir, i).exists()]
        if missing:
            raise SystemExit("要合成的帧不全，缺 %d 张（例：%s）" % (len(missing), missing[:5]))
        failures = []
    else:
        failures = capture(frames_dir, exe, page_url, max(1, args.workers))
    print("capture done in %.0f s; failed frames: %s" % (time.time() - t0, failures[:10]))

    runs = size_runs(frames_dir)
    print("longest runs of identical file sizes: %s" % (runs,))
    if failures:
        raise SystemExit("有 %d 帧没截到，先修再合成" % len(failures))
    if runs and runs[0][0] >= 200:
        raise SystemExit("连续 %d 帧字节数完全相同（%d..%d），页面可能没动；停下来报告"
                         % (runs[0][0], runs[0][1], runs[0][2]))

    print("composing %s" % mp4)
    compose(frames_dir, mp4)
    facts = video_facts(mp4)
    print("video: %s" % json.dumps(facts))
    try:
        rel = str(mp4.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        rel = str(mp4)
    section = dict(facts, path=rel,
                   bytes=os.path.getsize(mp4), sha256=sha256_file(mp4),
                   frame_count=len(list(frames_dir.glob("frame_*.png"))),
                   size_runs=runs, workers=args.workers)
    if args.compare_frames:
        worst, bad = compare_probe(frames_dir, Path(args.compare_frames))
        section["repeat_check"] = {"compare_with": str(args.compare_frames),
                                   "max_abs_diff": worst, "mismatched": bad}
        print("repeat check vs %s: max abs diff %d, mismatched %s"
              % (args.compare_frames, worst, bad))
    if not args.no_checks:
        update_checks(section, merge=out_dir == DEFAULT_OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
