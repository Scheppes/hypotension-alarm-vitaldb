# -*- coding: utf-8 -*-
"""make_video_v2.py  —  第 8 期 · 把 155 秒的演示页录成 demo_v2.mp4
==================================================================
照 `make_natural.py` 的管线：
  1. 十句用 SAPI（Microsoft Zira 英文声）、Rate 0，不压缩；
  2. 每句从「字幕开始 + 0.3 秒」起念，画面在字幕窗口的末帧停住，直到这句念完（hold）；
     下一句的字幕窗口从上一句念完后开始，所以视频总长 = 155 秒 + 十句的 hold；
  3. 帧不是「按页面时间 0.1 秒一张」，而是按视频时间轴反查页面时间：视频第 k 帧要的页面时刻
     由 make_timeline() 算出来（hold 期间停在字幕末帧），再用 ?mode=show&t=<该时刻> 截一张，
     存 `video/v2_frames/frame_NNNN.png`。因此第 k 张 PNG 就是第 k 帧，验收脚本按帧号逐张比得起来；
  4. 用 Windows Media Foundation（mfreadwrite.dll）合成 H.264 + AAC，写 `video/demo_v2.mp4`；
  5. 跑 12 条自检，写 `reports/phase8_checks.json`。

用法：
  python src/make_video_v2.py                 # 全流程（含两遍截图比对、第 6 期验收兜底）
  python src/make_video_v2.py --no-determinism    # 跳过第二遍截图（只排错用）
  python src/make_video_v2.py --checks-only       # 不录，只按现有文件重算自检
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ROOT = REPO.parent
VIDEO = REPO / "video"
FRAMES = VIDEO / "v2_frames"
PAGE = REPO / "demo" / "index.html"
REPORTS = REPO / "reports"
CHECKS = REPORTS / "phase8_checks.json"
# 自检明细和第 6 期验收日志不是交付物，放系统临时目录，不进仓库
TMPD = Path(tempfile.gettempdir()) / "phase8_out"
DETAIL = TMPD / "phase8_checks_detail.json"
ACC6 = ROOT / "任务包" / "验收_第6期.py"
VITALDB = ROOT / "vitaldb"

FPS, W, H = 10, 1920, 1080
NARR_SR = 22050
SR = 44100
TAIL = 0.3          # 句子念完后再留 0.3 秒
OFFSET = 0.3        # 每句从字幕开始 + 0.3 秒起念
BITRATE = 5000000
OLD_FILES = ["video/demo.mp4", "video/narration.wav", "video/narration.json", "video/demo_natural.mp4",
             "video/demo_voiced.mp4", "video/narration_natural.wav", "video/narration_natural.json"]
CHECK_KEYS = ["show_cases_have_map", "dropdown_all_have_map", "first_frame_has_trace", "captions_ten",
              "no_handwritten_numbers", "video_props", "audio_present", "audio_aligned", "deterministic",
              "old_video_untouched", "phase6_still_passes", "page_size_ok"]
MAX_BYTES = 2_500_000
DET = {}          # 可复现检查的结果（main 里填，run_checks 里用）
FLAGS = ["--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
         "--disable-extensions", "--disable-background-networking"]


# ---------------------------------------------------------------- 页面与时间轴
def read_page(path=PAGE):
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    m = re.search(r'id="demo-data">(.*?)</script>', src, re.S)
    if not m:
        raise SystemExit("页面里没有 demo-data")
    return json.loads(m.group(1)), src


def make_timeline(caps, durations):
    """按「窗口 + hold」累加出视频时间轴；hold = 这句念完需要的、超出字幕窗口的那点时间。"""
    items, holds, starts = [], [], []
    v = 0.0
    for c, d in zip(caps, durations):
        win = float(c["t1"]) - float(c["t0"])
        need = OFFSET + d + TAIL
        hold = max(0.0, math.ceil((need - win) * 10.0) / 10.0)
        holds.append(round(hold, 1))
        starts.append(round(v, 1))
        v += win + hold
    total = round(v, 1)
    for k, c in enumerate(caps):
        items.append({"id": c["id"], "page_t0": int(c["t0"]), "page_t1": int(c["t1"]),
                      "video_start": starts[k], "start": round(starts[k] + OFFSET, 3),
                      "duration": round(durations[k], 3), "rate": 0, "hold": holds[k], "text": c["text"]})
    return items, total


def page_time(tv, items):
    """视频时刻 tv 该显示页面的哪一秒（hold 期间停在字幕末帧）。"""
    for it in items:
        a = it["video_start"]
        b = a + (it["page_t1"] - it["page_t0"])
        if tv < b - 1e-9:
            return it["page_t0"] + (tv - a)
        if tv < b + it["hold"] - 1e-9:
            return it["page_t1"] - 0.001
    return items[-1]["page_t1"] - 0.001


def timeline_times(items, n_frames):
    return [page_time(k / float(FPS), items) for k in range(n_frames)]


# ---------------------------------------------------------------- SAPI
def sapi_voice():
    import comtypes.client as cc
    voice = cc.CreateObject("SAPI.SpVoice")
    voices = voice.GetVoices()
    for i in range(voices.Count):
        if "Zira" in voices.Item(i).GetDescription():
            voice.Voice = voices.Item(i)
            return voice, cc
    for i in range(voices.Count):                     # 回退：第一个英文声（任务包第 8 节）
        if "en" in voices.Item(i).GetDescription().lower() or "English" in voices.Item(i).GetDescription():
            voice.Voice = voices.Item(i)
            print("  Zira 没找到，改用 %s" % voices.Item(i).GetDescription())
            return voice, cc
    raise SystemExit("找不到可用的英文声音")


def synth(cc, voice, text, rate, path):
    stream = cc.CreateObject("SAPI.SpFileStream")
    stream.Format.Type = 22                # 22.05 kHz, 16 bit, mono
    stream.Open(str(path), 3, False)
    voice.AudioOutputStream = stream
    voice.Rate = rate
    voice.Speak(text)
    stream.Close()


def read_wav_int16(path):
    with wave.open(str(path), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (NARR_SR, 1, 2), "SAPI 输出格式不对"
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).copy()


def render_narration(items):
    """截十句的时长（先只做时长，写文件放在 make_timeline 之后）。"""
    voice, cc = sapi_voice()
    tmp = Path(tempfile.mkdtemp(prefix="p8_narr_"))
    durs, samples = [], []
    try:
        for k, it in enumerate(items):
            p = tmp / ("t%02d.wav" % k)
            synth(cc, voice, it["text"], 0, p)
            x = read_wav_int16(p)
            durs.append(len(x) / float(NARR_SR))
            samples.append(x)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return durs, samples


def write_narration(items, samples, total):
    track = np.zeros(int(round(total * NARR_SR)), dtype=np.int32)
    for it, x in zip(items, samples):
        i0 = int(round(it["start"] * NARR_SR))
        track[i0:i0 + len(x)] += x.astype(np.int32)
    peak = int(np.abs(track).max())
    if peak > 32767:
        track = (track.astype(np.float64) * (32767.0 / peak)).astype(np.int32)
    wav = VIDEO / "v2_narration.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(NARR_SR)
        w.writeframes(track.astype(np.int16).tobytes())
    (VIDEO / "v2_narration.json").write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
    return wav


# ---------------------------------------------------------------- 截图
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


def shot(exe, page_url, profile, png, t):
    url = "%s?mode=show&t=%.3f" % (page_url, t)
    cmd = [exe] + FLAGS + ["--user-data-dir=" + profile, "--hide-scrollbars",
                           "--window-size=%d,%d" % (W, H), "--screenshot=" + png, url]
    for attempt in range(3):
        if os.path.exists(png):
            os.remove(png)
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
        except subprocess.TimeoutExpired:
            pass
        if os.path.exists(png) and os.path.getsize(png) > 1000:
            return True
        time.sleep(0.5 + attempt)
    return False


def capture(exe, page_url, out_dir, times, workers=3):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    profiles = [tempfile.mkdtemp(prefix="p8_prof_%d_" % k) for k in range(workers)]
    bad = []
    done = [0]
    t0 = time.time()
    n = len(times)

    def work(k):
        for i in range(k, n, workers):
            ok = shot(exe, page_url, profiles[k], str(out_dir / ("frame_%04d.png" % i)), times[i])
            if not ok:
                bad.append(i)
            done[0] += 1
            if done[0] % 100 == 0 or done[0] == n:
                el = time.time() - t0
                print("  %4d / %d 帧  %.0f 秒  %.2f 帧/秒" % (done[0], n, el, done[0] / el), flush=True)

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(work, range(workers)))
    finally:
        for p in profiles:
            for _ in range(5):
                shutil.rmtree(p, ignore_errors=True)
                if not os.path.exists(p):
                    break
                time.sleep(0.3)
    return sorted(bad)


# ---------------------------------------------------------------- Media Foundation（照 make_natural.py）
class GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_ulong), ("Data2", ctypes.c_ushort),
                ("Data3", ctypes.c_ushort), ("Data4", ctypes.c_ubyte * 8)]


def guid(s):
    u = uuid.UUID(s)
    g = GUID()
    g.Data1 = u.time_low
    g.Data2 = u.time_mid
    g.Data3 = u.time_hi_version
    b = u.bytes
    for i in range(8):
        g.Data4[i] = b[8 + i]
    return g


def check(hr, what):
    if hr < 0:
        raise OSError("%s failed: 0x%08X" % (what, hr & 0xFFFFFFFF))


def method(obj, index, argtypes):
    vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtbl[index])


MF_MT_MAJOR_TYPE = guid("48eba18e-f8c9-4687-bf11-0a74c9f96a8f")
MF_MT_SUBTYPE = guid("f7e34c9a-42e8-4714-b74b-cb29d72c35e5")
MF_MT_FRAME_SIZE = guid("1652c33d-d6b2-4012-b834-72030849a37d")
MF_MT_FRAME_RATE = guid("c459a2e8-3d2c-4e44-b132-fee5156c7bb0")
MF_MT_PIXEL_ASPECT_RATIO = guid("c6376a1e-8d0a-4027-be45-6d9a0ad39bb6")
MF_MT_INTERLACE_MODE = guid("e2724bb8-e676-4806-b4b2-a8d6efb44ccd")
MF_MT_AVG_BITRATE = guid("20332624-fb0d-4d9e-bd0d-cbf6786c102e")
MF_MT_AUDIO_NUM_CHANNELS = guid("37e48bf5-645e-4c5b-89de-ada9e29b696a")
MF_MT_AUDIO_SAMPLES_PER_SECOND = guid("5faeeae7-0290-4c31-9e8a-c534f68d9dba")
MF_MT_AUDIO_BLOCK_ALIGNMENT = guid("322de230-9eeb-43bd-ab7a-ff412251541d")
MF_MT_AUDIO_AVG_BYTES_PER_SECOND = guid("1aab75c8-cfef-451c-ab95-ac034b8e1731")
MF_MT_AUDIO_BITS_PER_SAMPLE = guid("f2deb57f-40fa-4764-aa33-ed4f2d1ff669")
MF_MT_AAC_PAYLOAD_TYPE = guid("bfbabe79-7434-4d1c-94f0-72a3b9e17188")
MF_MT_AAC_AUDIO_PROFILE_LEVEL_INDICATION = guid("7632f0e6-9538-4d61-acda-ea29c8c14456")

MFMediaType_Video = guid("73646976-0000-0010-8000-00AA00389B71")
MFMediaType_Audio = guid("73647561-0000-0010-8000-00AA00389B71")
MFVideoFormat_H264 = guid("34363248-0000-0010-8000-00AA00389B71")
MFVideoFormat_RGB32 = guid("00000016-0000-0010-8000-00AA00389B71")
MFAudioFormat_AAC = guid("00001610-0000-0010-8000-00AA00389B71")
MFAudioFormat_PCM = guid("00000001-0000-0010-8000-00AA00389B71")


def set_guid(obj, key, val):
    check(method(obj, 24, [ctypes.c_void_p, ctypes.c_void_p])(obj, ctypes.byref(key), ctypes.byref(val)), "SetGUID")


def set_u32(obj, key, val):
    check(method(obj, 21, [ctypes.c_void_p, ctypes.c_uint32])(obj, ctypes.byref(key), ctypes.c_uint32(val)), "SetUINT32")


def set_u64(obj, key, val):
    check(method(obj, 22, [ctypes.c_void_p, ctypes.c_uint64])(obj, ctypes.byref(key), ctypes.c_uint64(val)), "SetUINT64")


def imread_unicode(path):
    import cv2
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_video_sample(mfplat, writer, stream, bgra, t):
    size = W * H * 4
    buf = ctypes.c_void_p()
    check(mfplat.MFCreateMemoryBuffer(size, ctypes.byref(buf)), "CreateMemoryBuffer v")
    p = ctypes.c_void_p()
    cur = ctypes.c_ulong()
    check(method(buf, 3, [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_ulong),
                          ctypes.POINTER(ctypes.c_ulong)])(buf, ctypes.byref(p), ctypes.byref(cur), None), "Lock v")
    ctypes.memmove(p, bgra.ctypes.data, size)
    check(method(buf, 4, [])(buf), "Unlock v")
    check(method(buf, 6, [ctypes.c_uint32])(buf, size), "SetCurrentLength v")
    samp = ctypes.c_void_p()
    check(mfplat.MFCreateSample(ctypes.byref(samp)), "CreateSample v")
    check(method(samp, 42, [ctypes.c_void_p])(samp, buf), "AddBuffer v")
    check(method(samp, 36, [ctypes.c_longlong])(samp, ctypes.c_longlong(t)), "SetSampleTime v")
    check(method(samp, 38, [ctypes.c_longlong])(samp, ctypes.c_longlong(1000000)), "SetSampleDuration v")
    check(method(writer, 6, [ctypes.c_uint32, ctypes.c_void_p])(writer, stream, samp), "WriteSample v")


def write_audio_sample(mfplat, writer, stream, data, t, duration):
    buf = ctypes.c_void_p()
    check(mfplat.MFCreateMemoryBuffer(len(data), ctypes.byref(buf)), "CreateMemoryBuffer a")
    p = ctypes.c_void_p()
    cur = ctypes.c_ulong()
    check(method(buf, 3, [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_ulong),
                          ctypes.POINTER(ctypes.c_ulong)])(buf, ctypes.byref(p), ctypes.byref(cur), None), "Lock a")
    ctypes.memmove(p, data, len(data))
    check(method(buf, 4, [])(buf), "Unlock a")
    check(method(buf, 6, [ctypes.c_uint32])(buf, len(data)), "SetCurrentLength a")
    samp = ctypes.c_void_p()
    check(mfplat.MFCreateSample(ctypes.byref(samp)), "CreateSample a")
    check(method(samp, 42, [ctypes.c_void_p])(samp, buf), "AddBuffer a")
    check(method(samp, 36, [ctypes.c_longlong])(samp, ctypes.c_longlong(t)), "SetSampleTime a")
    check(method(samp, 38, [ctypes.c_longlong])(samp, ctypes.c_longlong(duration)), "SetSampleDuration a")
    check(method(writer, 6, [ctypes.c_uint32, ctypes.c_void_p])(writer, stream, samp), "WriteSample a")


def compose(mp4, n_frames, audio):
    mfplat = ctypes.WinDLL("mfplat.dll")
    mfreadwrite = ctypes.WinDLL("mfreadwrite.dll")
    mfplat.MFStartup.argtypes = [ctypes.c_ulong, ctypes.c_ulong]
    mfplat.MFStartup.restype = ctypes.c_long
    check(mfplat.MFStartup(0x00020070, 0), "MFStartup")
    mfplat.MFCreateMediaType.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    mfplat.MFCreateMediaType.restype = ctypes.c_long
    mfplat.MFCreateSample.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    mfplat.MFCreateSample.restype = ctypes.c_long
    mfplat.MFCreateMemoryBuffer.argtypes = [ctypes.c_ulong, ctypes.POINTER(ctypes.c_void_p)]
    mfplat.MFCreateMemoryBuffer.restype = ctypes.c_long
    mfreadwrite.MFCreateSinkWriterFromURL.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p, ctypes.c_void_p,
                                                      ctypes.POINTER(ctypes.c_void_p)]
    mfreadwrite.MFCreateSinkWriterFromURL.restype = ctypes.c_long

    writer = ctypes.c_void_p()
    if os.path.exists(mp4):
        os.remove(mp4)
    check(mfreadwrite.MFCreateSinkWriterFromURL(str(mp4), None, None, ctypes.byref(writer)), "CreateSinkWriter")

    vout = ctypes.c_void_p()
    check(mfplat.MFCreateMediaType(ctypes.byref(vout)), "CreateMediaType vout")
    set_guid(vout, MF_MT_MAJOR_TYPE, MFMediaType_Video)
    set_guid(vout, MF_MT_SUBTYPE, MFVideoFormat_H264)
    set_u32(vout, MF_MT_AVG_BITRATE, BITRATE)
    set_u32(vout, MF_MT_INTERLACE_MODE, 2)
    set_u64(vout, MF_MT_FRAME_SIZE, (W << 32) | H)
    set_u64(vout, MF_MT_FRAME_RATE, (FPS << 32) | 1)
    set_u64(vout, MF_MT_PIXEL_ASPECT_RATIO, (1 << 32) | 1)
    vsi = ctypes.c_ulong()
    check(method(writer, 3, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)])(writer, vout, ctypes.byref(vsi)),
          "AddStream video")

    vin = ctypes.c_void_p()
    check(mfplat.MFCreateMediaType(ctypes.byref(vin)), "CreateMediaType vin")
    set_guid(vin, MF_MT_MAJOR_TYPE, MFMediaType_Video)
    set_guid(vin, MF_MT_SUBTYPE, MFVideoFormat_RGB32)
    set_u32(vin, MF_MT_INTERLACE_MODE, 2)
    set_u64(vin, MF_MT_FRAME_SIZE, (W << 32) | H)
    set_u64(vin, MF_MT_FRAME_RATE, (FPS << 32) | 1)
    set_u64(vin, MF_MT_PIXEL_ASPECT_RATIO, (1 << 32) | 1)
    check(method(writer, 4, [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p])(writer, vsi.value, vin, None),
          "SetInputMediaType video")

    aout = ctypes.c_void_p()
    check(mfplat.MFCreateMediaType(ctypes.byref(aout)), "CreateMediaType aout")
    set_guid(aout, MF_MT_MAJOR_TYPE, MFMediaType_Audio)
    set_guid(aout, MF_MT_SUBTYPE, MFAudioFormat_AAC)
    set_u32(aout, MF_MT_AUDIO_NUM_CHANNELS, 1)
    set_u32(aout, MF_MT_AUDIO_SAMPLES_PER_SECOND, SR)
    set_u32(aout, MF_MT_AUDIO_BITS_PER_SAMPLE, 16)
    set_u32(aout, MF_MT_AUDIO_BLOCK_ALIGNMENT, 2)
    set_u32(aout, MF_MT_AUDIO_AVG_BYTES_PER_SECOND, 16000)
    set_u32(aout, MF_MT_AAC_PAYLOAD_TYPE, 0)
    set_u32(aout, MF_MT_AAC_AUDIO_PROFILE_LEVEL_INDICATION, 0x29)
    asi = ctypes.c_ulong()
    check(method(writer, 3, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)])(writer, aout, ctypes.byref(asi)),
          "AddStream audio")

    ain = ctypes.c_void_p()
    check(mfplat.MFCreateMediaType(ctypes.byref(ain)), "CreateMediaType ain")
    set_guid(ain, MF_MT_MAJOR_TYPE, MFMediaType_Audio)
    set_guid(ain, MF_MT_SUBTYPE, MFAudioFormat_PCM)
    set_u32(ain, MF_MT_AUDIO_NUM_CHANNELS, 1)
    set_u32(ain, MF_MT_AUDIO_SAMPLES_PER_SECOND, SR)
    set_u32(ain, MF_MT_AUDIO_BITS_PER_SAMPLE, 16)
    set_u32(ain, MF_MT_AUDIO_BLOCK_ALIGNMENT, 2)
    set_u32(ain, MF_MT_AUDIO_AVG_BYTES_PER_SECOND, SR * 2)
    check(method(writer, 4, [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p])(writer, asi.value, ain, None),
          "SetInputMediaType audio")
    check(method(writer, 5, [])(writer), "BeginWriting")

    chunk = SR // FPS
    t0 = time.time()
    for i in range(n_frames):
        im = imread_unicode(FRAMES / ("frame_%04d.png" % i))
        if im is None or im.shape[:2] != (H, W):
            raise SystemExit("第 %d 帧读不出来或尺寸不对" % i)
        bgra = np.empty((H, W, 4), dtype=np.uint8)
        bgra[:, :, :3] = im
        bgra[:, :, 3] = 255
        write_video_sample(mfplat, writer, vsi.value, bgra[::-1].copy(), i * 1000000)
        a = audio[i * chunk:(i + 1) * chunk]
        if len(a) < chunk:
            a = np.pad(a, (0, chunk - len(a)))
        write_audio_sample(mfplat, writer, asi.value, a.tobytes(), i * 1000000, 1000000)
        if i % 200 == 0:
            print("  合成 %4d / %d 帧  %.0f 秒" % (i, n_frames, time.time() - t0), flush=True)
    check(method(writer, 11, [])(writer), "Finalize")
    mfplat.MFShutdown()
    return os.path.getsize(mp4)


# ---------------------------------------------------------------- 自检
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_blob_sha12(rel):
    try:
        out = subprocess.run(["git", "-C", str(REPO), "show", "HEAD:" + rel], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, timeout=120)
        if out.returncode != 0:
            return None
        return hashlib.sha256(out.stdout).hexdigest()[:12]
    except Exception:
        return None


def raw_map(cid):
    import pandas as pd
    d = pd.read_csv(VITALDB / "cases" / ("%d.csv" % int(cid)), usecols=lambda c: c in ("sec", "ART_MBP"))
    return d["sec"].to_numpy(dtype=np.int64), d["ART_MBP"].to_numpy(dtype=float)


def cover_of(sec, mbp, w0):
    m = (sec >= int(w0) - 600) & (sec <= int(w0))
    if not m.any():
        return 0.0
    return float(np.mean(~np.isnan(mbp[m])))


def blank_stats(arr):
    if arr is None:
        return None
    lum = arr[..., :3].mean(axis=2) / 255.0
    return float(lum.std()), float(np.mean(np.abs(lum - np.median(lum)) > 0.15))


def wav_facts(path):
    with wave.open(str(path), "rb") as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    return {"sr": sr, "ch": ch, "dur": n / float(sr), "x": np.frombuffer(raw, dtype=np.int16).astype(np.float64)}


def video_props(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"n": n, "fps": fps, "w": w, "h": h, "dur": (n / fps) if fps else None}


def frozen_facts():
    """T7–T9 与局限卡里的数，全部从冻结文件回算（和 09 用的是同一套文件）。"""
    import pandas as pd
    P = lambda *a: REPO.joinpath(*a)
    cur = pd.read_csv(P("results", "phase3_curve_test.csv"))

    def det(model, b):
        r = cur[(cur["mode"] == "fixed") & (cur["model"] == model) & (cur["budget"].astype(float) == float(b))]
        return float(r["detection_rate"].iloc[0])
    env = {b: max(det(m, b) for m in ("rule_map", "rule_slope", "lr_map")) for b in (0.5, 2)}
    with open(P("results", "phase3_oracle_fixed_test.json"), encoding="utf-8") as fh:
        orc = json.load(fh)
    with open(P("results", "phase3_unalertable_test.json"), encoding="utf-8") as fh:
        un = json.load(fh)
    pc = pd.read_parquet(P("results", "phase3_per_case_test.parquet"))
    ct = pd.read_csv(P("data", "cases_table.csv"))
    ids = set(int(x) for x in pc["caseid"].unique())
    minors = int((ct[ct["caseid"].astype(int).isin(ids)]["age"] < 18).sum())
    n_cases = len(ids)
    return {"det_half": "%.1f" % (100 * det("gbt_main", 0.5)), "env_half": "%.1f" % (100 * env[0.5]),
            "det_two": "%.1f" % (100 * det("gbt_main", 2)), "env_two": "%.1f" % (100 * env[2]),
            "n_cases": str(n_cases), "n_cases_lim": str(n_cases), "n_ev": str(int(orc["n_events"])),
            "unc_total": str(int(un["n_unalertable"])), "n_184": str(int(un["n_start_le_600"])),
            "n_248": str(int(un["n_no_row_in_window"])), "n_137": str(int(un["n_refractory_gap"])),
            "n_minors": str(minors)}


def run_checks(with_phase6=True):
    data, _src = read_page()
    meta = data["meta"]
    caps = meta["captions"]
    out = {}
    detail = {}

    # 1 / 2 覆盖率
    show_ids = set(int(s["caseid"]) for s in meta["show_cases"])
    cov = {}
    for c in data["cases"]:
        sec, mbp = raw_map(c["caseid"])
        cov[int(c["caseid"])] = round(cover_of(sec, mbp, c["window"][0]), 4)
    cov_show = sorted((cid, cov[cid]) for cid in show_ids if cid in cov)
    out["show_cases_have_map"] = len(cov_show) == 3 and all(v >= 0.5 for _c, v in cov_show)
    out["dropdown_all_have_map"] = bool(cov) and all(v >= 0.5 for v in cov.values())
    detail["show_cases_have_map"] = cov_show
    detail["dropdown_all_have_map"] = "%d 台，最低 %.3f" % (len(cov), min(cov.values()))

    # 3 第一帧左栏有曲线
    im = imread_unicode(FRAMES / "frame_0000.png")
    left = im[:, :int(im.shape[1] * 0.45)] if im is not None else None
    st = blank_stats(left)
    out["first_frame_has_trace"] = bool(st) and st[0] > 0.03 and st[1] > 0.015
    detail["first_frame_has_trace"] = None if st is None else {"std": round(st[0], 4), "ink": round(st[1], 4)}

    # 4 十条字幕、时间窗连续
    ok = len(caps) == 10 and abs(float(caps[0]["t0"])) < 1e-9 and abs(float(caps[-1]["t1"]) - 155.0) < 1e-9
    ok = ok and all(abs(float(caps[k]["t1"]) - float(caps[k + 1]["t0"])) < 1e-9 for k in range(9))
    ok = ok and not any(re.search(r"\{[a-z_0-9]+\}", c["text"]) for c in caps)
    out["captions_ten"] = ok
    detail["captions_ten"] = [(c["id"], c["t0"], c["t1"]) for c in caps]

    # 5 没有手写的数：每个数都要能指回冻结文件
    facts = frozen_facts()
    where = {"T7": ["det_half", "env_half", "det_two", "env_two"], "T8": ["n_cases", "n_ev", "unc_total", "n_184", "n_248", "n_137"],
             "T9": ["det_half", "env_half", "n_cases_lim"]}
    bad = []
    srcs = {}
    for k in ("T7", "T8", "T9"):
        text = [c for c in caps if c["id"] == k][0]["text"]
        plain = re.sub(r"\{[^}]+\}", "", text)
        for name in where[k]:
            if facts[name] not in plain:
                bad.append("%s 里缺 %s=%s" % (k, name, facts[name]))
            srcs.setdefault(facts[name], []).append(name)
    lim = " ".join(meta["limits"])
    if facts["n_minors"] not in lim:
        bad.append("局限卡里缺 n_minors=%s" % facts["n_minors"])
    if len(meta["limits"]) != 5:
        bad.append("局限卡不是五行")
    out["no_handwritten_numbers"] = not bad
    detail["no_handwritten_numbers"] = {"不对的": bad, "数的出处": srcs}

    # 6 视频属性
    vp = video_props(VIDEO / "demo_v2.mp4")
    n_png = len([f for f in os.listdir(FRAMES) if f.endswith(".png")]) if FRAMES.is_dir() else 0
    out["video_props"] = bool(vp) and vp["w"] == W and vp["h"] == H and abs(vp["fps"] - FPS) < 0.01 \
        and 155.0 <= vp["dur"] <= 200.0 and vp["n"] == n_png
    detail["video_props"] = dict(vp or {}, png=n_png)

    # 7 / 8 配音
    wf = wav_facts(VIDEO / "v2_narration.wav")
    items = json.loads((VIDEO / "v2_narration.json").read_text(encoding="utf-8"))
    x, sr, dur = wf["x"], wf["sr"], wf["dur"]

    def rms(a, b):
        seg = x[int(max(0, a) * sr):int(min(dur, b) * sr)]
        return float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
    voiced = [rms(it["start"] + 0.1, it["start"] + it["duration"] - 0.1) for it in items]
    silent = [rms(it["start"] + it["duration"] + 0.05, min(it["start"] + it["duration"] + 0.25, dur)) for it in items]
    out["audio_present"] = float(np.median(voiced)) >= 200
    detail["audio_present"] = {"有声中位": round(float(np.median(voiced)), 1),
                               "静音中位": round(float(np.median(silent)), 1)}
    bad_a = []
    for k, it in enumerate(items):
        t0, t1 = caps[k]["t0"], caps[k]["t1"]
        if abs(float(it["start"]) - (float(it["video_start"]) + OFFSET)) > 0.1:
            bad_a.append("%s 起点不对" % it["id"])
        if float(it["start"]) + float(it["duration"]) > float(it["video_start"]) + (t1 - t0) + float(it["hold"]) + OFFSET + 0.05:
            bad_a.append("%s 念完超出" % it["id"])
    out["audio_aligned"] = bool(items) and len(items) == 10 and not bad_a
    detail["audio_aligned"] = {"对不上的": bad_a,
                               "每句秒数": {it["id"]: it["duration"] for it in items}}

    # 9 可复现：生成器两遍、截图两遍
    prev = DET or None
    out["deterministic"] = bool(prev) and prev.get("page_same") is True and prev.get("frames_same") is True
    detail["deterministic"] = prev or "没做（--no-determinism）"

    # 10 旧文件没动
    bad_o = []
    for rel in OLD_FILES:
        p = REPO.joinpath(*rel.split("/"))
        g = git_blob_sha12(rel)
        if not p.exists():
            bad_o.append("%s 不在" % rel)
        elif g and sha256_file(p)[:12] != g:
            bad_o.append("%s 变了" % rel)
    out["old_video_untouched"] = not bad_o
    detail["old_video_untouched"] = bad_o

    # 11 第 6 期验收兜底
    if with_phase6:
        tmp = tempfile.mkdtemp(prefix="p8_acc6_")
        try:
            r = subprocess.run([sys.executable, str(ACC6), "--repo", str(REPO), "--out",
                                os.path.join(tmp, "phase6.json")], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=3600)
            txt = r.stdout.decode("utf-8", "replace")
            failed = re.findall(r"^\s*\[FAIL\]\s+(\S+)", txt, re.M)
            allowed = {"X", "5A", "V2", "D41"}
            out["phase6_still_passes"] = set(failed) <= allowed
            detail["phase6_still_passes"] = {"退出码": r.returncode, "没过的门": failed,
                                             "末 25 行": txt.strip().splitlines()[-25:]}
            TMPD.mkdir(parents=True, exist_ok=True)
            (TMPD / "phase8_phase6_log.txt").write_text(txt, encoding="utf-8")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    else:
        out["phase6_still_passes"] = False
        detail["phase6_still_passes"] = "没跑（--no-phase6）"

    # 12 页面大小
    size = os.path.getsize(PAGE)
    out["page_size_ok"] = size <= MAX_BYTES
    detail["page_size_ok"] = {"字节": size}

    res = {k: out[k] for k in CHECK_KEYS}
    with open(CHECKS, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    TMPD.mkdir(parents=True, exist_ok=True)
    with open(DETAIL, "w", encoding="utf-8") as fh:
        json.dump(detail, fh, ensure_ascii=False, indent=1, default=str)
    for k in CHECK_KEYS:
        print("  %-26s %s" % (k, res[k]))
    return res, detail


# ---------------------------------------------------------------- 主流程
def main(argv=None):
    ap = argparse.ArgumentParser(description="第 8 期：把 155 秒的演示页录成 demo_v2.mp4")
    ap.add_argument("--no-determinism", action="store_true", help="跳过第二遍截图（只排错用）")
    ap.add_argument("--no-phase6", action="store_true", help="跳过第 6 期验收兜底")
    ap.add_argument("--checks-only", action="store_true", help="不录，只按现有文件重算自检")
    ap.add_argument("--determinism", action="store_true",
                    help="只重做可复现检查（生成器两遍 + 帧再截一遍），结果写进临时明细")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)

    detail = {}
    if a.checks_only or a.determinism:
        if DETAIL.exists():
            old = json.loads(DETAIL.read_text(encoding="utf-8"))
            if isinstance(old.get("deterministic"), dict):
                DET.update(old["deterministic"])
    if a.determinism:
        items = json.loads((VIDEO / "v2_narration.json").read_text(encoding="utf-8"))
        n_frames = len([f for f in os.listdir(FRAMES) if f.endswith(".png")])
        times = timeline_times(items, n_frames)
        DET.update(determinism_check(find_browser(), pathlib.Path(PAGE).resolve().as_uri(),
                                     times, n_frames, a.workers))
        TMPD.mkdir(parents=True, exist_ok=True)
        old = json.loads(DETAIL.read_text(encoding="utf-8")) if DETAIL.exists() else {}
        old["deterministic"] = DET
        DETAIL.write_text(json.dumps(old, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print("可复现检查写完：%s" % DETAIL)
        return 0 if (DET.get("page_same") and DET.get("frames_same")) else 1
    if not a.checks_only:
        t_start = time.time()
        data, _src = read_page()
        caps = data["meta"]["captions"]
        if len(caps) != 10:
            raise SystemExit("页面里的字幕不是十条")
        print("十句先量时长（SAPI，Rate 0）")
        durs, samples = render_narration([{"text": c["text"]} for c in caps])
        items, total = make_timeline(caps, durs)
        n_frames = int(round(total * FPS))
        print("视频时间轴 %.1f 秒，%d 帧" % (total, n_frames))
        for it, d in zip(items, durs):
            print("  %-3s page %3d-%3d  窗口 %2d  念 %.2f 秒  video %6.1f  起念 %6.1f  hold %.1f"
                  % (it["id"], it["page_t0"], it["page_t1"], it["page_t1"] - it["page_t0"], d,
                     it["video_start"], it["start"], it["hold"]))
        if n_frames > 2000:
            raise SystemExit("帧数 %d 超过 2,000，按任务包第 8 节要拉长 T7–T9 的窗口" % n_frames)

        wav = write_narration(items, samples, total)
        print("写了 %s（%.1f 秒）" % (wav, total))

        exe = find_browser()
        if exe is None:
            raise SystemExit("找不到 Chrome 或 Edge")
        page_url = pathlib.Path(PAGE).resolve().as_uri()
        times = timeline_times(items, n_frames)
        print("截 %d 帧（%s）" % (n_frames, exe))
        bad = capture(exe, page_url, FRAMES, times, workers=a.workers)
        if bad:
            raise SystemExit("有 %d 帧没截到：%s" % (len(bad), bad[:10]))

        wf = wav_facts(wav)
        audio = np.repeat(wf["x"], 2).astype(np.int16)
        want = n_frames * (SR // FPS)
        audio = np.pad(audio, (0, max(0, want - len(audio))))[:want]
        print("合成 demo_v2.mp4")
        size = compose(VIDEO / "demo_v2.mp4", n_frames, audio)
        print("写了 %s（%.1f MB，%.1f 秒）" % (VIDEO / "demo_v2.mp4", size / 1e6, time.time() - t_start))

        # 可复现：生成器两遍、截图两遍
        if not a.no_determinism:
            DET.update(determinism_check(exe, page_url, times, n_frames, a.workers))

    res, _det = run_checks(with_phase6=not a.no_phase6)
    bad = [k for k in CHECK_KEYS if res[k] is not True]
    print("自检写到 %s%s" % (CHECKS, "" if not bad else "；没过的：%s" % bad))
    return 0 if not bad else 1


def determinism_check(exe, page_url, times, n_frames, workers):
    """生成器跑两遍 sha256 相同；同样的时间轴再截一遍，1713 张逐字节比。"""
    print("可复现：生成器跑两遍")
    out = {}
    tmp = Path(tempfile.mkdtemp(prefix="p8_det_"))
    try:
        hs = [sha256_file(PAGE)]
        for k in (1, 2):
            o = tmp / ("run%d.html" % k)
            subprocess.run([sys.executable, str(HERE / "09_demo_page.py"), "--out", str(o)],
                           check=True, stdout=subprocess.DEVNULL)
            hs.append(sha256_file(o))
        out["page_same"] = len(set(hs)) == 1
        print("  页面两遍 sha256 相同：%s" % out["page_same"])
        d2 = tmp / "frames2"
        print("可复现：帧再截一遍（%d 帧）" % n_frames)
        bad2 = capture(exe, page_url, d2, times, workers=workers)
        diff = [k for k in range(n_frames)
                if sha256_file(d2 / ("frame_%04d.png" % k)) != sha256_file(FRAMES / ("frame_%04d.png" % k))]
        out.update({"frames_same": (not bad2 and not diff), "n_frames": n_frames, "差的帧": diff[:10],
                    "没截到的": bad2[:10]})
        print("  帧逐字节相同：%s（不同的 %d 张）" % (out["frames_same"], len(diff)))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


if __name__ == "__main__":
    sys.exit(main())
