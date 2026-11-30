# -*- coding: utf-8 -*-
"""Natural-speed narration with a video that waits for each sentence.

The phase-6 acceptance fixes `video/demo.mp4` at 110 s and `video/narration.wav` at the
original caption starts.  This script leaves those two files alone and builds a second,
natural-speed version:

  video/narration_natural.wav / .json   ten sentences at SAPI Rate 0, no time compression
  video/demo_natural.mp4                silent video, page held at each caption boundary
                                        until the sentence has finished
  video/demo_voiced.mp4                 H.264 + AAC, the file to upload

The video is generated from `video/frames/frame_NNNN.png`; a held frame is the last frame
of that caption window, repeated.  Audio and video are muxed with the Windows Media
Foundation sink writer (mfreadwrite.dll) through ctypes; no ffmpeg, no extra packages.

Usage:  python src/make_natural.py
"""
import ctypes
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VIDEO = ROOT / "video"
FRAMES = VIDEO / "frames"
CHECKS = ROOT / "reports" / "phase6_checks.json"

CAP_TIMES = [("T1", 0, 8), ("T2", 8, 18), ("T3", 18, 30), ("T4", 30, 42), ("T5", 42, 54),
             ("T6", 54, 66), ("T7", 66, 78), ("T8", 78, 96), ("T9", 96, 104), ("T10", 104, 110)]
N_FRAMES, FPS, W, H = 1100, 10, 1920, 1080
NARR_SR = 22050
SR = 44100
TAIL = 0.3

HRESULT = ctypes.c_long
LPVOID = ctypes.c_void_p
ULONG = ctypes.c_ulong
DWORD = ctypes.c_ulong
LONGLONG = ctypes.c_longlong


# ---------------------------------------------------------------- SAPI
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
    stream.Format.Type = 22
    stream.Open(str(path), 3, False)
    voice.AudioOutputStream = stream
    voice.Rate = rate
    voice.Speak(text)
    stream.Close()


def read_wav_int16(path):
    with wave.open(str(path), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (NARR_SR, 1, 2)
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).copy()


def render_narration():
    """Ten sentences at Rate 0, placed on the video timeline."""
    meta = json.loads((VIDEO / "narration.json").read_text(encoding="utf-8"))
    if len(meta) != 10:
        raise SystemExit("narration.json 不是十条")
    texts = [m["text"] for m in meta]
    voice, cc = sapi_voice()
    tmp = Path(tempfile.mkdtemp(prefix="p6_nat_"))
    durations, samples = [], []
    try:
        for k, text in enumerate(texts):
            p = tmp / ("t%02d.wav" % k)
            synth(cc, voice, text, 0, p)
            x = read_wav_int16(p)
            durations.append(len(x) / float(NARR_SR))
            samples.append(x)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    holds, video_starts = [], []
    v = 0.0
    for (cid, t0, t1), d in zip(CAP_TIMES, durations):
        need = 0.3 + d + TAIL
        hold = max(0.0, math.ceil((need - (t1 - t0)) * 10.0) / 10.0)
        holds.append(round(hold, 1))
        video_starts.append(round(v, 1))
        v += (t1 - t0) + hold
    total = round(v, 1)

    track = np.zeros(int(round(total * NARR_SR)), dtype=np.int32)
    for k, (cid, t0, t1) in enumerate(CAP_TIMES):
        start = video_starts[k] + 0.3
        i0 = int(round(start * NARR_SR))
        track[i0:i0 + len(samples[k])] += samples[k].astype(np.int32)
    peak = int(np.abs(track).max())
    if peak > 32767:
        track = (track.astype(np.float64) * (32767.0 / peak)).astype(np.int32)

    wav_path = VIDEO / "narration_natural.wav"
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(NARR_SR)
        w.writeframes(track.astype(np.int16).tobytes())

    out = []
    for k, (cid, t0, t1) in enumerate(CAP_TIMES):
        out.append({"id": cid, "page_t0": t0, "page_t1": t1,
                    "video_start": video_starts[k], "start": round(video_starts[k] + 0.3, 3),
                    "duration": round(durations[k], 3), "rate": 0, "hold": holds[k],
                    "text": texts[k]})
    (VIDEO / "narration_natural.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
    return out, total


# ---------------------------------------------------------------- Media Foundation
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
    return ctypes.WINFUNCTYPE(HRESULT, ctypes.c_void_p, *argtypes)(vtbl[index])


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
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def write_video(mfplat, writer, stream, bgra, t):
    size = W * H * 4
    buf = LPVOID()
    check(mfplat.MFCreateMemoryBuffer(size, ctypes.byref(buf)), "CreateMemoryBuffer v")
    p = ctypes.c_void_p()
    cur = DWORD()
    check(method(buf, 3, [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(DWORD), ctypes.POINTER(DWORD)])(
        buf, ctypes.byref(p), ctypes.byref(cur), None), "Lock v")
    ctypes.memmove(p, bgra.ctypes.data, size)
    check(method(buf, 4, [])(buf), "Unlock v")
    check(method(buf, 6, [ctypes.c_uint32])(buf, size), "SetCurrentLength v")
    samp = LPVOID()
    check(mfplat.MFCreateSample(ctypes.byref(samp)), "CreateSample v")
    check(method(samp, 42, [ctypes.c_void_p])(samp, buf), "AddBuffer v")
    check(method(samp, 36, [LONGLONG])(samp, LONGLONG(t)), "SetSampleTime v")
    check(method(samp, 38, [LONGLONG])(samp, LONGLONG(1000000)), "SetSampleDuration v")
    check(method(writer, 6, [ctypes.c_uint32, ctypes.c_void_p])(writer, stream, samp), "WriteSample v")


def write_audio(mfplat, writer, stream, data, t, duration):
    buf = LPVOID()
    check(mfplat.MFCreateMemoryBuffer(len(data), ctypes.byref(buf)), "CreateMemoryBuffer a")
    p = ctypes.c_void_p()
    cur = DWORD()
    check(method(buf, 3, [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(DWORD), ctypes.POINTER(DWORD)])(
        buf, ctypes.byref(p), ctypes.byref(cur), None), "Lock a")
    ctypes.memmove(p, data, len(data))
    check(method(buf, 4, [])(buf), "Unlock a")
    check(method(buf, 6, [ctypes.c_uint32])(buf, len(data)), "SetCurrentLength a")
    samp = LPVOID()
    check(mfplat.MFCreateSample(ctypes.byref(samp)), "CreateSample a")
    check(method(samp, 42, [ctypes.c_void_p])(samp, buf), "AddBuffer a")
    check(method(samp, 36, [LONGLONG])(samp, LONGLONG(t)), "SetSampleTime a")
    check(method(samp, 38, [LONGLONG])(samp, LONGLONG(duration)), "SetSampleDuration a")
    check(method(writer, 6, [ctypes.c_uint32, ctypes.c_void_p])(writer, stream, samp), "WriteSample a")


def main():
    import cv2

    items, total = render_narration()
    total_frames = int(round(total * FPS))
    print("natural timeline: %.1f s, %d frames" % (total, total_frames))
    for it in items:
        print("  %-3s page %3d-%3d  video %6.1f  start %6.1f  speech %5.2f  hold %4.1f"
              % (it["id"], it["page_t0"], it["page_t1"], it["video_start"], it["start"],
                 it["duration"], it["hold"]))

    # audio track at 44.1 kHz, exactly total seconds
    nat = read_wav_int16(VIDEO / "narration_natural.wav")
    audio = np.repeat(nat, 2)
    want = int(round(total * SR))
    if len(audio) < want:
        audio = np.pad(audio, (0, want - len(audio)))
    audio = audio[:want]

    # Media Foundation writer
    mfplat = ctypes.WinDLL("mfplat.dll")
    mfreadwrite = ctypes.WinDLL("mfreadwrite.dll")
    mfplat.MFStartup.argtypes = [ULONG, DWORD]
    mfplat.MFStartup.restype = HRESULT
    check(mfplat.MFStartup(0x00020070, 0), "MFStartup")
    mfplat.MFCreateMediaType.argtypes = [ctypes.POINTER(LPVOID)]
    mfplat.MFCreateMediaType.restype = HRESULT
    mfplat.MFCreateSample.argtypes = [ctypes.POINTER(LPVOID)]
    mfplat.MFCreateSample.restype = HRESULT
    mfplat.MFCreateMemoryBuffer.argtypes = [DWORD, ctypes.POINTER(LPVOID)]
    mfplat.MFCreateMemoryBuffer.restype = HRESULT
    mfreadwrite.MFCreateSinkWriterFromURL.argtypes = [ctypes.c_wchar_p, LPVOID, LPVOID, ctypes.POINTER(LPVOID)]
    mfreadwrite.MFCreateSinkWriterFromURL.restype = HRESULT

    voiced = VIDEO / "demo_voiced.mp4"
    writer = LPVOID()
    check(mfreadwrite.MFCreateSinkWriterFromURL(str(voiced), None, None, ctypes.byref(writer)), "CreateSinkWriter")

    vout = LPVOID()
    check(mfplat.MFCreateMediaType(ctypes.byref(vout)), "CreateMediaType vout")
    set_guid(vout, MF_MT_MAJOR_TYPE, MFMediaType_Video)
    set_guid(vout, MF_MT_SUBTYPE, MFVideoFormat_H264)
    set_u32(vout, MF_MT_AVG_BITRATE, 5000000)
    set_u32(vout, MF_MT_INTERLACE_MODE, 2)
    set_u64(vout, MF_MT_FRAME_SIZE, (W << 32) | H)
    set_u64(vout, MF_MT_FRAME_RATE, (FPS << 32) | 1)
    set_u64(vout, MF_MT_PIXEL_ASPECT_RATIO, (1 << 32) | 1)
    vsi = DWORD()
    check(method(writer, 3, [ctypes.c_void_p, ctypes.POINTER(DWORD)])(writer, vout, ctypes.byref(vsi)), "AddStream video")

    vin = LPVOID()
    check(mfplat.MFCreateMediaType(ctypes.byref(vin)), "CreateMediaType vin")
    set_guid(vin, MF_MT_MAJOR_TYPE, MFMediaType_Video)
    set_guid(vin, MF_MT_SUBTYPE, MFVideoFormat_RGB32)
    set_u32(vin, MF_MT_INTERLACE_MODE, 2)
    set_u64(vin, MF_MT_FRAME_SIZE, (W << 32) | H)
    set_u64(vin, MF_MT_FRAME_RATE, (FPS << 32) | 1)
    set_u64(vin, MF_MT_PIXEL_ASPECT_RATIO, (1 << 32) | 1)
    check(method(writer, 4, [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p])(
        writer, vsi.value, vin, None), "SetInputMediaType video")

    aout = LPVOID()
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
    asi = DWORD()
    check(method(writer, 3, [ctypes.c_void_p, ctypes.POINTER(DWORD)])(writer, aout, ctypes.byref(asi)), "AddStream audio")

    ain = LPVOID()
    check(mfplat.MFCreateMediaType(ctypes.byref(ain)), "CreateMediaType ain")
    set_guid(ain, MF_MT_MAJOR_TYPE, MFMediaType_Audio)
    set_guid(ain, MF_MT_SUBTYPE, MFAudioFormat_PCM)
    set_u32(ain, MF_MT_AUDIO_NUM_CHANNELS, 1)
    set_u32(ain, MF_MT_AUDIO_SAMPLES_PER_SECOND, SR)
    set_u32(ain, MF_MT_AUDIO_BITS_PER_SAMPLE, 16)
    set_u32(ain, MF_MT_AUDIO_BLOCK_ALIGNMENT, 2)
    set_u32(ain, MF_MT_AUDIO_AVG_BYTES_PER_SECOND, SR * 2)
    check(method(writer, 4, [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p])(
        writer, asi.value, ain, None), "SetInputMediaType audio")
    check(method(writer, 5, [])(writer), "BeginWriting")

    silent = VIDEO / "demo_natural.mp4"
    vw = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not vw.isOpened():
        raise SystemExit("VideoWriter 打不开")
    offset = np.array([2, 1, 3], dtype=np.int16)
    chunk = 4410
    t0 = time.time()
    out_index = 0
    for it in items:
        n = int(round((it["page_t1"] - it["page_t0"]) * FPS))
        for j in range(n):
            src = int(round(it["page_t0"] * FPS)) + j
            im = imread_unicode(FRAMES / ("frame_%04d.png" % src))
            vw.write(np.clip(im.astype(np.int16) + offset, 0, 255).astype(np.uint8))
            bgra = np.empty((H, W, 4), dtype=np.uint8)
            bgra[:, :, :3] = im
            bgra[:, :, 3] = 255
            write_video(mfplat, writer, vsi.value, bgra[::-1].copy(), out_index * 1000000)
            a = audio[out_index * chunk:(out_index + 1) * chunk]
            write_audio(mfplat, writer, asi.value, a.tobytes(), out_index * 1000000, 1000000)
            out_index += 1
        hold_n = int(round(it["hold"] * FPS))
        src = int(round(it["page_t1"] * FPS)) - 1
        im = imread_unicode(FRAMES / ("frame_%04d.png" % src))
        for _ in range(hold_n):
            vw.write(np.clip(im.astype(np.int16) + offset, 0, 255).astype(np.uint8))
            bgra = np.empty((H, W, 4), dtype=np.uint8)
            bgra[:, :, :3] = im
            bgra[:, :, 3] = 255
            write_video(mfplat, writer, vsi.value, bgra[::-1].copy(), out_index * 1000000)
            a = audio[out_index * chunk:(out_index + 1) * chunk]
            write_audio(mfplat, writer, asi.value, a.tobytes(), out_index * 1000000, 1000000)
            out_index += 1
        if out_index % 100 < 2:
            print("  frame %4d / %d  %.0f s" % (out_index, total_frames, time.time() - t0), flush=True)
    vw.release()
    check(method(writer, 11, [])(writer), "Finalize")
    mfplat.MFShutdown()
    print("wrote %s (%.1f MB) and %s (%.1f MB) in %.0f s"
          % (silent, silent.stat().st_size / 1e6, voiced, voiced.stat().st_size / 1e6, time.time() - t0))

    data = json.loads(CHECKS.read_text(encoding="utf-8")) if CHECKS.exists() else {}
    data["natural_video"] = {
        "seconds": total, "frames": out_index, "fps": FPS,
        "silent": "video/demo_natural.mp4", "voiced": "video/demo_voiced.mp4",
        "audio": {"path": "video/narration_natural.wav", "sample_rate": NARR_SR,
                  "rate": 0, "items": items},
        "note": "page held at the end of each caption window until the sentence finishes; no audio time-stretch",
    }
    CHECKS.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
