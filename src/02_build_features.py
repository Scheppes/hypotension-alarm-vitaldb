# -*- coding: utf-8 -*-
"""02 · 把 3,508 个病例 CSV 做成一张特征表（每行 = 一个判断时刻）。

做四件事（任务包 3.1–3.4、3.6）：
  1. 逐秒判定低血压事件（MAP < 65 且连续 ≥ 60 秒），事件起点；
  2. 取候选判断时刻（第 600、630、660…秒），按条件 (a)(b)(c) 过滤；
  3. 特征只用 t 及之前的数据算；标签与审计列用整例数据算（这点错了正例会全变 0）；
  4. 按 caseid 关联病人背景表。

v2（第 2 期步骤 A）新增/改动：
  - `MAP_baseline` = 该病例最早的 300 个有效 MAP 的中位数；新增 `MAP_valid_upto_t`；
  - 生成 `minutes_since_anestart`（config 里的开关已打开）；
  - 另外输出 `data/events.parquet`（每行一次事件）；
  - `build_manifest_key` 带上 `FEATURE_RULES_VERSION`，规则一改旧分片自动作废。

跑法（在仓库根目录）：
    python src\\02_build_features.py                 # 全量
    python src\\02_build_features.py --limit 20      # 只跑前 20 例，先跑通
    python src\\02_build_features.py --force         # 忽略已有分片，全部重建
    python src\\02_build_features.py --align-check   # 只做 3.6 的时间对齐检查

中间产物分片在 data\\shards\\（不进仓库）；中断后重跑会跳过已完成的分片。
"""
import argparse
import ctypes
import gzip
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

STRING_COLS = list(C.STRING_BACKGROUND_COLS)
INT_COLS = ["caseid", "subjectid", "t_sec", "MAP_valid_upto_t"]
FLAG_COLS = ["y", "in_event_input", "emop"]


# ================================================================ 基础工具
def peak_rss_mb():
    """当前进程的峰值物理内存（MB），Windows 专用，失败返回 nan。"""
    try:
        import os

        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        k32 = ctypes.windll.kernel32
        handle = k32.OpenProcess(0x0410, False, os.getpid())   # QUERY_INFORMATION | VM_READ
        if not handle:
            return float("nan")
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
        k32.CloseHandle(handle)
        return pmc.PeakWorkingSetSize / 1024.0 ** 2 if ok else float("nan")
    except Exception:
        return float("nan")


def http_get(url):
    req = urllib.request.Request(url, headers=C.HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=C.HTTP_TIMEOUT_SEC) as r:
        raw = r.read()
    try:
        return gzip.decompress(raw)
    except Exception:
        return raw            # parquet 本身就是二进制，不是 gzip


def load_cases_table(force=False):
    """病人背景表：有缓存就读，没有就拉一次。"""
    if force or not C.CASES_TABLE_CSV.exists():
        C.CASES_TABLE_CSV.parent.mkdir(parents=True, exist_ok=True)
        C.CASES_TABLE_CSV.write_bytes(http_get(C.CASES_URL))
        print("已缓存背景表 → %s" % C.CASES_TABLE_CSV)
    return pd.read_csv(C.CASES_TABLE_CSV)


def valid_caseids():
    """有效病例 = event_summary.csv 里的 caseid（3,508 个），升序。"""
    ev = pd.read_csv(C.EVENT_SUMMARY_CSV, usecols=["caseid"])
    return sorted(int(x) for x in ev["caseid"])


# ================================================================ 事件
def event_segments(sec, mbp):
    """所有低血压事件段：起点秒、最后一秒、持续秒数、段内最低 MAP。

    MAP < 阈值且连续（按行，即逐秒）不少于 60 秒的一段算一次事件。
    缺失值 NaN 比较为 False，自然把连续段打断——与任务包、与 vitaldb/events.py 一致。
    """
    empty_i = np.empty(0, dtype=np.int64)
    low = (~np.isnan(mbp)) & (mbp < C.HYPOTENSION_THRESHOLD_MMHG)
    if not low.any():
        return empty_i, empty_i, empty_i, np.empty(0, dtype=float)
    d = np.diff(low.astype(np.int8))
    starts_i = np.flatnonzero(d == 1) + 1
    ends_i = np.flatnonzero(d == -1) + 1
    if low[0]:
        starts_i = np.concatenate(([0], starts_i))
    if low[-1]:
        ends_i = np.concatenate((ends_i, [len(low)]))
    keep = (ends_i - starts_i) >= C.EVENT_MIN_DURATION_SEC
    starts_i, ends_i = starts_i[keep], ends_i[keep]
    min_map = np.array([np.min(mbp[a:b]) for a, b in zip(starts_i, ends_i)], dtype=float)
    return (sec[starts_i].astype(np.int64), sec[ends_i - 1].astype(np.int64),
            (ends_i - starts_i).astype(np.int64), min_map)


def event_starts(sec, mbp):
    """低血压事件起点（秒）。与 event_segments 同一套实现，保证标签与事件表口径一致。"""
    return event_segments(sec, mbp)[0]


# ================================================================ 窗口统计
def _prefix(v, secf):
    """六个前缀和：有效个数、和、平方和、sec 和、sec² 和、sec×值 和。"""
    ok = ~np.isnan(v)
    x = np.where(ok, v, 0.0)
    ones = ok.astype(np.int64)
    sx_in = np.where(ok, secf, 0.0)
    return (np.concatenate(([0], np.cumsum(ones))),
            np.concatenate(([0.0], np.cumsum(x))),
            np.concatenate(([0.0], np.cumsum(x * x))),
            np.concatenate(([0.0], np.cumsum(sx_in))),
            np.concatenate(([0.0], np.cumsum(sx_in * secf))),
            np.concatenate(([0.0], np.cumsum(sx_in * x))))


def window_stats(v, sec, idx, w, pref=None):
    """对窗口 [t−w+1, t] 算 mean / min / std / slope。idx 是候选时刻对应的行号。

    有效点少于 MIN_POINTS_IN_WINDOW 个时四个统计量都记缺失。
    """
    if pref is None:
        pref = _prefix(v, sec.astype(np.float64))
    pc, ps, pq_, psx, psxx, psxy = pref
    lo = idx - w + 1
    hi = idx + 1
    lo = np.maximum(lo, 0)
    cnt = pc[hi] - pc[lo]
    ok = cnt >= C.MIN_POINTS_IN_WINDOW
    cnt_safe = np.where(cnt > 0, cnt, 1)

    s = ps[hi] - ps[lo]
    q = pq_[hi] - pq_[lo]
    sx = psx[hi] - psx[lo]
    sxx = psxx[hi] - psxx[lo]
    sxy = psxy[hi] - psxy[lo]

    mean = s / cnt_safe
    var = (q - s * s / cnt_safe) / np.maximum(cnt_safe - 1, 1)
    std = np.sqrt(np.maximum(var, 0.0))
    num = cnt_safe * sxy - sx * s
    den = cnt_safe * sxx - sx * sx
    slope = np.where(den != 0, num / np.where(den != 0, den, 1.0), np.nan) * C.SLOPE_TO_PER_MINUTE

    mn = pd.Series(v).rolling(w, min_periods=C.MIN_POINTS_IN_WINDOW).min().to_numpy()[idx]

    out = {}
    for name, arr in (("mean", mean), ("min", mn), ("std", std), ("slope", slope)):
        a = np.asarray(arr, dtype=np.float64).copy()
        a[~ok] = np.nan
        out[name] = a
    out["_cnt"] = cnt
    return out


def window_max(v, idx, w):
    return pd.Series(v).rolling(w, min_periods=C.MIN_POINTS_IN_WINDOW).max().to_numpy()[idx]


def window_count(idx, w, count_prefix):
    """窗口 [t−w+1, t] 内的有效点个数。count_prefix 是「有效指示」的前缀和。"""
    lo = np.maximum(idx - w + 1, 0)
    hi = idx + 1
    return count_prefix[hi] - count_prefix[lo]


# ================================================================ 单例特征
def case_features(cid, meta, split):
    """算一个病例的整张表（只保留通过 (a)(b)(c) 的候选时刻）。"""
    wanted = {src for _, src in C.SIGNALS} | {"sec"}
    df = pd.read_csv(C.CASES_DIR / ("%d.csv" % cid), usecols=lambda c: c in wanted)
    for _, src in C.SIGNALS:
        if src not in df.columns:            # 该例根本没测这一路
            df[src] = np.nan

    sec = df["sec"].to_numpy(dtype=np.int64)
    s0 = int(sec[0])
    if not np.array_equal(sec - s0, np.arange(len(sec))):
        raise SystemExit("病例 %d 的 sec 不是连续整数，任务包的前提不成立，停止" % cid)

    mbp = df["ART_MBP"].to_numpy(dtype=float)
    valid_map = ~np.isnan(mbp)
    if valid_map.sum() < C.BASELINE_MIN_VALID:
        return None, {"candidates": 0, "excluded_a": 0, "excluded_b": 0, "excluded_c": 0,
                      "kept": 0, "events": 0}

    starts = event_starts(sec, mbp)
    last_valid_sec = int(sec[valid_map].max())

    # ---- 候选时刻与 (a)(b)(c)
    cand = np.arange(C.CANDIDATE_FIRST_SEC, int(sec[-1]) + 1, C.CANDIDATE_STEP_SEC, dtype=np.int64)
    idx_all = cand - s0
    map_pref = _prefix(mbp, sec.astype(np.float64))
    valid_in_input = window_count(idx_all, C.INPUT_WINDOW_SEC, map_pref[0])
    v_at_t = mbp[idx_all]

    # 三条排除条件，按 (a) → (b) → (c) 的顺序判定：一个候选时刻只记在它最先不满足的那条里
    bad_a = valid_in_input < C.INPUT_MIN_VALID_SEC
    bad_b = (~bad_a) & ((last_valid_sec - cand) < C.MIN_REMAINING_SEC)
    bad_c = (~bad_a) & (~bad_b) & (~np.isnan(v_at_t)) & (v_at_t < C.MIN_MAP_AT_T)
    keep = ~(bad_a | bad_b | bad_c)

    counters = {
        "candidates": int(len(cand)),
        "excluded_a": int(bad_a.sum()),
        "excluded_b": int(bad_b.sum()),
        "excluded_c": int(bad_c.sum()),
        "kept": int(keep.sum()),
        "events": int(len(starts)),
    }
    if keep.sum() == 0:
        return None, counters

    t = cand[keep]
    idx = idx_all[keep]
    secf = sec.astype(np.float64)

    feats = {}
    for key, src in C.SIGNALS:
        v = df[src].to_numpy(dtype=float)
        pref = _prefix(v, secf)
        for w in C.WINDOWS_SEC:
            st = window_stats(v, sec, idx, w, pref=pref)
            for stat in C.STATS:
                feats["%s_w%d_%s" % (key, w, stat)] = st[stat]

    # MAP_w600_max
    feats["MAP_w600_max"] = window_max(mbp, idx, C.MAP_MAX_WINDOW_SEC)

    # 脉压
    sbp = df["ART_SBP"].to_numpy(dtype=float)
    dbp = df["ART_DBP"].to_numpy(dtype=float)
    pp = np.where(~np.isnan(sbp) & ~np.isnan(dbp), sbp - dbp, np.nan)
    pp_pref = _prefix(pp, secf)
    pp_st = window_stats(pp, sec, idx, C.PP_WINDOW_SEC, pref=pp_pref)
    feats["PP_w300_mean"] = pp_st["mean"]
    feats["PP_w300_std"] = pp_st["std"]

    # 衍生
    m600 = feats["MAP_w600_mean"]
    feats["MAP_cv_w600"] = np.where((~np.isnan(m600)) & (m600 > 0),
                                    feats["MAP_w600_std"] / np.where(m600 > 0, m600, 1.0), np.nan)
    feats["MAP_drop_from_w600"] = feats["MAP_w60_mean"] - m600
    for tag, level in C.MAP_LOW_LEVELS:
        below = ((~np.isnan(mbp)) & (mbp < level)).astype(np.int64)
        feats["MAP_below%s_sec_w600" % tag] = window_count(
            idx, C.MISSING_FRAC_WINDOW_SEC, np.concatenate(([0], np.cumsum(below)))).astype(float)
    for key, src in (("MAP", "ART_MBP"), ("HR", "HR"), ("SPO2", "PLETH_SPO2")):
        v = df[src].to_numpy(dtype=float)
        cnt = window_count(idx, C.MISSING_FRAC_WINDOW_SEC, _prefix(v, secf)[0])
        # 分母是窗口里实际有记录的行数：记录不从第 0 秒开始时，最早几个判断时刻的窗口会短于 600 行
        den = np.minimum(idx + 1, C.MISSING_FRAC_WINDOW_SEC).astype(float)
        feats["%s_missing_frac_w600" % key] = 1.0 - cnt / den

    # 基线（第 2 期新定义）：该病例最早的 300 个有效 MAP 值的中位数。
    # 只用「最早的一段」，所以不会随之后的低血压往下漂。行级再要求「截至 t 已经攒够 300 个」，
    # 于是每一行的基线都只用得到 t 之前的数据，没有偷看未来。
    valid_rows = np.flatnonzero(valid_map)
    if len(valid_rows) >= C.BASELINE_EARLY_N:
        baseline = float(np.median(mbp[valid_rows[:C.BASELINE_EARLY_N]]))
    else:
        baseline = np.nan
    n_upto = map_pref[0][idx + 1].astype(np.int32)          # 截至 t（含）的有效 MAP 秒数
    base_row = np.where(n_upto >= C.BASELINE_EARLY_N, baseline, np.nan)
    feats["MAP_valid_upto_t"] = n_upto
    feats["MAP_baseline"] = base_row
    feats["MAP_minus_baseline_w300"] = feats["MAP_w300_mean"] - base_row

    # 标签与审计（整例算）
    i1 = np.searchsorted(starts, t, side="right")
    i_hi = np.searchsorted(starts, t + C.HORIZON_SEC, side="right")
    i0 = np.searchsorted(starts, t - C.INPUT_WINDOW_SEC, side="right")
    y = (i_hi > i1).astype(np.int8)
    if len(starts):
        has_next = i1 < len(starts)
        nxt = np.where(has_next, starts[np.minimum(i1, len(starts) - 1)] - t, np.nan).astype(float)
    else:
        nxt = np.full(len(t), np.nan)
    in_event = ((i1 - i0) > 0).astype(np.int8)

    out = pd.DataFrame(feats)
    out.insert(0, "caseid", np.int32(cid))
    out.insert(1, "subjectid", np.int32(int(meta["subjectid"])))
    out.insert(2, "t_sec", t.astype(np.int32))
    out.insert(3, "split", split)
    out.insert(4, "y", y)
    out.insert(5, "in_event_input", in_event)
    out.insert(6, "next_event_offset_sec", nxt)
    out.insert(7, "minutes_since_record_start", (t / 60.0).astype(float))
    if C.GENERATE_MINUTES_SINCE_ANESTART:
        out.insert(8, "anestart_offset_min", float((meta["anestart"] - meta["casestart"]) / 60.0))
        out.insert(9, "minutes_since_anestart",
                   t / 60.0 - float((meta["anestart"] - meta["casestart"]) / 60.0))
    else:
        out.insert(8, "anestart_offset_min", float((meta["anestart"] - meta["casestart"]) / 60.0))

    for col in C.BACKGROUND_COLS:
        out[col] = meta[col]

    counters["max_sec_minus_caseend"] = int(sec[-1] - int(meta["caseend"]))
    return out, counters


# ================================================================ 列与 schema
def ordered_columns():
    cols = ["caseid", "subjectid", "t_sec", "split", "y", "in_event_input",
            "next_event_offset_sec", "minutes_since_record_start"]
    if C.GENERATE_MINUTES_SINCE_ANESTART:
        cols += ["anestart_offset_min", "minutes_since_anestart"]
    else:
        cols += ["anestart_offset_min"]
    cols += list(C.BACKGROUND_COLS)
    for key, _ in C.SIGNALS:
        for w in C.WINDOWS_SEC:
            for stat in C.STATS:
                cols.append("%s_w%d_%s" % (key, w, stat))
    cols.append("MAP_w600_max")
    cols += ["PP_w300_mean", "PP_w300_std", "MAP_cv_w600", "MAP_drop_from_w600"]
    cols += ["MAP_below%s_sec_w600" % tag for tag, _ in C.MAP_LOW_LEVELS]
    cols += ["MAP_missing_frac_w600", "HR_missing_frac_w600", "SPO2_missing_frac_w600"]
    cols += ["MAP_valid_upto_t", "MAP_baseline", "MAP_minus_baseline_w300"]
    return cols


def arrow_schema(columns):
    fields = []
    for c in columns:
        if c in INT_COLS:
            fields.append(pa.field(c, pa.int32()))
        elif c in FLAG_COLS:
            fields.append(pa.field(c, pa.int8()))
        elif c in STRING_COLS or c == "split":
            fields.append(pa.field(c, pa.string()))
        else:
            fields.append(pa.field(c, pa.float32()))
    return pa.schema(fields)


def cast_to_schema(df, columns, schema):
    df = df.reindex(columns=columns)
    for c in columns:
        if c in STRING_COLS or c == "split":
            df[c] = df[c].astype(object)
            df[c] = df[c].where(df[c].notna(), None)
        elif c in INT_COLS:
            df[c] = df[c].astype(np.int32)
        elif c in FLAG_COLS:
            df[c] = df[c].astype(np.int8)
        else:
            df[c] = df[c].astype(np.float32)
    return pa.Table.from_pandas(df, schema=schema, preserve_index=False)


# ================================================================ 构建
def build_batch(caseids, splits_map, table_idx, columns, schema):
    frames, counters = [], []
    for cid in caseids:
        out, cnt = case_features(cid, table_idx.loc[cid], splits_map[cid])
        if out is not None:
            frames.append(out)
        counters.append(cnt)
    if frames:
        df = pd.concat(frames, ignore_index=True)
    else:
        df = pd.DataFrame(columns=columns)
    return cast_to_schema(df, columns, schema), counters


def sum_counters(list_of_dicts):
    keys = ("candidates", "excluded_a", "excluded_b", "excluded_c", "kept", "events")
    out = {k: int(sum(d.get(k, 0) for d in list_of_dicts)) for k in keys}
    diffs = [d["max_sec_minus_caseend"] for d in list_of_dicts if "max_sec_minus_caseend" in d]
    out["n_cases_with_rows"] = int(sum(1 for d in list_of_dicts if d.get("kept", 0) > 0))
    out["n_cases"] = int(len(list_of_dicts))
    if diffs:
        arr = np.asarray(diffs, dtype=float)
        out["max_sec_minus_caseend"] = {
            "median": float(np.median(arr)), "p05": float(np.percentile(arr, 5)),
            "p95": float(np.percentile(arr, 95)), "min": float(arr.min()), "max": float(arr.max())}
    return out


def build_manifest_key(limit):
    # rules_version 一改，旧分片全部作废：防止「改了规则却复用旧分片」
    return {"limit": int(limit), "batch_size": int(C.BATCH_CASES),
            "rules_version": str(C.FEATURE_RULES_VERSION)}


def assemble(columns, schema, shard_files):
    """把分片顺序写出 features.parquet，同时统计每列的缺失/极值。"""
    stats = {c: {"notna": 0, "min": np.inf, "max": -np.inf} for c in columns}
    n_rows = 0
    writer = pq.ParquetWriter(C.FEATURES_PARQUET, schema, compression="zstd")
    try:
        for f in shard_files:
            tbl = pq.read_table(f, schema=schema)
            writer.write_table(tbl)
            df = tbl.to_pandas()
            n_rows += len(df)
            for c in columns:
                s = df[c]
                nn = int(s.notna().sum())
                stats[c]["notna"] += nn
                if c not in STRING_COLS and c != "split" and nn:
                    vals = pd.to_numeric(s, errors="coerce")
                    stats[c]["min"] = min(stats[c]["min"], float(np.nanmin(vals.to_numpy(dtype=float))))
                    stats[c]["max"] = max(stats[c]["max"], float(np.nanmax(vals.to_numpy(dtype=float))))
            del df, tbl
    finally:
        writer.close()
    return n_rows, stats


def build_events_table(caseids):
    """data/events.parquet：每行一次低血压事件。

    列：caseid、start_sec（段的第一秒）、end_sec（段的最后一秒）、n_sec、min_map（段内最低 MAP）。
    单独走一遍、只读 sec 与 ART_MBP 两列，是为了让事件表与 vitaldb/events.py、
    event_summary.csv 的口径完全一致（不受特征行过滤的影响）。
    """
    rows = []
    t0 = time.time()
    for i, cid in enumerate(caseids, 1):
        d = pd.read_csv(C.CASES_DIR / ("%d.csv" % cid), usecols=lambda c: c in ("sec", "ART_MBP"))
        if "ART_MBP" not in d.columns:
            continue
        st, en, ns, mm = event_segments(d["sec"].to_numpy(dtype=np.int64),
                                        d["ART_MBP"].to_numpy(dtype=float))
        for a, b, c_, m in zip(st, en, ns, mm):
            rows.append((int(cid), int(a), int(b), int(c_), float(m)))
        if i % 500 == 0:
            print("  事件表：%d / %d 例，累计 %s 次事件（%.0f 秒）"
                  % (i, len(caseids), format(len(rows), ","), time.time() - t0), flush=True)

    df = pd.DataFrame(rows, columns=["caseid", "start_sec", "end_sec", "n_sec", "min_map"])
    schema = pa.schema([pa.field("caseid", pa.int32()), pa.field("start_sec", pa.int32()),
                        pa.field("end_sec", pa.int32()), pa.field("n_sec", pa.int32()),
                        pa.field("min_map", pa.float32())])
    if len(df):
        df["caseid"] = df["caseid"].astype(np.int32)
        df["start_sec"] = df["start_sec"].astype(np.int32)
        df["end_sec"] = df["end_sec"].astype(np.int32)
        df["n_sec"] = df["n_sec"].astype(np.int32)
        df["min_map"] = df["min_map"].astype(np.float32)
    else:
        df = df.astype({"caseid": np.int32, "start_sec": np.int32, "end_sec": np.int32,
                        "n_sec": np.int32, "min_map": np.float32})
    pq.write_table(pa.Table.from_pandas(df, schema=schema, preserve_index=False),
                   C.EVENTS_PARQUET, compression="zstd")
    print("事件表：%s 次事件 → %s（用时 %.0f 秒）"
          % (format(len(df), ","), C.EVENTS_PARQUET, time.time() - t0), flush=True)
    return len(df)


def write_data_dictionary(stats, n_rows, columns, elapsed):
    lines = []
    lines.append("# 数据字典 · 特征表")
    lines.append("")
    lines.append("> 由 `src/02_build_features.py` 自动生成，请勿手改。")
    lines.append("> 表：`data/features.parquet`，%s 行 × %d 列；生成用时 %.1f 分钟。" % (format(n_rows, ","), len(columns), elapsed / 60.0))
    lines.append("")
    lines.append("每一行 = 一次手术中的一个判断时刻（t 从第 600 秒起，每 30 秒一个候选）。"
                 "特征只用 t 及之前的数据；`y`、`in_event_input`、`next_event_offset_sec` 用整例数据算。")
    lines.append("")
    lines.append("| 列名 | 中文含义 | 单位 | 缺失率 | 最小值 | 最大值 |")
    lines.append("|---|---|---|---|---|---|")
    for c in columns:
        cn, unit = column_meaning(c)
        miss = 1.0 - stats[c]["notna"] / n_rows if n_rows else float("nan")
        if c in STRING_COLS or c == "split":
            lo = hi = "—"
        elif c in INT_COLS or c in FLAG_COLS:
            lo = "%d" % stats[c]["min"] if np.isfinite(stats[c]["min"]) else "—"
            hi = "%d" % stats[c]["max"] if np.isfinite(stats[c]["max"]) else "—"
        else:
            lo = "%.6g" % stats[c]["min"] if np.isfinite(stats[c]["min"]) else "—"
            hi = "%.6g" % stats[c]["max"] if np.isfinite(stats[c]["max"]) else "—"
        lines.append("| `%s` | %s | %s | %.2f%% | %s | %s |" % (c, cn, unit, miss * 100, lo, hi))
    lines.append("")
    lines.append("## 口径备注")
    lines.append("")
    lines.append("- 窗口 `w` 指从 `t−w+1` 到 `t`（两头都算）的 w 秒；窗口内有效值少于 10 个时，该窗口的 mean/min/std/slope 都记缺失。")
    lines.append("- `slope` 是把窗口内每个有效点当作 (秒, 值) 做最小二乘直线拟合，斜率 × 60，单位「每分钟」。")
    lines.append("- `std` 是样本标准差（自由度 n−1）。")
    lines.append("- `PP` = 同一秒 SBP − DBP，两者都有值才算。")
    lines.append("- 缺失值统一为空（NaN），没有用 0 或均值填补。")
    lines.append("- `MAP_baseline`（v2 新定义）= 该病例**最早的 300 个有效 MAP 值**的中位数；"
                 "行级只在 `MAP_valid_upto_t ≥ 300` 时才有值。所以每一行的基线都只用得到该行之前的血压。")
    lines.append("- 另有一张事件表 `data/events.parquet`：每行一次低血压事件，"
                 "列为 caseid / start_sec（段的第一秒）/ end_sec（段的最后一秒）/ n_sec / min_map。")
    if C.GENERATE_MINUTES_SINCE_ANESTART:
        lines.append("- `minutes_since_anestart` = `t_sec/60 − anestart_offset_min`（第 2 期放开：`sec=0` 即记录起点）。")
    else:
        lines.append("- `minutes_since_anestart` 未生成：3.6 的时间对齐检查未通过（详见 `reports/phase1_report.md` 第 4 节）。")
    C.DATA_DICT_MD.write_text("\n".join(lines), encoding="utf-8")


def column_meaning(c):
    if c in C.COLUMN_MEANINGS:
        return C.COLUMN_MEANINGS[c]
    if c == "split":
        return C.COLUMN_MEANINGS["split"]
    # {信号}_w{窗口}_{统计量}
    for key, _ in C.SIGNALS:
        for w in C.WINDOWS_SEC:
            for stat in C.STATS:
                if c == "%s_w%d_%s" % (key, w, stat):
                    cn, unit = C.SIGNAL_LABELS[key]
                    return ("%s：%d 秒窗口内有效值的%s" % (cn, w, C.STAT_LABELS[stat]),
                            unit if stat != "slope" else unit + "/分")
    return ("（未登记含义）", "—")


# ================================================================ 3.6 对齐检查
def align_check():
    table = load_cases_table().set_index("caseid")
    print("3.6 时间对齐检查：parquet 的 min(dt) 与背景表 casestart 比")
    print("%-8s %-20s %-14s %-16s %s" % ("caseid", "min(dt) (parquet)", "casestart", "差值 (秒)", "|差值|≤5?"))
    diffs = []
    for cid in C.ALIGN_CHECK_CASEIDS:
        raw = http_get(C.PARQUET_URL_TEMPLATE.format(caseid=cid))
        df = pd.read_parquet(io.BytesIO(raw), columns=["dt"])
        dt_min = float(df["dt"].min())
        del df, raw
        cs = float(table.loc[cid, "casestart"])
        diff = dt_min - cs
        diffs.append(diff)
        print("%-8d %-20.3f %-14.1f %-16.1f %s" % (cid, dt_min, cs, diff, abs(diff) <= C.ALIGN_TOLERANCE_SEC))
    ok = all(abs(d) <= C.ALIGN_TOLERANCE_SEC for d in diffs)
    print("")
    print("对齐成立：%s" % ok)
    print("→ %s minutes_since_anestart" % ("生成" if ok else "不生成"))
    # 3.6.4 分布
    ev = pd.read_csv(C.EVENT_SUMMARY_CSV, usecols=["caseid"])
    sub = table.loc[table.index.isin(ev["caseid"])]
    off = (sub["anestart"] - sub["casestart"]) / 60.0
    print("")
    print("anestart_offset_min 分布（%d 例）：min %.1f  p5 %.1f  中位 %.1f  p95 %.1f  max %.1f"
          % (len(off), off.min(), off.quantile(0.05), off.median(), off.quantile(0.95), off.max()))
    return 0


# ================================================================ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个有效病例")
    ap.add_argument("--force", action="store_true", help="忽略已有分片，重建")
    ap.add_argument("--align-check", action="store_true", help="只做 3.6 的时间对齐检查")
    args = ap.parse_args()

    if args.align_check:
        return align_check()

    t_start = time.time()
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    C.SHARDS_DIR.mkdir(parents=True, exist_ok=True)

    table = load_cases_table()
    table_idx = table.set_index("caseid")
    with open(C.SPLITS_JSON, encoding="utf-8") as fh:
        splits = json.load(fh)
    splits_map = {}
    for name in C.SPLIT_NAMES:
        for s in splits[name]:
            splits_map[int(s)] = name

    caseids = valid_caseids()
    if args.limit:
        caseids = caseids[:args.limit]
    print("有效病例 %d 例%s；开始处理" % (len(caseids), "（--limit %d）" % args.limit if args.limit else ""))

    # 病例 → split
    case_split = {}
    for cid in caseids:
        sid = int(table_idx.loc[cid, "subjectid"])
        case_split[cid] = splits_map[sid]
    print("病例覆盖三份：%s" % {k: sum(1 for v in case_split.values() if v == k) for k in C.SPLIT_NAMES})

    columns = ordered_columns()
    schema = arrow_schema(columns)

    batches = [caseids[i:i + C.BATCH_CASES] for i in range(0, len(caseids), C.BATCH_CASES)]
    manifest_path = C.SHARDS_DIR / "manifest.json"
    manifest = {"key": build_manifest_key(args.limit), "batches": {}}
    if manifest_path.exists() and not args.force:
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("key") == manifest["key"]:
            manifest["batches"] = old.get("batches", {})

    all_counters = []
    shard_files = []
    for bi, batch in enumerate(batches):
        fname = "batch_%03d.parquet" % bi
        fpath = C.SHARDS_DIR / fname
        rec = manifest["batches"].get(str(bi))
        if (not args.force) and rec and rec.get("caseids") == batch and fpath.exists():
            all_counters.extend(rec["counters"])
            shard_files.append(fpath)
            print("[%d/%d] 跳过已完成分片 %s（%d 行）" % (bi + 1, len(batches), fname, rec["rows"]))
            continue
        t0 = time.time()
        tbl, counters = build_batch(batch, case_split, table_idx, columns, schema)
        pq.write_table(tbl, fpath, compression="zstd")
        rows = int(tbl.num_rows)
        manifest["batches"][str(bi)] = {"caseids": batch, "rows": rows, "counters": counters,
                                        "seconds": round(time.time() - t0, 2)}
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        all_counters.extend(counters)
        shard_files.append(fpath)
        done_rows = sum(manifest["batches"][str(j)]["rows"] for j in range(bi + 1) if str(j) in manifest["batches"])
        el = time.time() - t_start
        print("[%d/%d] %s  %d 行  累计 %s 行  用时 %.0f 秒  ETA %.0f 分钟"
              % (bi + 1, len(batches), fname, rows, format(done_rows, ","), el,
                 (el / (bi + 1)) * (len(batches) - bi - 1) / 60.0), flush=True)

    t_assemble = time.time()
    n_rows, stats = assemble(columns, schema, shard_files)
    elapsed = time.time() - t_start
    build_elapsed = t_assemble - t_start

    counters = sum_counters(all_counters)
    counters["n_rows"] = int(n_rows)
    counters["n_columns"] = int(len(columns))
    counters["build_seconds"] = round(build_elapsed, 1)
    counters["assemble_seconds"] = round(time.time() - t_assemble, 1)
    counters["peak_rss_mb"] = round(peak_rss_mb(), 1)
    counters["parquet_mb"] = round(C.FEATURES_PARQUET.stat().st_size / 1024.0 ** 2, 1)

    # 事件表（每行一次事件）
    t_ev = time.time()
    counters["events_table_total"] = int(build_events_table(caseids))
    counters["events_table_seconds"] = round(time.time() - t_ev, 1)

    (C.SHARDS_DIR / "counters.json").write_text(json.dumps(counters, ensure_ascii=False, indent=2),
                                                encoding="utf-8")

    write_data_dictionary(stats, n_rows, columns, elapsed)

    print("")
    print("完成：%s 行 × %d 列 → %s" % (format(n_rows, ","), len(columns), C.FEATURES_PARQUET))
    print("  候选时刻 %s；排除 (a) %s / (b) %s / (c) %s；保留 %s"
          % (format(counters["candidates"], ","), format(counters["excluded_a"], ","),
             format(counters["excluded_b"], ","), format(counters["excluded_c"], ","),
             format(counters["kept"], ",")))
    print("  事件总数 %d（应为 %d）；事件表 %d 行；有行的病例 %d / %d"
          % (counters["events"], C.EXPECTED_TOTAL_EVENTS, counters["events_table_total"],
             counters["n_cases_with_rows"], counters["n_cases"]))
    print("  构建 %.1f 分钟，峰值内存 %.0f MB，parquet %.1f MB"
          % (build_elapsed / 60.0, counters["peak_rss_mb"], counters["parquet_mb"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
