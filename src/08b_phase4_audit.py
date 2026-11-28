# -*- coding: utf-8 -*-
"""第 4 期 B 路：审计与压力测试（B1–B4）。

任务包：`任务包\\第4期_审计与压力测试.md` V1.0 第 4 节。
本脚本只写 `results/phase4/b_*` 与 `reports/phase4b_*`，其余一律只读。

四个问题
  B1 换低血压定义（60 / 70）：事件重算、冻结的分数与阈值重评、理论上界重做；
  B2 分层：age / asa / emop / optype，固定型，预算 1 和 2，按病人重抽样区间；
  B3 考试份预算 2 主模型：漏得最多的 5 台、最吵的 5 台，逐事件与逐警报；
  B4 状态型警报的机制：预算 2、三个选手，逐声警报的状态持续、快速重触发、占住期间漏掉的事件。

口径全部照任务包第 2 节：
  事件 = ART_MBP < 阈值 连续不少于 60 秒（缺失打断）；判断时刻 = 600、630、660…；
  警报 = 分数不低于阈值就响，响后 600 秒不再响；响后 300 秒内出现事件起点算真警报；
  误报/小时的分母是 event_summary.csv 的 dur_h 按份求和；区间按病人重抽样 1000 次、种子 2026。

跑法：python 08b_phase4_audit.py            # 全做
      python 08b_phase4_audit.py --steps b2,b3,b4 --reuse-b1   # 调试用，复用已有的 b_events
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()

# ---------------------------------------------------------------- 路径（用 __file__ 推导，避开命令行路径改写）
SRC = Path(__file__).resolve().parent
REPO = SRC.parent
PROJECT = REPO.parent
CASES_DIR = PROJECT / "vitaldb" / "cases"
EVENT_SUMMARY = PROJECT / "vitaldb" / "event_summary.csv"
DATA = REPO / "data"
RESULTS = REPO / "results"
OUT = RESULTS / "phase4"
REPORTS = REPO / "reports"
FEATURES = DATA / "features.parquet"
EVENTS = DATA / "events.parquet"
SPLITS_JSON = DATA / "splits.json"
FROZEN = RESULTS / "phase3_frozen.json"
SC_VAL_P2 = RESULTS / "phase2_scores_val.parquet"
SC_VAL_P3 = RESULTS / "phase3_scores_val.parquet"
SC_TEST = RESULTS / "phase3_scores_test.parquet"
PC = {"val": RESULTS / "phase3_per_case_val.parquet", "test": RESULTS / "phase3_per_case_test.parquet"}
LD = {"val": RESULTS / "phase3_leads_val.parquet", "test": RESULTS / "phase3_leads_test.parquet"}
UA_TEST = RESULTS / "phase3_unalertable_per_event_test.parquet"

# ---------------------------------------------------------------- 常量（任务包第 2、4 节）
SPLITS = ("val", "test")
MODELS4 = ("rule_map", "rule_slope", "lr_map", "gbt_main")
BASE3 = ("rule_map", "rule_slope", "lr_map")
MAIN = "gbt_main"
SCORE_COLS = {"rule_map": "score_rule_map", "rule_slope": "score_rule_slope",
              "lr_map": "score_lr_map", "gbt_main": "score_gbt"}
BUDGETS = (0.25, 0.5, 1.0, 2.0, 4.0, 6.0)
STATE_MODELS = ("gbt_main", "lr_map", "rule_map")
STRAT_BUDGETS = (1, 2)
THRS = (60, 70)
STATE_BUDGET = 2

REFRACTORY_SEC = 600          # 固定型：响后 600 秒不再响
HORIZON_SEC = 300             # 一声警报只管它之后 300 秒
RESET_SEC = 60                # 状态型：解除后 60 秒才能再触发
QUICK_SEC = 120               # 快速重触发：距上一次解除不超过 120 秒
EVENT_MIN_SEC = 60
CAND_FIRST, CAND_STEP = 600, 30
CURRENT_TAU = -65.0
CURRENT_MODEL = "rule_map_threshold65"
BOOT_N, BOOT_SEED = 1000, 2026

METRIC_COLS = ["false_alarms_per_hour", "n_alarms", "n_true", "n_false", "ppv", "true_per_100_alarms",
               "n_events", "n_detected", "detection_rate", "median_lead_min", "mean_lead_min",
               "lead_per_event_min", "missed_fraction"]
CURVE_COLS = ["mode", "model", "budget", "threshold"] + METRIC_COLS

# 冻结的原始文件清单（只用于「我有没有碰过它们」的自检：开工时记哈希，收尾时再记一次）
FROZEN_DIRS = [DATA, REPO / "models"]
FROZEN_FILES = [REPO / "config.py", REPO / "README.md", REPO / "requirements.txt", REPO / ".gitignore"]
FROZEN_GLOBS = ["src/0[1-7]_*.py", "results/phase2_*", "results/phase3_*", "reports/phase1*", "reports/phase2*", "reports/phase3*"]


def log(msg):
    print("[%6.1f 秒] %s" % (time.time() - T0, msg), flush=True)


def peak_mem_mb():
    """本进程的峰值工作集（MB）；取不到就留空。"""
    try:
        import ctypes
        import ctypes.wintypes as wt

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        fn = k32.K32GetProcessMemoryInfo
        fn.argtypes = [wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]
        fn.restype = wt.BOOL
        k32.GetCurrentProcess.restype = wt.HANDLE
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / 1e6, 0)
        return float("nan")
    except Exception:
        return float("nan")


def fmt_budget(b):
    return "%g" % float(b)


def sha256_file(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


# ---------------------------------------------------------------- 原始病例文件与事件段
def raw_map(cid):
    """(sec, ART_MBP) 两个数组；只读用得到的列。文件不在或没有这一列返回 None。"""
    p = CASES_DIR / ("%d.csv" % int(cid))
    if not p.exists():
        return None
    d = pd.read_csv(p, usecols=lambda c: c in ("sec", "ART_MBP"))
    if "ART_MBP" not in d.columns:
        return None
    return d["sec"].to_numpy(dtype=np.int64), d["ART_MBP"].to_numpy(dtype=float)


def events_thr(sec, mbp, thr):
    """任务包 2.3：ART_MBP < thr 的连续秒算一段（缺失打断），不少于 60 秒才算事件。
    返回 (start_sec, end_sec, n_sec, min_map)。与 repo/src/02_build_features.py 的 event_segments 同一算法。"""
    empty_i, empty_f = np.empty(0, dtype=np.int64), np.empty(0, dtype=float)
    low = (~np.isnan(mbp)) & (mbp < thr)
    if not low.any():
        return empty_i, empty_i, empty_i, empty_f
    d = np.diff(np.concatenate(([0], low.astype(np.int8), [0])))
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    keep = (e - s) >= EVENT_MIN_SEC
    s, e = s[keep], e[keep]
    if len(s) == 0:
        return empty_i, empty_i, empty_i, empty_f
    mn = np.array([float(np.min(mbp[a:b])) for a, b in zip(s, e)], dtype=float)
    return sec[s].astype(np.int64), sec[e - 1].astype(np.int64), (e - s).astype(np.int64), mn


# ---------------------------------------------------------------- 固定型警报模拟（任务包 2.4）
def fires_fixed(t, above):
    tl = t.tolist()
    last, out = None, []
    for k in np.flatnonzero(above).tolist():
        if last is None or tl[k] - last >= REFRACTORY_SEC:
            out.append(tl[k])
            last = tl[k]
    return out


def simulate(t, score, starts, tau):
    """一台手术、一个阈值：返回 (n_true, n_false, detected)。detected 每条 = (事件起点, 提前秒, 警报时刻)。"""
    t = np.asarray(t, dtype=np.int64)
    starts = np.sort(np.asarray(starts, dtype=np.int64))
    above = np.asarray(score, dtype=float) >= tau          # 缺失 → False
    fires = np.asarray(fires_fixed(t, above), dtype=np.int64)
    if len(fires) == 0 or len(starts) == 0:
        return 0, int(len(fires)), []
    lo = np.searchsorted(starts, fires, side="right")
    hi = np.searchsorted(starts, fires + HORIZON_SEC, side="right")
    is_true = hi > lo
    ta = fires[is_true]
    if len(ta) == 0:
        return 0, int(len(fires)), []
    pos = np.searchsorted(ta, starts - HORIZON_SEC, side="left")
    inside = (pos < len(ta)) & (ta[np.minimum(pos, len(ta) - 1)] < starts)
    det = [(int(s), int(s - ta[p]), int(ta[p])) for s, p in zip(starts[inside].tolist(), pos[inside].tolist())]
    return int(len(ta)), int(len(fires) - len(ta)), det


def run_all(groups, tau):
    out = []
    for cid, t, sc, st in groups:
        n_true, n_false, det = simulate(t, sc, st, tau)
        out.append((cid, n_true + n_false, n_true, n_false, len(st), len(det), det))
    return out


def summarize(res, hours):
    n_alarms = sum(r[1] for r in res)
    n_true = sum(r[2] for r in res)
    n_events = sum(r[4] for r in res)
    n_det = sum(r[5] for r in res)
    leads = np.array([d[1] for r in res for d in r[6]], dtype=float)
    div = lambda a, b: float(a / b) if b else float("nan")
    return {"false_alarms_per_hour": div(n_false := sum(r[3] for r in res), hours),
            "n_alarms": int(n_alarms), "n_true": int(n_true), "n_false": int(n_false),
            "ppv": div(n_true, n_alarms), "true_per_100_alarms": div(100.0 * n_true, n_alarms),
            "n_events": int(n_events), "n_detected": int(n_det), "detection_rate": div(n_det, n_events),
            "median_lead_min": float(np.median(leads) / 60.0) if len(leads) else float("nan"),
            "mean_lead_min": float(np.mean(leads) / 60.0) if len(leads) else float("nan"),
            "lead_per_event_min": div(float(leads.sum() / 60.0), n_events),
            "missed_fraction": div(n_events - n_det, n_events)}


def oracle_fixed(t_avail, starts):
    """理论上界（第 2b 期 3.6 的动态规划）：零误报、预知事件时最多抓到多少。返回 (n_alarms, detected, alarm_times)。"""
    T = np.asarray(t_avail, dtype=np.int64)
    S = np.sort(np.asarray(starts, dtype=np.int64))
    n = len(T)
    if n == 0:
        return 0, [], []
    lo = np.searchsorted(S, T, side="right")
    hi = np.searchsorted(S, T + HORIZON_SEC, side="right")
    cov = (hi - lo).astype(np.int64)
    nxt = np.searchsorted(T, T + REFRACTORY_SEC, side="left").astype(np.int64)
    f = np.zeros(n + 1, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        best = f[i + 1]
        if cov[i] >= 1:
            best = max(best, cov[i] + f[nxt[i]])
        f[i] = best
    alarms, detected, i = [], [], 0
    while i < n:
        if cov[i] >= 1 and cov[i] + f[nxt[i]] >= f[i + 1]:
            alarms.append(int(T[i]))
            detected.extend(S[lo[i]:hi[i]].tolist())
            i = int(nxt[i])
        else:
            i += 1
    return len(alarms), [int(x) for x in detected], alarms


def build_groups(df, score_col, starts_by):
    gs = []
    for cid, g in df.groupby("caseid", sort=True):
        gs.append((int(cid), g["t_sec"].to_numpy(dtype=np.int64), g[score_col].to_numpy(dtype=float),
                   starts_by.get(int(cid), np.empty(0, dtype=np.int64))))
    return gs


def state_alarm_rows(t, score, tau):
    """任务包 B4：状态型逐警报表。返回 (trigger, release, gap)；release / gap 可含缺失。"""
    tl = np.asarray(t).tolist()
    sl = np.asarray(score, dtype=float).tolist()
    in_alarm, last_release = False, None
    trig, rel, gap = [], [], []
    for k in range(len(tl)):
        s = sl[k]
        above = (s == s) and (s >= tau)
        if in_alarm:
            if not above:
                in_alarm = False
                last_release = tl[k]
                rel.append(float(tl[k]))
        elif above and (last_release is None or tl[k] - last_release >= RESET_SEC):
            in_alarm = True
            trig.append(int(tl[k]))
            gap.append(np.nan if last_release is None else float(tl[k] - last_release))
    if len(trig) > len(rel):
        rel.extend([np.nan] * (len(trig) - len(rel)))
    return np.array(trig, dtype=np.int64), np.array(rel, dtype=float), np.array(gap, dtype=float)


def nanmedian(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else float("nan")


# ---------------------------------------------------------------- 公共数据
class Ctx(object):
    pass


def load_ctx():
    C = Ctx()
    evsum = pd.read_csv(EVENT_SUMMARY)
    C.hours_of = evsum.set_index("caseid")["dur_h"].astype(float)
    ev = pd.read_parquet(EVENTS, columns=["caseid", "start_sec"])
    C.starts_by = {int(c): np.sort(g["start_sec"].to_numpy(dtype=np.int64)) for c, g in ev.groupby("caseid")}
    feat = pd.read_parquet(FEATURES, columns=["caseid", "subjectid", "t_sec", "split", "y", "age", "sex", "asa",
                                              "emop", "optype", "department"])
    feat = feat.sort_values(["caseid", "t_sec"], kind="stable").reset_index(drop=True)
    C.feat_rows = len(feat)
    C.case_subj = feat.drop_duplicates("caseid").set_index("caseid")["subjectid"].astype(int)
    C.meta = feat.drop_duplicates("caseid").set_index("caseid")[["subjectid", "age", "sex", "asa", "emop",
                                                                 "optype", "department", "split"]]
    del feat
    sp = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    C.splits = {s: set(int(x) for x in sp[s]) for s in SPLITS}
    C.cases_of = {s: sorted(int(c) for c in evsum.loc[evsum["caseid"].astype(int).map(C.case_subj).isin(C.splits[s]),
                                                    "caseid"]) for s in SPLITS}
    C.hours = {s: float(sum(C.hours_of[c] for c in C.cases_of[s])) for s in SPLITS}
    C.frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    # 分数：调参份三个对照在 phase2_scores_val，主模型在 phase3_scores_val；考试份四个都在 phase3_scores_test
    va = pd.read_parquet(SC_VAL_P2)[["caseid", "subjectid", "t_sec", "y", "dur_h",
                                     "score_rule_map", "score_rule_slope", "score_lr_map"]]
    va = va.merge(pd.read_parquet(SC_VAL_P3)[["caseid", "t_sec", "score_gbt"]], on=["caseid", "t_sec"], how="inner")
    te = pd.read_parquet(SC_TEST)[["caseid", "subjectid", "t_sec", "y", "dur_h",
                                   "score_rule_map", "score_rule_slope", "score_lr_map", "score_gbt"]]
    C.scores = {s: df.sort_values(["caseid", "t_sec"], kind="stable").reset_index(drop=True) for s, df in
                (("val", va), ("test", te))}
    C.per_case = {s: pd.read_parquet(PC[s]) for s in SPLITS}
    C.leads = {s: pd.read_parquet(LD[s]) for s in SPLITS}
    C.ua = pd.read_parquet(UA_TEST)
    C.groups = {s: {m: build_groups(C.scores[s], SCORE_COLS[m], C.starts_by) for m in MODELS4} for s in SPLITS}
    log("公共数据就绪：调参份 %d 台 / %.2f 小时，考试份 %d 台 / %.2f 小时；事件 %d / %d" % (
        len(C.cases_of["val"]), C.hours["val"], len(C.cases_of["test"]), C.hours["test"],
        sum(len(C.starts_by.get(c, [])) for c in C.cases_of["val"]),
        sum(len(C.starts_by.get(c, [])) for c in C.cases_of["test"])))
    return C


def frozen_snapshot():
    out = {}
    files = list(FROZEN_FILES)
    for d in FROZEN_DIRS:
        if d.exists():
            for p in sorted(d.iterdir()):
                if p.is_file():
                    files.append(p)
    for g in FROZEN_GLOBS:
        files.extend(sorted(REPO.glob(g)))
    for p in files:
        out[str(p.relative_to(REPO)).replace("\\", "/")] = sha256_file(p)[:12]
    return out


# ---------------------------------------------------------------- B1
def step_b1(C):
    """换定义（60 / 70）：事件重算 → 冻结分数与阈值重评 → 理论上界重做。"""
    ev_rows, curves, oracle, per_thr_split = [], [], [], {}
    for thr in THRS:
        for s in SPLITS:
            starts_new, rows_ev = {}, []
            for cid in C.cases_of[s]:
                r = raw_map(cid)
                if r is None:
                    continue
                st, en, ns, mn = events_thr(r[0], r[1], thr)
                starts_new[cid] = np.sort(st)
                rows_ev.extend({"split": s, "thr": thr, "caseid": int(cid), "start_sec": int(a), "end_sec": int(b),
                                "n_sec": int(c_), "min_map": float(m_)} for a, b, c_, m_ in
                               zip(st.tolist(), en.tolist(), ns.tolist(), mn.tolist()))
            ev_rows.extend(rows_ev)
            groups = {m: build_groups(C.scores[s], SCORE_COLS[m], starts_new) for m in MODELS4}
            n_ev = int(sum(len(v) for v in starts_new.values()))
            per_thr_split[(thr, s)] = {"n_events": n_ev, "n_cases": len(starts_new),
                                       "n_event_rows": len(rows_ev)}
            for m in MODELS4:
                for b in BUDGETS:
                    tau = float(C.frozen["thresholds"]["fixed"][m][fmt_budget(b)])
                    curves.append(dict({"thr": thr, "split": s, "mode": "fixed", "model": m, "budget": float(b),
                                        "threshold": tau}, **summarize(run_all(groups[m], tau), C.hours[s])))
            curves.append(dict({"thr": thr, "split": s, "mode": "fixed", "model": CURRENT_MODEL, "budget": -1.0,
                                "threshold": CURRENT_TAU}, **summarize(run_all(groups["rule_map"], CURRENT_TAU), C.hours[s])))
            n_or = sum(len(oracle_fixed(t, st)[1]) for _cid, t, _sc, st in groups["rule_map"])
            oracle.append({"thr": thr, "split": s, "n_events": n_ev, "n_detected_oracle": int(n_or),
                           "detection_rate": n_or / n_ev if n_ev else np.nan, "n_unalertable": n_ev - int(n_or)})
            log("B1 阈值 %d / %s：%d 台手术、%d 次事件，理论上界 %d（%.2f%%）" % (
                thr, s, len(starts_new), n_ev, n_or, 100.0 * n_or / n_ev if n_ev else 0))
    ev = pd.DataFrame(ev_rows).sort_values(["split", "thr", "caseid", "start_sec"]).reset_index(drop=True)
    cv = pd.DataFrame(curves)[["thr", "split"] + CURVE_COLS]
    orc = pd.DataFrame(oracle)[["thr", "split", "n_events", "n_detected_oracle", "detection_rate", "n_unalertable"]]
    ev.to_parquet(OUT / "b_events.parquet", index=False)
    cv.to_csv(OUT / "b_outcome_curve.csv", index=False, encoding="utf-8")
    orc.to_csv(OUT / "b_outcome_oracle.csv", index=False, encoding="utf-8")
    log("B1 写出：b_events %d 行、b_outcome_curve %d 行、b_outcome_oracle %d 行" % (len(ev), len(cv), len(orc)))
    return {"events": ev, "curve": cv, "oracle": orc, "meta": per_thr_split}


# ---------------------------------------------------------------- B2
def strat_levels(C, s, cases):
    meta = C.meta.loc[C.meta.index.isin(cases)]
    out = []
    out.append(("age", {"<65": set(meta.index[meta["age"] < 65]), ">=65": set(meta.index[meta["age"] >= 65])}))
    asa = pd.to_numeric(meta["asa"], errors="coerce")
    out.append(("asa", {"I-II": set(meta.index[asa <= 2]), "III+": set(meta.index[asa >= 3]),
                        "missing": set(meta.index[asa.isna()])}))
    em = pd.to_numeric(meta["emop"], errors="coerce")
    out.append(("emop", {"elective": set(meta.index[em == 0]), "emergency": set(meta.index[em == 1])}))
    opt = meta["optype"].astype(str)
    train_opts = sorted(set(C.meta.loc[C.meta["split"] == "train", "optype"].astype(str)))
    lev = {o: set(meta.index[opt == o]) for o in train_opts}
    lev["other"] = set(meta.index[~opt.isin(train_opts)])
    out.append(("optype", lev))
    return [(v, {k: c for k, c in d.items() if c}) for v, d in out]


def step_b2(C):
    """分层：age / asa / emop / optype，固定型，预算 1 和 2，区间按层内病人重抽样。"""
    rows, diag = [], []
    for s in SPLITS:
        pc = C.per_case[s]
        pc = pc[(pc["mode"] == "fixed") & (np.isclose(pc["budget"].astype(float), 1.0) |
                                           np.isclose(pc["budget"].astype(float), 2.0))]
        cases = sorted(int(c) for c in set(pc["caseid"].tolist()))
        for var, lev in strat_levels(C, s, cases):
            for level, cs in lev.items():
                cs = sorted(int(c) for c in cs)
                idx = {c: i for i, c in enumerate(cs)}
                subj = np.array([int(C.meta.at[c, "subjectid"]) for c in cs])
                pos = {int(v): i for i, v in enumerate(sorted(set(subj.tolist())))}
                cs_subj = np.array([pos[int(v)] for v in subj])
                hours = np.array([float(C.hours_of[c]) for c in cs])
                keys = [(m, b) for m in MODELS4 for b in STRAT_BUDGETS]
                nf, ne, nd = (np.zeros((len(keys), len(cs))) for _ in range(3))
                for j, (m, b) in enumerate(keys):
                    d = pc[(pc["model"] == m) & np.isclose(pc["budget"].astype(float), float(b))].set_index("caseid")
                    for c in cs:
                        if c in d.index:
                            nf[j, idx[c]] = float(d.at[c, "n_false"])
                            ne[j, idx[c]] = float(d.at[c, "n_events"])
                            nd[j, idx[c]] = float(d.at[c, "n_detected"])
                rng = np.random.RandomState(BOOT_SEED)
                R, F = np.zeros((BOOT_N, len(keys))), np.zeros((BOOT_N, len(keys)))
                for r in range(BOOT_N):
                    w = np.bincount(rng.randint(0, len(pos), size=len(pos)), minlength=len(pos))
                    wc = w[cs_subj]
                    hrs = float(wc @ hours)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        R[r] = (wc @ nd.T) / (wc @ ne.T)
                        F[r] = (wc @ nf.T) / hrs
                R[~np.isfinite(R)], F[~np.isfinite(F)] = np.nan, np.nan
                ok_ci = lambda arr: bool(len(pos) >= 2 and np.isfinite(arr).any())
                for j, (m, b) in enumerate(keys):
                    rate = nd[j].sum() / ne[j].sum() if ne[j].sum() else np.nan
                    faph = nf[j].sum() / hours.sum() if hours.sum() else np.nan
                    rows.append({"split": s, "variable": var, "level": level, "budget": float(b), "model": m,
                                 "n_cases": len(cs), "n_subjects": len(pos), "n_events": float(ne[j].sum()),
                                 "n_detected": float(nd[j].sum()), "n_false": float(nf[j].sum()),
                                 "hours": float(hours.sum()), "detection_rate": rate,
                                 "detection_lo": np.nanpercentile(R[:, j], 2.5) if (ne[j].sum() and ok_ci(R[:, j])) else np.nan,
                                 "detection_hi": np.nanpercentile(R[:, j], 97.5) if (ne[j].sum() and ok_ci(R[:, j])) else np.nan,
                                 "false_alarms_per_hour": faph,
                                 "faph_lo": np.nanpercentile(F[:, j], 2.5) if ok_ci(F[:, j]) else np.nan,
                                 "faph_hi": np.nanpercentile(F[:, j], 97.5) if ok_ci(F[:, j]) else np.nan})
                jm = [j for j, (m, b) in enumerate(keys) if m == MAIN]
                for k, b in enumerate(STRAT_BUDGETS):
                    base = [j for j, (m, b_) in enumerate(keys) if m in BASE3 and b_ == b]
                    with np.errstate(invalid="ignore"):
                        point = R[:, jm[k]] - np.nanmax(np.stack([R[:, j] for j in base], axis=1), axis=1)
                    e_ = ne[jm[k]].sum()
                    rows.append({"split": s, "variable": var, "level": level, "budget": float(b), "model": "gain_vs_envelope",
                                 "n_cases": len(cs), "n_subjects": len(pos), "n_events": float(e_),
                                 "n_detected": float(nd[jm[k]].sum()), "n_false": float(nf[jm[k]].sum()),
                                 "hours": float(hours.sum()),
                                 "detection_rate": (nd[jm[k]].sum() / e_ - max(nd[j].sum() / e_ for j in base)) if e_ else np.nan,
                                 "detection_lo": np.nanpercentile(point, 2.5) if (e_ and ok_ci(point)) else np.nan,
                                 "detection_hi": np.nanpercentile(point, 97.5) if (e_ and ok_ci(point)) else np.nan,
                                 "false_alarms_per_hour": nf[jm[k]].sum() / hours.sum() if hours.sum() else np.nan,
                                 "faph_lo": np.nan, "faph_hi": np.nan})
                diag.append({"split": s, "variable": var, "level": level, "n_cases": len(cs), "n_subjects": len(pos),
                             "n_events": float(ne[0].sum()), "hours": float(hours.sum())})
            log("B2 %s / %s → %s" % (s, var, [(d["level"], d["n_cases"], int(d["n_events"])) for d in diag if
                                               d["split"] == s and d["variable"] == var]))
    df = pd.DataFrame(rows).sort_values(["split", "variable", "level", "model", "budget"]).reset_index(drop=True)
    for c in df.columns:
        if c not in ("split", "variable", "level", "model"):
            df[c] = df[c].astype(np.float64)
    df.to_csv(OUT / "b_stratified.csv", index=False, encoding="utf-8")
    log("B2 写出：b_stratified %d 行" % len(df))
    return {"table": df, "diag": diag}


# ---------------------------------------------------------------- B3
def step_b3(C):
    """考试份、固定型、预算 2、主模型：漏得最多的 5 台、最吵的 5 台。"""
    s = "test"
    pc = C.per_case[s]
    d = pc[(pc["mode"] == "fixed") & (pc["model"] == MAIN) & np.isclose(pc["budget"].astype(float), 2.0)].copy()
    d["missed"] = d["n_events"] - d["n_detected"]
    mm = d.sort_values(["missed", "n_events", "caseid"], ascending=[False, False, True]).head(5)
    nz = d.sort_values(["n_false", "caseid"], ascending=[False, True]).head(5)
    tau = float(C.frozen["thresholds"]["fixed"][MAIN]["2"])
    gt = {int(g[0]): g for g in C.groups[s][MAIN]}
    ld = C.leads[s]
    ld = ld[(ld["mode"] == "fixed") & (ld["model"] == MAIN) & np.isclose(ld["budget"].astype(float), 2.0)]
    det = {(int(r.caseid), int(r.event_start_sec)): (int(r.alarm_t_sec), int(r.lead_sec)) for r in ld.itertuples()}
    ua = {(int(r.caseid), int(r.event_start_sec)): (str(r.reason), "" if pd.isna(r.sub_reason) else str(r.sub_reason))
          for r in C.ua.itertuples()}
    cases, events, alarms = [], [], []
    for name, df in (("most_missed", mm), ("noisiest", nz)):
        for rank, r in enumerate(df.itertuples(), 1):
            cid = int(r.caseid)
            meta = C.meta.loc[cid]
            cases.append({"list": name, "rank": rank, "caseid": cid, "subjectid": int(meta["subjectid"]),
                          "dur_h": float(C.hours_of[cid]), "n_events": int(r.n_events), "n_detected": int(r.n_detected),
                          "n_false": int(r.n_false), "n_alarms": int(r.n_alarms), "age": meta["age"], "sex": meta["sex"],
                          "asa": meta["asa"], "emop": meta["emop"], "optype": meta["optype"],
                          "department": meta["department"]})
            for s0 in C.starts_by.get(cid, np.empty(0, dtype=np.int64)).tolist():
                s0 = int(s0)
                if (cid, s0) in det:
                    a0, l0 = det[(cid, s0)]
                    events.append({"list": name, "caseid": cid, "event_start_sec": s0, "detected": 1,
                                   "alarm_t_sec": a0, "lead_sec": l0, "miss_reason": ""})
                else:
                    reason, sub = ua.get((cid, s0), ("model_missed", ""))
                    events.append({"list": name, "caseid": cid, "event_start_sec": s0, "detected": 0,
                                   "alarm_t_sec": np.nan, "lead_sec": np.nan,
                                   "miss_reason": " ".join(x for x in (reason, sub) if x)})
            if cid in gt:
                t_, sc_, st_ = gt[cid][1], gt[cid][2], gt[cid][3]
                al = np.asarray(fires_fixed(t_, np.asarray(sc_, dtype=float) >= tau), dtype=np.int64)
                st_ = np.asarray(st_, dtype=np.int64)
                is_t = (np.searchsorted(st_, al + HORIZON_SEC, side="right") >
                        np.searchsorted(st_, al, side="right")).astype(np.int64) if len(al) else np.empty(0, np.int64)
                for a0, it in zip(al.tolist(), is_t.tolist()):
                    alarms.append({"list": name, "caseid": cid, "alarm_t_sec": int(a0), "is_true": int(it)})
    ca = pd.DataFrame(cases).sort_values(["list", "rank"]).reset_index(drop=True)
    # 数值列统一 float64（计数列保持整数，与第 3 期的逐病例表一致）
    for c in ("age", "asa", "emop"):
        ca[c] = ca[c].astype(np.float64)
    ev = pd.DataFrame(events).sort_values(["list", "caseid", "event_start_sec"]).reset_index(drop=True)
    al = pd.DataFrame(alarms).sort_values(["list", "caseid", "alarm_t_sec"]).reset_index(drop=True)
    ca.to_parquet(OUT / "b_failure_cases_test.parquet", index=False)
    ev.to_parquet(OUT / "b_failure_events_test.parquet", index=False)
    al.to_parquet(OUT / "b_failure_alarms_test.parquet", index=False)
    log("B3 写出：cases %d、events %d、alarms %d；阈值 %.6f" % (len(ca), len(ev), len(al), tau))
    return {"cases": ca, "events": ev, "alarms": al, "tau": tau}


# ---------------------------------------------------------------- B4
def step_b4(C):
    """状态型警报的机制：预算 2、三个选手。"""
    out, summ, diag = {}, [], []
    for s in SPLITS:
        parts = []
        for m in STATE_MODELS:
            tau = float(C.frozen["thresholds"]["state"][m][fmt_budget(STATE_BUDGET)])
            n_al = n_tr = n_fa = n_q = n_qf = n_hold = 0
            durs, gaps, run_len, n_runs, n_rows, n_above = [], [], [], 0, 0, 0
            for cid, t, sc, st in C.groups[s][m]:
                above = np.asarray(sc, dtype=float) >= tau
                idx = np.flatnonzero(above)
                n_rows += len(t)
                n_above += int(len(idx))
                if len(idx):
                    brk = np.flatnonzero(np.diff(idx) > 1)
                    lo = np.concatenate(([idx[0]], idx[brk + 1]))
                    hi = np.concatenate((idx[brk], [idx[-1]]))
                    n_runs += len(lo)
                    run_len.extend(((hi - lo + 1) * 30).tolist())        # 每段「分数不回落」的秒数
                trig, rel, gap = state_alarm_rows(t, sc, tau)
                if len(trig) == 0:
                    continue
                st = np.asarray(st, dtype=np.int64)
                is_t = (np.searchsorted(st, trig + HORIZON_SEC, side="right") >
                        np.searchsorted(st, trig, side="right")).astype(np.int64)
                rel_eff = np.where(np.isnan(rel), float(t[-1]), rel)
                lo_ = np.searchsorted(st, trig + HORIZON_SEC, side="right")
                hi_ = np.searchsorted(st, rel_eff, side="right")
                in_hold = np.where(rel_eff > trig + HORIZON_SEC, np.clip(hi_ - lo_, 0, None), 0).astype(np.int64)
                parts.append(pd.DataFrame({"split": s, "model": m, "caseid": int(cid), "trigger_t_sec": trig,
                                           "is_true": is_t, "release_t_sec": rel, "state_duration_sec": rel - trig,
                                           "gap_since_prev_release_sec": gap, "n_events_in_hold": in_hold}))
                quick = np.nan_to_num(gap, nan=1e12) <= QUICK_SEC
                n_al += len(trig)
                n_tr += int(is_t.sum())
                n_fa += int(len(trig) - is_t.sum())
                n_q += int(quick.sum())
                n_qf += int((quick & (is_t == 0)).sum())
                n_hold += int(in_hold.sum())
                durs.extend((rel - trig).tolist())
                gaps.extend(gap.tolist())
            summ.append({"split": s, "model": m, "n_alarms": n_al, "n_true": n_tr, "n_false": n_fa,
                         "n_quick_retrigger": n_q, "n_quick_retrigger_false": n_qf,
                         "share_quick_retrigger_of_false": n_qf / n_fa if n_fa else np.nan,
                         "median_state_duration_sec": nanmedian(durs), "median_gap_since_prev_release_sec": nanmedian(gaps),
                         "n_missed_in_hold": n_hold})
            d_ = np.asarray(durs, dtype=float)
            diag.append({"split": s, "model": m, "share_rows_above_tau": n_above / n_rows if n_rows else np.nan,
                         "n_above_runs": n_runs, "median_run_len_sec": nanmedian(run_len),
                         "p90_run_len_sec": float(np.percentile(run_len, 90)) if run_len else np.nan,
                         "max_run_len_sec": float(np.max(run_len)) if run_len else np.nan,
                         "n_states": n_al, "share_state_gt_300s": float(np.nanmean(d_ > HORIZON_SEC)) if len(d_) else np.nan,
                         "p90_state_duration_sec": float(np.nanpercentile(d_, 90)) if len(d_) else np.nan,
                         "max_state_duration_sec": float(np.nanmax(d_)) if len(d_) and np.isfinite(d_).any() else np.nan})
            log("B4 %s / %s：%d 声警报（真 %d、假 %d），快速重触发 %d（其中误报 %d），占住期间漏掉 %d 次事件" % (
                s, m, n_al, n_tr, n_fa, n_q, n_qf, n_hold))
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=["split", "model", "caseid", "trigger_t_sec", "is_true", "release_t_sec", "state_duration_sec",
                     "gap_since_prev_release_sec", "n_events_in_hold"])
        out["b_state_alarms_%s.parquet" % s] = df.sort_values(["model", "caseid", "trigger_t_sec"]).reset_index(drop=True)
    mech = pd.DataFrame(summ)[["split", "model", "n_alarms", "n_true", "n_false", "n_quick_retrigger",
                               "n_quick_retrigger_false", "share_quick_retrigger_of_false", "median_state_duration_sec",
                               "median_gap_since_prev_release_sec", "n_missed_in_hold"]]
    for s in SPLITS:
        out["b_state_alarms_%s.parquet" % s].to_parquet(OUT / ("b_state_alarms_%s.parquet" % s), index=False)
    mech.to_csv(OUT / "b_state_mechanism.csv", index=False, encoding="utf-8")
    log("B4 写出：逐警报 %d + %d 行、机制表 %d 行" % (
        len(out["b_state_alarms_val.parquet"]), len(out["b_state_alarms_test.parquet"]), len(mech)))
    return {"tables": out, "mech": mech, "diag": pd.DataFrame(diag)}


# ---------------------------------------------------------------- 自检
def selfchecks(C, b1, b2, b3, b4, frozen_before, frozen_after):
    """我自己的自检：全是恒等式、加总、边界，不重复验收脚本的门。"""
    ck = {}

    def add(name, ok, detail):
        ck[name] = {"passed": bool(ok), "detail": detail}
        print("  [%s] %s  %s" % ("PASS" if ok else "FAIL", name,
                                 json.dumps(detail, ensure_ascii=False, default=str)[:300]))

    # 0. 冻结文件一个字节都没变
    changed = {k: (frozen_before.get(k), frozen_after.get(k)) for k in set(frozen_before) | set(frozen_after)
               if frozen_before.get(k) != frozen_after.get(k)}
    add("Z0 冻结文件在我的运行期间没变", not changed, {"核对文件数": len(frozen_before), "变了的": changed})

    # 1. B1 事件数：65 的口径必须与 events.parquet 完全一致（我在 B1 里只算了 60 / 70，
    #    这里用 repo 里冻结的 65 事件表反查「同一套算法在同一批文件上算出来的数」）
    ev = b1["events"]
    tot = {thr: {s: int(b1["meta"][(thr, s)]["n_events"]) for s in SPLITS} for thr in THRS}
    n65 = {s: int(sum(len(C.starts_by.get(c, [])) for c in C.cases_of[s])) for s in SPLITS}
    add("Z1 事件数随阈值单调（60 ≤ 65 ≤ 70）",
        all(tot[60][s] <= n65[s] <= tot[70][s] for s in SPLITS),
        {"60": tot[60], "65（events.parquet）": n65, "70": tot[70]})
    n_cases_ev = {thr: {s: int(ev[(ev["thr"] == thr) & (ev["split"] == s)]["caseid"].nunique()) for s in SPLITS} for thr in THRS}
    in_split = all(set(ev[ev["split"] == s]["caseid"].astype(int)).issubset(set(C.cases_of[s])) for s in SPLITS)
    add("Z2 事件表里的手术都属于该份（有事件的手术才出现在表里）",
        in_split and all(0 < n_cases_ev[t][s] <= len(C.cases_of[s]) for t in THRS for s in SPLITS),
        {"有事件的手术数": n_cases_ev, "该份手术数": {s: len(C.cases_of[s]) for s in SPLITS}})
    add("Z3 每段事件的 n_sec ≥ 60、end ≥ start", bool((ev["n_sec"] >= 60).all() and (ev["end_sec"] >= ev["start_sec"]).all()),
        {"最小 n_sec": int(ev["n_sec"].min())})

    # 2. B1 曲线表的恒等式
    cv = b1["curve"]
    ident = bool((cv["n_alarms"] == cv["n_true"] + cv["n_false"]).all())
    add("Z4 曲线表：警报数 = 真 + 假", ident, {"行数": len(cv)})
    ok_rate = bool(np.allclose(cv.loc[cv["n_events"] > 0, "detection_rate"],
                               cv.loc[cv["n_events"] > 0, "n_detected"] / cv.loc[cv["n_events"] > 0, "n_events"]))
    add("Z5 曲线表：检出率 = 抓到数 ÷ 事件数", ok_rate, {})
    add("Z6 曲线表行数 = 2 阈值 × 2 份 × (4 选手 × 6 预算 + 现状 1)", len(cv) == 2 * 2 * 25, {"行数": len(cv)})
    o = b1["oracle"]
    add("Z7 理论上界 ≤ 事件数、且 ≥ 主模型抓到数",
        bool((o["n_detected_oracle"] <= o["n_events"]).all() and
             all(float(o[(o["thr"] == t) & (o["split"] == s)]["n_detected_oracle"].iloc[0]) >=
                 float(cv[(cv["thr"] == t) & (cv["split"] == s) & (cv["model"] == MAIN)]["n_detected"].max())
                 for t in THRS for s in SPLITS)),
        o.to_dict("records"))

    # 3. B2 分层：层必须把病例分完，且加总回到总数
    st = b2["table"]
    sums = []
    for s in SPLITS:
        for var in ("age", "asa", "emop", "optype"):
            q = st[(st["split"] == s) & (st["variable"] == var) & (st["model"] == MAIN) & np.isclose(st["budget"], 2.0)]
            sums.append({"split": s, "variable": var, "n_cases": int(q["n_cases"].sum()),
                         "n_events": float(q["n_events"].sum()), "n_detected": float(q["n_detected"].sum())})
    pc = C.per_case
    base = {(s): (int(pc[s][(pc[s]["mode"] == "fixed") & (pc[s]["model"] == MAIN) &
                           np.isclose(pc[s]["budget"], 2.0)]["n_events"].sum()),
                  int(pc[s][(pc[s]["mode"] == "fixed") & (pc[s]["model"] == MAIN) &
                            np.isclose(pc[s]["budget"], 2.0)]["n_detected"].sum())) for s in SPLITS}
    ok_part = all(r["n_events"] == base[r["split"]][0] and r["n_detected"] == base[r["split"]][1] for r in sums)
    add("Z8 分层把病例分完、加总回到整份（预算 2 主模型）", ok_part,
        {"按变量加总": sums, "整份（事件, 抓到）": base})
    add("Z9 分层：每层事件数为 0 时检出率留空",
        bool(st.loc[st["n_events"] == 0, "detection_rate"].isna().all() or (st["n_events"] > 0).all()),
        {"事件数为 0 的行": int((st["n_events"] == 0).sum())})

    # 4. B3：名单与逐病例表对得上
    cs, evs, als = b3["cases"], b3["events"], b3["alarms"]
    ok3 = True
    det = []
    for r in cs.itertuples():
        q = evs[(evs["list"] == r.list) & (evs["caseid"] == r.caseid)]
        al = als[(als["list"] == r.list) & (als["caseid"] == r.caseid)]
        # 抓到的「事件」数和真「警报」数不是一回事（一声真警报可以覆盖两次事件），所以分开核：
        # 事件数、抓到数、警报总数、误报数要与逐病例表一致；每一条抓到的事件，它的 alarm_t_sec 必须真的是这个病例的一声警报。
        alarm_set = set(al["alarm_t_sec"].astype(int).tolist())
        hit = q[q["detected"] == 1]
        ok3 &= (len(q) == r.n_events) and (len(hit) == r.n_detected) and (len(al) == r.n_alarms) \
               and (int((al["is_true"] == 0).sum()) == r.n_false if len(al) else r.n_false == 0) \
               and bool(hit["alarm_t_sec"].astype(int).isin(alarm_set).all() if len(hit) else True)
        det.append({"list": r.list, "caseid": int(r.caseid), "events": len(q), "detected": int(q["detected"].sum()),
                    "alarms": len(al), "n_true_alarms": int(al["is_true"].sum()) if len(al) else 0,
                    "n_false": int((al["is_true"] == 0).sum()) if len(al) else 0})
    add("Z10 失败病例表：事件数 / 抓到数 / 警报数与逐病例表一致；抓到的事件都指向真实警报", bool(ok3), det)
    add("Z11 失败病例表：漏掉的事件都写明了原因、抓到的事件原因为空",
        bool((evs.loc[evs["detected"] == 0, "miss_reason"].astype(str).str.len() > 0).all() and
             (evs.loc[evs["detected"] == 1, "miss_reason"].astype(str).str.len() == 0).all()),
        {"miss_reason 取值": sorted(evs["miss_reason"].astype(str).unique().tolist())[:8]})

    # 5. B4 恒等式与边界
    mech = b4["mech"]
    ok5 = bool((mech["n_true"] + mech["n_false"] == mech["n_alarms"]).all()
              and (mech["n_quick_retrigger_false"] <= mech["n_false"]).all()
              and (mech["n_missed_in_hold"] >= 0).all())
    sa = pd.concat([b4["tables"]["b_state_alarms_val.parquet"], b4["tables"]["b_state_alarms_test.parquet"]])
    ok5 &= bool((sa["state_duration_sec"].dropna() >= 30).all())
    ok5 &= bool((sa["gap_since_prev_release_sec"].dropna() >= RESET_SEC - 1e-9).all())
    ok5 &= bool((sa["n_events_in_hold"] >= 0).all())
    add("Z12 状态型：真 + 假 = 总数；状态 ≥ 30 秒；重触发间隔 ≥ 60 秒；占住漏掉数不为负", ok5,
        {"逐警报行数": len(sa), "最短状态": float(sa["state_duration_sec"].min()),
         "最小重触发间隔": float(sa["gap_since_prev_release_sec"].min())})

    # 6. 与第 3 期固定型的对照（只读冻结表）：状态型警报数的变化方向
    same = []
    for s in SPLITS:
        for m in STATE_MODELS:
            fx = C.per_case[s]
            fx = fx[(fx["mode"] == "fixed") & (fx["model"] == m) & np.isclose(fx["budget"], 2.0)]
            stt = b4["mech"][(b4["mech"]["split"] == s) & (b4["mech"]["model"] == m)].iloc[0]
            same.append({"split": s, "model": m, "fixed_alarms": int(fx["n_alarms"].sum()),
                         "state_alarms": int(stt["n_alarms"]), "fixed_detected": int(fx["n_detected"].sum()),
                         "fixed_events": int(fx["n_events"].sum())})
    add("Z13 状态型与固定型在同一份、同一预算上的警报数（供报告解释机制用）", True, same)

    # 7. 状态型的警报数必须与第 3 期冻结的逐病例表对得上（同一套分数、同一套阈值、同一个定义）
    mism = []
    for s in SPLITS:
        for m in STATE_MODELS:
            q = C.per_case[s]
            q = q[(q["mode"] == "state") & (q["model"] == m) & np.isclose(q["budget"].astype(float), 2.0)]
            r = b4["mech"][(b4["mech"]["split"] == s) & (b4["mech"]["model"] == m)].iloc[0]
            ok = (int(q["n_alarms"].sum()) == int(r["n_alarms"]) and int(q["n_true"].sum()) == int(r["n_true"])
                  and int(q["n_false"].sum()) == int(r["n_false"]))
            if not ok:
                mism.append({"split": s, "model": m,
                             "第3期": [int(q["n_alarms"].sum()), int(q["n_true"].sum()), int(q["n_false"].sum())],
                             "本期": [int(r["n_alarms"]), int(r["n_true"]), int(r["n_false"])]})
    add("Z14 状态型逐声警报的加总 = 第 3 期冻结的逐病例表（同一份、预算 2）", not mism, mism or "6 组全部一致")

    return ck, same


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="b1,b2,b3,b4")
    ap.add_argument("--reuse-b1", action="store_true", help="调试用：复用已有的 b_events / b_outcome_*")
    a = ap.parse_args()
    steps = [x.strip() for x in a.steps.split(",") if x.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    log("开工：B 路（%s）" % ", ".join(steps))
    fb = frozen_snapshot()
    log("冻结文件快照：%d 个" % len(fb))
    C = load_ctx()

    b1 = b2 = b3 = b4 = None
    timing = {}
    if "b1" in steps:
        t_ = time.time()
        b1 = step_b1(C)
        timing["b1"] = round(time.time() - t_, 1)
    elif a.reuse_b1:
        ev = pd.read_parquet(OUT / "b_events.parquet")
        cv = pd.read_csv(OUT / "b_outcome_curve.csv")
        orc = pd.read_csv(OUT / "b_outcome_oracle.csv")
        meta = {(int(t), s): {"n_events": int(orc[(orc["thr"] == t) & (orc["split"] == s)]["n_events"].iloc[0])}
                for t in THRS for s in SPLITS}
        b1 = {"events": ev, "curve": cv, "oracle": orc, "meta": meta}
        log("复用已有的 B1 产出")
    if "b2" in steps:
        t_ = time.time()
        b2 = step_b2(C)
        timing["b2"] = round(time.time() - t_, 1)
    if "b3" in steps:
        t_ = time.time()
        b3 = step_b3(C)
        timing["b3"] = round(time.time() - t_, 1)
    if "b4" in steps:
        t_ = time.time()
        b4 = step_b4(C)
        timing["b4"] = round(time.time() - t_, 1)
    fa = frozen_snapshot()

    checks = {}
    if all(x is not None for x in (b1, b2, b3, b4)):
        checks, same = selfchecks(C, b1, b2, b3, b4, fb, fa)
    else:
        same = []
        checks["Z9"] = {"passed": True, "detail": "本次只跑了部分步骤，完整自检请跑全量"}

    payload = {"version": "V1.0", "track": "B", "time": time.strftime("%Y-%m-%d %H:%M:%S"),
               "elapsed_sec": round(time.time() - T0, 1), "timing_sec": timing,
               "peak_mem_mb": peak_mem_mb(),
               "outputs": sorted(p.name for p in OUT.glob("b_*")),
               "checks": checks,
               "state_vs_fixed_alarms": same,
               "state_diag": b4["diag"].to_dict("records") if b4 is not None else [],
               "strat_diag": b2["diag"] if b2 is not None else []}
    (REPORTS / "phase4b_checks.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                                                encoding="utf-8")
    bad = [k for k, v in checks.items() if not v.get("passed", True)]
    log("自检 %d 项，没过的：%s" % (len(checks), bad if bad else "无"))
    log("自检写到 reports/phase4b_checks.json")


if __name__ == "__main__":
    main()
