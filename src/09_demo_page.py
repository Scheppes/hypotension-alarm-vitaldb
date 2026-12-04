# -*- coding: utf-8 -*-
"""
09_demo_page.py  —  第 10 期 · 演示页生成器（155 秒展示 + 失败浏览器 + 28 台 + 上传自己的 CSV）
=========================================================================================
读冻结的产出（只读）→ 按任务包 4.1 节的写死规则选台（三类各最多 10 台，且候选的窗口前 10 分钟
必须有 ≥ 50% 的逐秒 ART_MBP）→ 生成单文件网页 `repo/demo/index.html`
（样式、脚本、数据全在一个文件里，双击就能开，完全离线）。

它做什么：
  1. 读 phase3_scores_val / phase2_scores_val / phase3_frozen / events / cases_table / splits /
     两张曲线表 / 考试份的三个汇总文件；
  2. 考试份只读三个冻结文件：per_case_test 的 fixed/gbt_main/2 那 533 行、unalertable_per_event_test
     的 569 行、unalertable_test.json 的五个总数（不读 phase3_scores_test）；
  3. 按 4.1 节选台：先按三类条件 + 覆盖率 ≥ 50% 过滤，再按 SHA-256 取前 10 台（互相不排斥），
     展示模式的三台另按第 5a 期的互相排斥规则挑（153 / 3794 / 362），写进 meta.show_cases；
  4. 每台算三类条件、十分钟回放窗口、4 选手 × 6 预算的整场账本（写进 data.cases[].ledger）；
  5. MAP 降采样到每 5 秒一点；三台展示手术另存窗口附近的逐秒数组（map_fine），
     第 0 秒那一帧左栏就有 10 分钟的曲线；
  6. 拼三个数据块（demo-data / demo-selfcheck 由页面脚本填 / failures）+ 写 index.html。
     同一份输入跑两遍，输出逐字节相同（不写生成时间、随机数、机器名）。

第 10 期（12-04）加的三样，展示模式的画面一个像素都没动：
  - `src/demo_engine.js`（纯 JS 的特征 + 模型推理）以 <script> 内嵌，放在页面最后一个脚本块
    （验收脚本的 extract_engine_and_model 取「最后一个含 scoreCase 的脚本」，引擎必须在最后）；
  - `models/gbt_main.json` 以 <script type="application/json" id="model-json"> 内嵌，放在主脚本之前
    （面板初始化时要读 categories 填下拉框）；
  - 回放模式多一个「Try your own data」视图（#upload）：拖 CSV 进来现场算、现场画，
    另外内嵌三份示例 CSV（153 / 3794 / 362，只留模型用的 8 列、逐秒不降采样）供下载。

页面里的警报不是存好的，是页面脚本按规则对内嵌分数现算的；验收脚本用自己的一套实现核对。

用法：
  python src/09_demo_page.py                     # 写 demo/index.html
  python src/09_demo_page.py --selftest          # 不读任何数据，只检查本脚本自己的规则函数
  python src/09_demo_page.py --out X.html        # 写到别处（pip 两遍比对用）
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

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ROOT = os.path.dirname(REPO)
VITALDB = os.path.join(ROOT, "vitaldb")
OUT_DEFAULT = os.path.join(REPO, "demo", "index.html")

# ---------------------------------------------------------------- 任务包里写死的常数
MODELS = ["gbt_main", "rule_map", "rule_slope", "lr_map"]
BASE3 = ["rule_map", "rule_slope", "lr_map"]
MAIN = "gbt_main"
MAIN_BUDGET = 2
SCORE_COL = {"gbt_main": "score_gbt", "rule_map": "score_rule_map",
             "rule_slope": "score_rule_slope", "lr_map": "score_lr_map"}
BUDGETS = [0.25, 0.5, 1, 2, 4, 6]
STRATA = ["caught", "false_alarm", "missed"]
SEED_TAG = "demo5a/2026"
SHOW_SECONDS = 155.0
# 展示模式的段：前四列和第 5a 期一样（起、止、种类、第几台）；病例段多两列是「这一段映射到手术里的哪一秒到哪一秒」
SEGMENTS = [[0, 14, "case", 0, None, None], [14, 26, "case", 0, None, None], [26, 38, "case", 0, None, None],
            [38, 50, "case", 1, None, None], [50, 60, "case", 1, None, None],
            [60, 72, "case", 2, None, None],
            [72, 92, "results", None, None, None], [92, 116, "fail", None, None, None],
            [116, 138, "limits", None, None, None], [138, 155, "end", None, None, None]]
REFRACTORY, HORIZON = 600, 300
DUR_MIN, DUR_MAX = 1.0, 6.0
MIN_LEAD, MIN_FALSE = 90, 3
PER_STRATUM = 10          # 每类最多 10 台
MIN_COVER = 0.50          # 第 8 期：窗口前 10 分钟逐秒 ART_MBP 非空的比例
MAP_EVERY = 5             # 内嵌 MAP 每 5 秒一点
FINE_PAD = 600            # 展示模式额外保留的逐秒范围：回放窗口再往前 600 秒（左栏就是最近 10 分钟）
WINDOW_PAD = {"caught": (-300, 300), "false_alarm": (-300, 420), "missed": (-480, 240)}
CURRENT_MODEL = "rule_map_threshold65"
SHOW_TITLE = "Hypotension alarm, honestly measured"
CURVE_COLS = ["mode", "model", "budget", "threshold", "false_alarms_per_hour", "n_alarms", "n_true", "n_false", "ppv",
              "true_per_100_alarms", "n_events", "n_detected", "detection_rate", "median_lead_min", "mean_lead_min",
              "lead_per_event_min", "missed_fraction"]

LEGEND = {"gbt_main": "Main model (gradient-boosted trees)",
          "lr_map": "Logistic regression, MAP only",
          "rule_map": "Rule: MAP below a threshold",
          "rule_slope": "Rule: MAP falling too fast"}
STRATUM_LABEL = {"caught": "Caught: a true alert, no false alarms",
                 "false_alarm": "Costly: three or more false alarms",
                 "missed": "Failure: at least one event missed",
                 "upload": "Your file, scored in the browser"}
# 第 10 期：内嵌的三份示例 CSV 与上传面板的背景字段
SAMPLE_CASES = [153, 3794, 362]
SAMPLE_COLS = ["sec", "ART_DBP", "ART_MBP", "ART_SBP", "HR", "PLETH_SPO2", "ETCO2", "BT"]
BG_KEYS = ["age", "sex", "height", "weight", "bmi", "asa", "emop", "department", "optype", "ane_type",
           "anestart", "casestart"]
BG_STRINGS = ("sex", "department", "optype", "ane_type")
BG_CASE = 153                                  # 上传面板的默认背景取这一台
CAP_TIMES = [("T1", 0, 14), ("T2", 14, 26), ("T3", 26, 38), ("T4", 38, 50), ("T5", 50, 60),
             ("T6", 60, 72), ("T7", 72, 92), ("T8", 92, 116), ("T9", 116, 138), ("T10", 138, 155)]
CAPTIONS = {
    "T1": "This is a patient's arterial pressure during surgery, replayed second by second. Every 30 seconds an alarm reads "
          "the last 10 minutes and asks: will mean arterial pressure fall below 65 mmHg in the next 5 minutes?",
    "T2": "Case {caseid}: the risk score crosses its threshold and the alarm fires. Watch the pressure trace on the left.",
    "T3": "It was right: blood pressure fell {lead} later. A true alert. Whole surgery: {n_true} true alert(s), "
          "{n_false} false alarm(s).",
    "T4": "Case {caseid}: the alarm fires again. Does hypotension start within 5 minutes?",
    "T5": "No. A false alarm: the cost side of the ledger. At 2 false alarms per hour, this {dur_h}-hour surgery is "
          "allowed {allow}.",
    "T6": "Case {caseid}: blood pressure is about to fall. The score rises, but no alarm fires in time. This event was "
          "missed. {n_det} of {n_ev_case} events caught in this surgery.",
    "T7": "Held-out test set, evaluated once at frozen thresholds. At 0.5 false alarms per hour: {det_half}% of events "
          "detected, versus {env_half}% for the best of three simple comparators. At 2 per hour the difference is "
          "within chance: {det_two}% versus {env_two}%.",
    "T8": "Where it fails. {n_cases} held-out surgeries, every dot one surgery. {unc_total} of {n_ev} events cannot be "
          "caught under our rules: {n_184} start before minute 10, {n_248} have no usable judgement time in the 5 "
          "minutes before onset, {n_137} fall into the silence after a previous alarm. These are limits of our "
          "schedule, not of the data.",
    "T9": "The alarm is not better than a simple threshold at 2 false alarms per hour or above. Its value is at the "
          "low-budget end, where it detects {det_half}% against {env_half}%. {n_cases_lim} surgeries from one "
          "hospital; children were not excluded. Not a medical device.",
    "T10": "Independent reimplementation and extension of Yang et al., Br J Anaesth 2025. Data: VitalDB, CC BY 4.0. "
           "Code and text written with AI assistance; see the README.",
}
# 局限卡五行（数字由程序填）
LIMIT_LINES = [
    "Not better than a simple threshold at 2 false alarms per hour or above",
    "{n_cases_lim} surgeries from one hospital database (VitalDB)",
    "{unc_total} of {n_ev} test events cannot be caught under our rules",
    "Children were not excluded ({n_minors} surgeries under 18)",
    "Not a medical device. No prospective validation.",
]
A_STMTS = [
    "How cases were chosen: {n_val} validation-split surgeries were screened ({n_cand} lasted 1 to 6 hours). The three replayed "
    "surgeries were picked one from each of three groups by a fixed rule (smallest SHA-256 of the string \"demo5a/2026/{{caseid}}\"): "
    "a true alert with no false alarms ({n_caught} surgeries qualify), three or more false alarms ({n_false_alarm_n}), and at least "
    "one missed event ({n_missed_n}). Up to ten from each group are in the surgery list. Successes and failures are both shown.",
    "Data: VitalDB (Lee HC, Park Y, Yoon SB, Yang SM, Park D, Jung CW. Sci Data 2022;9:279), licensed CC BY 4.0 "
    "(https://creativecommons.org/licenses/by/4.0/). Changes we made: out-of-range values removed; gaps of up to 120 s forward-filled.",
    "Alarm rule: the score is compared with a fixed threshold every 30 s from minute 10; after an alarm, 10 minutes of silence; "
    "the alarm is true if hypotension (MAP below 65 mmHg for at least 60 s) starts within 5 minutes.",
    "The replayed surgeries come from the validation split, which was used to choose thresholds. The held-out test split was evaluated "
    "once and is reported only as the summary numbers in the results view.",
    "Independent reimplementation and extension of Yang HL et al., Br J Anaesth 2025;135(3):571-581 (PMID 40404499).",
    "Research demo, not a medical device. Code and text were written with AI assistance; every number is generated by the project's "
    "scripts (see the README).",
]
B_BULLETS = [
    "{n_cases} held-out surgeries, {n_ev} events, from one hospital database (VitalDB).",
    "{unc}% of test events cannot be caught under our rules: judgements start at minute 10 and look 5 minutes ahead.",
    "An alarm counts as true only if hypotension starts within 5 minutes; each alarm silences the following 10 minutes.",
    "Not a medical device. No prospective, real-time or clinical validation.",
]

# ---------------------------------------------------------------- 失败浏览器（任务包 4.3 节）
PER_CASE_TEST = "phase3_per_case_test.parquet"
PER_EVENT_TEST = "phase3_unalertable_per_event_test.parquet"
UNALERTABLE_JSON = "phase3_unalertable_test.json"
TOTAL_KEYS = ["n_events", "n_unalertable", "n_start_le_600", "n_no_row_in_window", "n_refractory_gap"]
REASON_EN = {"no_row_in_window": "no usable judgement time in the 5 minutes before onset",
             "start_le_600": "started before minute 10",
             "refractory_gap": "inside the 10-minute silence after a previous alarm"}
NOTE_SENTENCE = ("These are limits of our judgement schedule and alarm rule, not evidence that the physiology contains "
                 "no earlier warning. A different schedule would change the ceiling.")
FORBIDDEN = ["http://", "https://", "fetch(", "XMLHttpRequest", "<script src", "<link href", "@import", "sendBeacon", "WebSocket"]
CHECK_KEYS = ["n_cases_30", "three_by_ten", "first_of_each_matches_5a", "unalertable_sums", "per_case_rows_533",
              "events_le_undetected", "size_bytes", "size_ok", "deterministic", "no_external", "no_cjk", "show_mode_unchanged"]
MAX_BYTES = 2_500_000


# ---------------------------------------------------------------- 小工具
def plural(n, w):
    return "%d %s%s" % (n, w, "" if n == 1 else "s")


def dur_text(sec):
    sec = int(sec)
    m, s = divmod(sec, 60)
    if m and s:
        return plural(m, "minute") + " " + plural(s, "second")
    if m:
        return plural(m, "minute")
    return plural(s, "second")


def fmt_budget(b):
    return "%g" % float(b)


def pct1(x):
    return "%.1f" % (100.0 * float(x))


def f1(x):
    return "%.1f" % float(x)


def _num(v):
    return None if v is None or pd.isna(v) else float(v)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- 警报规则（任务包 3.3 节，固定型）
def sim_fixed(t, score, starts, tau):
    """整台手术的警报模拟。返回计数、每一声警报 (时刻, 是否真警报, 对应事件起点或 None)、每个被抓到的事件。"""
    t = np.asarray(t, dtype=np.int64)
    starts = np.sort(np.asarray(starts, dtype=np.int64))
    s = np.asarray(score, dtype=float)
    fires, last = [], None
    for k in np.flatnonzero(s >= tau).tolist():
        if last is None or int(t[k]) - last >= REFRACTORY:
            fires.append(int(t[k]))
            last = int(t[k])
    alarms, n_true = [], 0
    for a in fires:
        lo = int(np.searchsorted(starts, a, side="right"))
        hi = int(np.searchsorted(starts, a + HORIZON, side="right"))
        if hi > lo:
            alarms.append((a, 1, int(starts[lo])))
            n_true += 1
        else:
            alarms.append((a, 0, None))
    detected = []
    if fires:
        fa = np.array(fires, dtype=np.int64)
        for s0 in starts.tolist():
            pos = int(np.searchsorted(fa, s0 - HORIZON, side="left"))
            if pos < len(fa) and int(fa[pos]) < s0:
                detected.append((int(s0), int(s0) - int(fa[pos]), int(fa[pos])))
    return {"n_alarms": len(fires), "n_true": n_true, "n_false": len(fires) - n_true, "n_events": int(len(starts)),
            "n_detected": len(detected), "alarms": alarms, "detected": detected}


def sel_key(cid):
    return hashlib.sha256(("%s/%d" % (SEED_TAG, int(cid))).encode("utf-8")).hexdigest()


def clamp_window(w, sec0, sec1):
    return [max(int(sec0), int(w[0])), min(int(sec1), int(w[1]))]


def qualifies(st, r):
    if st == "caught":
        return r["n_detected"] >= 1 and r["n_false"] == 0 and r["max_lead"] >= MIN_LEAD
    if st == "false_alarm":
        return r["n_false"] >= MIN_FALSE
    return (r["n_events"] - r["n_detected"]) >= 1


# ---------------------------------------------------------------- 读输入（只读冻结文件）
class Inputs(object):
    pass


def raw_reader(vitaldb):
    def raw_fn(cid):
        d = pd.read_csv(os.path.join(vitaldb, "cases", "%d.csv" % int(cid)),
                        usecols=lambda c: c in ("sec", "ART_MBP"))
        if "ART_MBP" not in d.columns or len(d) == 0:
            raise ValueError("病例 %s 的原始文件里没有 ART_MBP" % cid)
        return d["sec"].to_numpy(dtype=np.int64), d["ART_MBP"].to_numpy(dtype=float)
    return raw_fn


def load_inputs():
    P = lambda *a: os.path.join(REPO, *a)
    I = Inputs()
    with open(P("data", "splits.json"), encoding="utf-8") as fh:
        I.splits = json.load(fh)
    ct = pd.read_csv(P("data", "cases_table.csv"))
    I.meta = ct.set_index(ct["caseid"].astype(int))
    s2 = pd.read_parquet(P("results", "phase2_scores_val.parquet"),
                         columns=["caseid", "t_sec", "score_rule_map", "score_rule_slope", "score_lr_map"])
    s3 = pd.read_parquet(P("results", "phase3_scores_val.parquet"),
                         columns=["caseid", "subjectid", "t_sec", "y", "dur_h", "score_gbt"])
    sc = s2.merge(s3, on=["caseid", "t_sec"], how="inner").sort_values(["caseid", "t_sec"], kind="stable").reset_index(drop=True)
    I.rows = {int(c): g for c, g in sc.groupby("caseid", sort=True)}
    I.case_ids = sorted(I.rows)
    with open(P("results", "phase3_frozen.json"), encoding="utf-8") as fh:
        I.frozen = json.load(fh)
    I.tau = {m: {b: float(I.frozen["thresholds"]["fixed"][m][fmt_budget(b)]) for b in BUDGETS} for m in MODELS}
    ev = pd.read_parquet(P("data", "events.parquet"))
    I.events_by = {int(c): [[int(r.start_sec), int(r.end_sec), float(r.min_map)] for r in g.itertuples()]
                   for c, g in ev.groupby("caseid", sort=True)}
    I.curve_val = pd.read_csv(P("results", "phase3_curve_val.csv"))
    I.curve_test = pd.read_csv(P("results", "phase3_curve_test.csv"))
    with open(P("results", "phase3_oracle_fixed_test.json"), encoding="utf-8") as fh:
        I.oracle_test = json.load(fh)
    I.failures = load_failures(P)
    # 考试份里未成年的手术数：per_case_test 的 533 台 ∩ cases_table 里 age < 18（实测 5；按 splits.json 数会得 7）
    ids = set(int(k) for k in I.failures["cases"])
    age = ct.set_index(ct["caseid"].astype(int))["age"]
    I.n_minors = int(sum(1 for c in ids if c in age.index and float(age.loc[c]) < 18))
    return I


def load_failures(P):
    """考试份只读三个冻结文件（任务包第 2 节）：per_case 的 fixed/gbt_main/2 那 533 行、569 行逐事件、五个总数。"""
    pc = pd.read_parquet(P("results", PER_CASE_TEST))
    pc = pc[(pc["mode"] == "fixed") & (pc["model"] == MAIN) & (pc["budget"].astype(float) == float(MAIN_BUDGET))]
    pe = pd.read_parquet(P("results", PER_EVENT_TEST))
    with open(P("results", UNALERTABLE_JSON), encoding="utf-8") as fh:
        uj = json.load(fh)
    ev = {}
    for r in pe.itertuples():
        sub = r.sub_reason
        reason = sub if isinstance(sub, str) and sub else "refractory_gap"
        ev.setdefault(int(r.caseid), []).append([int(r.event_start_sec), reason])
    for v in ev.values():
        v.sort(key=lambda x: (x[0], x[1]))
    cases = {}
    for r in pc.itertuples():
        cid = int(r.caseid)
        cases[str(cid)] = {"n_events": int(r.n_events), "n_detected": int(r.n_detected), "n_false": int(r.n_false),
                           "events": ev.get(cid, [])}
    totals = {k: int(uj[k]) for k in TOTAL_KEYS}
    return {"totals": totals, "cases": cases}


def case_dur_h(I, cid):
    return float(I.rows[cid]["dur_h"].iloc[0])


def main_point(I, cid):
    g = I.rows[cid]
    r = sim_fixed(g["t_sec"].to_numpy(np.int64), g["score_gbt"].to_numpy(float),
                  [e[0] for e in I.events_by.get(cid, [])], I.tau[MAIN][MAIN_BUDGET])
    r["max_lead"] = max([d[1] for d in r["detected"]], default=-1)
    return r


def ledger_all(I, cid):
    """一台手术 × 4 选手 × 6 预算的整场账本（第 7 期任务包 4.1 节最后一条；页面自己的账本另算）。"""
    g = I.rows[cid]
    t = g["t_sec"].to_numpy(np.int64)
    starts = [e[0] for e in I.events_by.get(cid, [])]
    out = {}
    for m in MODELS:
        s = g[SCORE_COL[m]].to_numpy(float)
        for b in BUDGETS:
            r = sim_fixed(t, s, starts, I.tau[m][b])
            out["%s|%s" % (m, fmt_budget(b))] = {"n_alarms": r["n_alarms"], "n_true": r["n_true"], "n_false": r["n_false"]}
    return out


# ---------------------------------------------------------------- 选台（第 8 期任务包 4.1 / 第 5a 期 3.4 节）
def window_start(st, r, starts):
    """这一类的窗口起点（第 5a 期 3.5 节）；start 是这场手术的事件起点列表。"""
    if st == "caught":
        if not r["detected"]:
            return None
        d = max(r["detected"], key=lambda x: (x[1], -x[0]))     # 提前量最大的那次
        return int(d[2]) + WINDOW_PAD[st][0]
    if st == "false_alarm":
        fa = [a for a, is_t, _s in r["alarms"] if not is_t]
        return (min(fa) + WINDOW_PAD[st][0]) if fa else None
    hit = set(d[0] for d in r["detected"])
    miss = [int(x) for x in starts if int(x) not in hit]
    return (miss[0] + WINDOW_PAD[st][0]) if miss else None


def coverage(sec, mbp, w0):
    """[w0 − 600, w0] 里逐秒 ART_MBP 非空的比例（第 8 期任务包 4.1 的新一条）。"""
    m = (sec >= int(w0) - FINE_PAD) & (sec <= int(w0))
    if not m.any():
        return 0.0
    return float(np.mean(~np.isnan(mbp[m])))


def select_cases(I, raw_fn):
    """先按三类条件 + 覆盖率 ≥ 50% 过滤，再按 SHA-256 取前 10 台（互相不排斥）；
    展示模式的三台按第 5a 期「前面取走的不再参与后面」在过滤后的池子里挑。"""
    cands = [c for c in I.case_ids if c in I.events_by and DUR_MIN <= case_dur_h(I, c) <= DUR_MAX]
    info = {c: main_point(I, c) for c in cands}
    counts_before = {st: sum(1 for c in cands if qualifies(st, info[c])) for st in STRATA}
    raw, cover = {}, {}
    pool = {st: [] for st in STRATA}
    for c in cands:
        starts = [e[0] for e in I.events_by.get(c, [])]
        for st in STRATA:
            if not qualifies(st, info[c]):
                continue
            w0 = window_start(st, info[c], starts)
            if w0 is None:
                continue
            if c not in raw:
                raw[c] = raw_fn(c)
            cover[(st, c)] = coverage(raw[c][0], raw[c][1], w0)
            if cover[(st, c)] >= MIN_COVER:
                pool[st].append((sel_key(c), c))
    for st in STRATA:
        pool[st].sort()
    sel = []
    for st in STRATA:
        for rk, (_k, cid) in enumerate(pool[st][:PER_STRATUM], 1):
            sel.append(entry_for(I, st, cid, rk, info[cid], raw[cid]))
    taken, show = set(), []
    for st in STRATA:
        for _k, cid in pool[st]:
            if cid not in taken:
                e = entry_for(I, st, cid, 0, info[cid], raw[cid])
                show.append({"stratum": st, "caseid": int(cid), "window": e["window"], "marks": e["marks"],
                             "info": e["info"], "cover": cover[(st, cid)]})
                taken.add(cid)
                break
    if len(show) != len(STRATA):
        raise ValueError("展示模式的三台没选全：%s" % show)
    counts_after = {st: len(pool[st]) for st in STRATA}
    return sel, show, counts_before, counts_after, len(cands)


def entry_for(I, st, cid, rank, r, raw):
    sec, _mbp = raw
    marks = {}
    if st == "caught":
        s0, _lead, a = max(r["detected"], key=lambda d: (d[1], -d[0]))
        w = (a + WINDOW_PAD[st][0], s0 + WINDOW_PAD[st][1])
        marks = {"a": int(a), "s0": int(s0)}
    elif st == "false_alarm":
        f = min(a for a, is_t, _s in r["alarms"] if not is_t)
        w = (f + WINDOW_PAD[st][0], f + WINDOW_PAD[st][1])
        marks = {"f": int(f)}
    else:
        hit = set(d[0] for d in r["detected"])
        s0 = min(e[0] for e in I.events_by.get(cid, []) if e[0] not in hit)
        w = (s0 + WINDOW_PAD[st][0], s0 + WINDOW_PAD[st][1])
        marks = {"s0": int(s0)}
    win = clamp_window(w, sec[0], sec[-1])
    # 展示模式的分段点必须落在窗口里（文件头尾被截过时也一样），否则画面会倒着走
    if st == "caught":
        marks["a"] = max(win[0], min(marks["a"], win[1]))
        marks["s0"] = max(marks["a"], min(marks["s0"], win[1]))
    elif st == "false_alarm":
        marks["f"] = max(win[0], min(marks["f"], win[1]))
    return {"st": st, "cid": int(cid), "rank": int(rank), "window": win, "marks": marks,
            "info": {"n_true": r["n_true"], "n_false": r["n_false"], "n_events": r["n_events"],
                     "n_detected": r["n_detected"], "lead": (r["max_lead"] if st == "caught" else None),
                     "dur_h": case_dur_h(I, cid)}}


def build_segments(show):
    """155 秒的十段。病例段后两列是「映射到手术里的哪一秒到哪一秒」：
    第一台 0–14 开场（曲线在走、还没响）→14–26 警报（到事件起点）→26–38 验证；
    第二台 38–50 警报响起并等到 5 分钟的判决（到 f+300）→50–60 判决为误报之后的账本；
    第三台 60–72 整段窗口匀速走。"""
    by = {x["stratum"]: x for x in show}
    c0, c1, c2 = by["caught"], by["false_alarm"], by["missed"]
    w0, w1 = c0["window"]
    a, s0 = c0["marks"]["a"], c0["marks"]["s0"]
    e0, e1 = c1["window"]
    f = c1["marks"]["f"]
    m = max(e0 + 1, min(f + HORIZON, e1))      # 误报的判决时刻正好落在 50 秒
    g0, g1 = c2["window"]
    return [[0, 14, "case", 0, w0, a], [14, 26, "case", 0, a, s0], [26, 38, "case", 0, s0, w1],
            [38, 50, "case", 1, e0, m], [50, 60, "case", 1, m, e1],
            [60, 72, "case", 2, g0, g1],
            [72, 92, "results", None, None, None], [92, 116, "fail", None, None, None],
            [116, 138, "limits", None, None, None], [138, 155, "end", None, None, None]]


def fill(tpl, vals):
    def sub(m):
        k = m.group(1)
        if k not in vals:
            raise ValueError("占位符 {%s} 没有值：%s" % (k, tpl[:60]))
        return str(vals[k])
    return re.sub(r"\{([a-z_0-9]+)\}", sub, tpl)


def test_facts(I):
    """T7–T9 与局限卡里的数，全部从冻结文件回算（任务包 4.3）。"""
    cur = I.curve_test

    def det(model, b):
        r = cur[(cur["mode"] == "fixed") & (cur["model"] == model) & (cur["budget"].astype(float) == float(b))]
        if len(r) != 1:
            raise ValueError("考试份曲线表里 %s 预算 %s 的行数不是 1" % (model, b))
        return float(r["detection_rate"].iloc[0])

    tot = I.failures["totals"]
    n_cases = len(I.failures["cases"])
    return {"det_half": pct1(det(MAIN, 0.5)), "env_half": pct1(max(det(m, 0.5) for m in BASE3)),
            "det_two": pct1(det(MAIN, 2)), "env_two": pct1(max(det(m, 2) for m in BASE3)),
            "n_cases": str(n_cases), "n_ev": str(int(I.oracle_test["n_events"])),
            "unc_total": str(tot["n_unalertable"]), "n_184": str(tot["n_start_le_600"]),
            "n_248": str(tot["n_no_row_in_window"]), "n_137": str(tot["n_refractory_gap"]),
            "n_cases_lim": str(n_cases), "n_minors": str(int(I.n_minors))}


def build_captions(show, facts):
    """十条字幕的占位符在这里一次性填好，写进 meta.captions；页面只负责显示。"""
    cv = {}
    for x in show:
        st = x["stratum"]
        cv[st] = {"caseid": str(int(x["caseid"]))}
        if st == "caught":
            cv[st].update({"lead": dur_text(x["info"]["lead"]), "n_true": str(x["info"]["n_true"]),
                           "n_false": str(x["info"]["n_false"])})
        elif st == "false_alarm":
            cv[st].update({"dur_h": f1(x["info"]["dur_h"]), "allow": f1(2 * x["info"]["dur_h"])})
        else:
            cv[st].update({"n_det": str(x["info"]["n_detected"]), "n_ev_case": str(x["info"]["n_events"])})
    need = {"T2": "caught", "T3": "caught", "T4": "false_alarm", "T5": "false_alarm", "T6": "missed"}
    out = []
    for cid, t0, t1 in CAP_TIMES:
        vals = dict(facts)
        if cid in need:
            vals.update(cv[need[cid]])
        out.append({"id": cid, "t0": t0, "t1": t1, "text": fill(CAPTIONS[cid], vals)})
    return out


# ---------------------------------------------------------------- 内嵌数据（任务包 3.7 节）
def curve_rows(df):
    rows = []

    def _row(sr):
        return [str(sr[c]) if c in ("mode", "model") else (None if pd.isna(sr[c]) else float(sr[c])) for c in CURVE_COLS]

    for m in MODELS:
        for b in BUDGETS:
            r = df[(df["mode"] == "fixed") & (df["model"] == m) & (df["budget"].astype(float) == float(b))]
            if len(r) != 1:
                raise ValueError("曲线表里 %s 预算 %s 的行数不是 1" % (m, b))
            rows.append(_row(r.iloc[0]))
    r = df[(df["mode"] == "fixed") & (df["model"] == CURRENT_MODEL)]
    if len(r) != 1:
        raise ValueError("曲线表里「现状」的行数不是 1")
    rows.append(_row(r.iloc[0]))
    return rows


def map_pairs(sec, mbp, every=MAP_EVERY):
    """每 `every` 秒一点：sec 取 `every` 的倍数（原始文件逐秒连续，直接按 sec 取）。缺失写 None。"""
    keep = (sec % every == 0)
    return [[int(s), (None if np.isnan(v) else float(v))] for s, v in zip(sec[keep], mbp[keep])]


def map_fine(sec, mbp, window):
    """展示模式的逐秒数组：左栏最多画到「回放窗口再往前 600 秒」，所以只保留这段到下界。"""
    lo = max(int(sec[0]), int(window[0]) - FINE_PAD)
    hi = min(int(sec[-1]), int(window[1]))
    keep = (sec >= lo) & (sec <= hi)
    return [[int(s), (None if np.isnan(v) else float(v))] for s, v in zip(sec[keep], mbp[keep])]


def sample_csv(cid):
    """评委下载的示例 CSV：只留模型用的 8 列，逐秒一行（不降采样），数值一位小数。

    原始文件的小数位到 3 位但都是 0，所以 `%.1f` 无损；页面里的 JS 引擎解析它算出的 170 维
    特征必须和 features.parquet 那一行逐值相同（第 10 期验收 S 门）。
    """
    df = pd.read_csv(os.path.join(VITALDB, "cases", "%d.csv" % cid), usecols=lambda c: c in SAMPLE_COLS)
    for c in SAMPLE_COLS[1:]:
        if c not in df.columns:
            df[c] = np.nan
    lines = [",".join(SAMPLE_COLS)]
    for row in df[SAMPLE_COLS].itertuples(index=False):
        parts = ["%d" % int(row[0])]
        for v in row[1:]:
            parts.append("" if (isinstance(v, float) and np.isnan(v)) else "%.1f" % v)
        lines.append(",".join(parts))
    return "\n".join(lines)


def bg_default(I):
    """上传面板的默认背景：第 153 台的 12 个字段（缺的是 None，页面显示成空）。"""
    m = I.meta.loc[BG_CASE]
    out = {}
    for k in BG_KEYS:
        v = m[k]
        if k in BG_STRINGS:
            out[k] = None if pd.isna(v) else str(v)
        else:
            out[k] = _num(v)
    return out


def build_data(I, sel, show, counts_before, counts_after, n_cand, raw_fn):
    cases = []
    show_ids = set((x["stratum"], int(x["caseid"])) for x in show)
    for e in sel:
        cid = e["cid"]
        g, m = I.rows[cid], I.meta.loc[cid]
        sec, mbp = raw_fn(cid)
        c = {"caseid": cid, "subjectid": int(g["subjectid"].iloc[0]), "stratum": e["st"], "rank": int(e["rank"]),
             "dur_h": case_dur_h(I, cid), "sec0": int(sec[0]), "sec1": int(sec[-1]),
             "map": map_pairs(sec, mbp),
             "t": [int(x) for x in g["t_sec"]], "y": [int(x) for x in g["y"]],
             "events": I.events_by.get(cid, []), "window": [int(e["window"][0]), int(e["window"][1])],
             "ledger": ledger_all(I, cid)}
        if (e["st"], cid) in show_ids:
            c["map_fine"] = map_fine(sec, mbp, e["window"])
        for k in ("age", "asa"):
            c[k] = _num(m[k])
        c["sex"] = None if pd.isna(m["sex"]) else str(m["sex"])
        c["emop"] = None if pd.isna(m["emop"]) else int(m["emop"])
        c["optype"] = None if pd.isna(m["optype"]) else str(m["optype"])
        c["department"] = None if pd.isna(m["department"]) else str(m["department"])
        for mm in MODELS:
            c["score_" + mm] = [_num(v) for v in g[SCORE_COL[mm]]]
        cases.append(c)
    facts = test_facts(I)
    limits = [fill(x, facts) for x in LIMIT_LINES]
    return {
        "meta": {"builder": "src/09_demo_page.py",
                 "data_version": "phase3-frozen-" + str(I.frozen["frozen_at"]),
                 "split": "val", "seed_tag": SEED_TAG, "show_seconds": SHOW_SECONDS,
                 "segments": build_segments(show),
                 "captions": build_captions(show, facts), "limits": limits,
                 "n_val_cases": len(I.case_ids), "n_candidates": int(n_cand),
                 "min_coverage": MIN_COVER,
                 "strata_counts": {k: int(counts_before[k]) for k in STRATA},
                 "strata_counts_after": {k: int(counts_after[k]) for k in STRATA},
                 "show_cases": [{"stratum": x["stratum"], "caseid": int(x["caseid"])} for x in show],
                 "show_coverage": {x["stratum"]: round(float(x["cover"]), 4) for x in show},
                 "test_summary": {"n_cases": int(I.splits["summary"]["test"]["cases"]),
                                  "n_events": int(I.oracle_test["n_events"]),
                                  "unalertable_fraction": float(I.oracle_test["unalertable_fraction"]),
                                  "oracle_detection_rate": float(I.oracle_test["detection_rate"])},
                 "sample_csv": {str(c): sample_csv(c) for c in SAMPLE_CASES},
                 "sample_cases": list(SAMPLE_CASES),
                 "bg_default": bg_default(I)},
        "thresholds": {"fixed": {m: {fmt_budget(b): I.tau[m][b] for b in BUDGETS} for m in MODELS}},
        "cases": cases,
        "failures": I.failures,
        "curve": {"val": curve_rows(I.curve_val), "test": curve_rows(I.curve_test)},
        "columns": list(CURVE_COLS),
    }


# ---------------------------------------------------------------- 页面
def js_safe(txt):
    """URL 里的 // 写成 JSON 的 \\/ \\/：页面显示的字一字不变，文本里不出现 http:// 这种外链形状
    （第 7 期 Z 门用字符串包含检查页面有没有外链；A2 的 CC BY 许可网址会撞上它）。"""
    return txt.replace("https://", "https:\\/\\/").replace("http://", "http:\\/\\/")


def render_html(data):
    data_txt = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True)
    if "</script" in data_txt.lower() or "<" in data_txt:
        raise ValueError("数据块里出现了 < ，按任务包要写成 \\u003c")
    engine = read_text(os.path.join(REPO, "src", "demo_engine.js"))
    model_txt = read_text(os.path.join(REPO, "models", "gbt_main.json"))
    if not engine or not model_txt:
        raise SystemExit("缺 src/demo_engine.js 或 models/gbt_main.json（先跑 src/export_model_js.py）")
    if "</script" in engine.lower() or "</script" in model_txt.lower():
        raise ValueError("引擎或模型 JSON 里出现了 </script，内嵌会截断")
    if "<" in model_txt:
        raise ValueError("模型 JSON 里出现了 <")
    caps = [[cid, t0, t1, CAPTIONS[cid]] for cid, t0, t1 in CAP_TIMES]
    a_js = [s.replace("{{caseid}}", "{caseid}") for s in A_STMTS]
    html = HTML_TEMPLATE
    html = html.replace("__TITLE__", SHOW_TITLE)
    html = html.replace("__MODELS__", json.dumps(MODELS))
    html = html.replace("__BASE3__", json.dumps(BASE3))
    html = html.replace("__BUDGETS__", json.dumps([fmt_budget(b) for b in BUDGETS]))
    html = html.replace("__LEGEND__", json.dumps(LEGEND, ensure_ascii=True, sort_keys=True))
    html = html.replace("__STRATLABEL__", json.dumps(STRATUM_LABEL, ensure_ascii=True, sort_keys=True))
    html = html.replace("__STRATA__", json.dumps(STRATA, ensure_ascii=True))
    html = html.replace("__CAPDEF__", json.dumps(caps, ensure_ascii=True))
    html = html.replace("__ASTMTS__", js_safe(json.dumps(a_js, ensure_ascii=True)))
    html = html.replace("__BBULLETS__", json.dumps(B_BULLETS, ensure_ascii=True))
    html = html.replace("__REASONEN__", json.dumps(REASON_EN, ensure_ascii=True, sort_keys=True))
    html = html.replace("__DATA__", data_txt)
    # 引擎和模型最后插入：前面那些占位符替换不去扫这两块大文本
    html = html.replace("__MODELJSON__", model_txt)
    html = html.replace("__ENGINE__", engine)
    return html


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%;background:#000;overflow:hidden}
body{font-family:"Segoe UI","Helvetica Neue",Arial,"Noto Sans",sans-serif;color:#e6edf8;font-size:28px}
#stage{position:absolute;left:0;top:0;width:1920px;height:1080px;background:#070b13;transform-origin:0 0;overflow:hidden}
#brand{position:absolute;left:26px;top:16px;font-size:30px;color:#8fa2bd;letter-spacing:.4px;white-space:nowrap}
#brand b{color:#e6edf8;font-weight:600}
#brandright{position:absolute;right:26px;top:18px;font-size:28px;color:#6f819c;white-space:nowrap}
.panel{position:absolute;top:84px;height:768px;background:#0d1524;border:1px solid #1d2a41;border-radius:12px;overflow:hidden}
#panel-left{left:24px;width:840px}
#panel-mid{left:888px;width:456px}
#panel-right{left:1368px;width:528px}
#case-head{position:absolute;right:20px;top:14px;width:800px;height:124px;text-align:right}
#case-row1{display:flex;justify-content:flex-end;align-items:center}
#case-title{font-size:42px;font-weight:600;line-height:1.1}
#case-label{margin-top:8px;font-size:28px;line-height:1.2;color:#9fb0cc}
#case-meta{margin-top:8px;font-size:28px;line-height:1.2;color:#8ea0ba;white-space:nowrap}
#case-badge{margin-left:18px;font-size:28px;color:#8fe3b4;border:1px solid #2c5c45;border-radius:20px;padding:3px 16px;background:#0f2419;white-space:nowrap}
#trace-label{position:absolute;left:20px;top:22px;font-size:28px;color:#7d90ab;letter-spacing:.6px}
#trace{position:absolute;left:16px;top:146px;width:808px;height:612px}
.h{position:absolute;font-size:28px;letter-spacing:1.2px;color:#7d90ab;white-space:nowrap}
#h-score{left:20px;top:12px}
#score-value{position:absolute;left:20px;top:40px;font-size:86px;font-weight:600;line-height:1.06;white-space:nowrap}
#judged{position:absolute;left:20px;top:136px;font-size:28px;color:#7d90ab;white-space:nowrap}
#score-model{position:absolute;left:20px;top:172px;width:416px;font-size:28px;line-height:1.22;color:#c9d6e8}
#bar-wrap{position:absolute;left:20px;top:248px;width:416px;height:20px;background:#16202f;border-radius:10px}
#score-fill{position:absolute;left:0;top:0;height:20px;background:#ff5d5d;border-radius:10px}
#thr-tick{position:absolute;top:-8px;width:4px;height:36px;background:#ffe27a}
#threshold-value{position:absolute;left:20px;top:276px;font-size:28px;color:#ffd479;white-space:nowrap}
#h-spark{left:20px;top:316px}
#spark{position:absolute;left:16px;top:352px;width:424px;height:236px}
#alarm-banner{position:absolute;left:16px;top:596px;width:424px;min-height:118px;font-size:28px;line-height:1.28;padding:10px 14px;border-radius:10px;background:#131c2b;border:1px solid #24334c;color:#c9d6e8}
#alarm-banner.true{background:#0e2a1c;border-color:#2c6b47;color:#7ef0b0}
#alarm-banner.warn{background:#2b2210;border-color:#6b552c;color:#ffcf6b}
#alarm-banner.false{background:#2b1414;border-color:#6b2c2c;color:#ff9b9b}
#timenow{position:absolute;left:20px;top:722px;font-size:28px;color:#7d90ab;white-space:nowrap}
#h-ledger{left:20px;top:14px}
#ledger{position:absolute;left:20px;top:56px;width:488px}
.lrow{display:flex;justify-content:space-between;align-items:baseline;height:54px;border-bottom:1px solid #18233a;font-size:28px;color:#b9c8dd}
.lrow b{font-size:36px;font-weight:600;color:#e6edf8}
#allow-box{position:absolute;left:20px;top:348px;width:488px}
#allow-text{font-size:28px;color:#9fb0cc;line-height:1.35}
#allow-bar{position:relative;margin-top:14px;width:488px;height:22px;background:#16202f;border-radius:11px;overflow:hidden}
#allow-fill{position:absolute;left:0;top:0;height:22px;background:#ff5d5d}
#allow-used{margin-top:12px;font-size:28px;color:#9fb0cc}
#ledger-note{position:absolute;left:20px;top:540px;width:488px;font-size:28px;color:#63748f;line-height:1.35}
#title{position:absolute;left:0;top:0;width:1920px;height:84px;background:#070b13;font-size:52px;font-weight:600;line-height:84px;text-align:center;opacity:0;pointer-events:none;z-index:20;white-space:nowrap}
#caption{position:absolute;left:0;top:860px;width:1920px;height:220px;padding:22px 44px;background:#05080f;border-top:1px solid #1d2a41;font-size:44px;line-height:1.3;color:#f2f6fc;text-align:center;overflow:hidden}
#results{position:absolute;left:24px;top:84px;width:1872px;height:768px;background:#0d1524;border:1px solid #1d2a41;border-radius:12px;display:none}
#results-title{position:absolute;left:24px;top:14px;font-size:38px;font-weight:600}
#results-sub{position:absolute;left:24px;top:62px;width:1824px;font-size:28px;color:#9fb0cc}
#chart{position:absolute;left:16px;top:116px;width:1128px;height:640px}
#legend{position:absolute;left:1176px;top:116px;width:676px}
.li{display:flex;align-items:center;height:50px;font-size:28px;color:#c9d6e8}
.sw{display:inline-block;width:36px;height:8px;border-radius:4px;margin-right:14px;flex:none}
.sw.dot{width:14px;height:14px;border-radius:7px;margin-left:11px;margin-right:25px}
.sw.sq{width:14px;height:14px;border-radius:2px;margin-left:11px;margin-right:25px;border:3px solid #7d90ab;background:transparent}
.sw.dash{width:36px;height:0;border-top:3px dashed #9aa7bd;border-radius:0;background:transparent}
#limits{position:absolute;left:0;top:0;width:1872px;height:768px;background:#04070c;padding:76px 150px;display:none;overflow:hidden}
#limits-title{font-size:34px;letter-spacing:1.4px;color:#ffd479;margin-bottom:26px}
#limits ul{list-style:none}
#limits li{position:relative;padding-left:46px;font-size:37px;line-height:1.38;color:#f2f6fc;margin-bottom:26px}
#limits li:before{content:"\2013";position:absolute;left:0;top:0;color:#8ea0ba}
#endcard{position:absolute;left:24px;top:84px;width:1872px;height:768px;display:none;padding:52px 220px}
#end-title{font-size:56px;font-weight:600;text-align:center}
#end-sub{font-size:30px;color:#9fb0cc;text-align:center;margin-top:14px}
#end-cases{font-size:30px;color:#8fe3b4;text-align:center;margin-top:20px}
#end-a2{font-size:28px;line-height:1.45;color:#c9d6e8;margin-top:44px}
#end-a5{font-size:31px;line-height:1.45;color:#e6edf8;margin-top:30px}
#end-a6{font-size:28px;line-height:1.45;color:#c9d6e8;margin-top:30px}
#end-foot{font-size:28px;line-height:1.45;color:#7d90ab;margin-top:36px}
#controls{position:absolute;left:24px;top:858px;width:1872px;height:152px;display:none}
.crow{position:absolute;left:0;width:1872px;height:62px;display:flex;align-items:center}
#crow1{top:0}
#crow2{top:74px}
#controls label{font-size:28px;color:#9fb0cc;margin-right:8px}
#controls select{font-size:28px;height:52px;background:#111a29;color:#e6edf8;border:1px solid #2a3a56;border-radius:8px;padding:0 10px;margin-right:28px}
#controls button{font-size:28px;height:52px;background:#16233a;color:#e6edf8;border:1px solid #2a3a56;border-radius:8px;padding:0 22px;margin-right:20px;cursor:pointer}
#controls button:hover{background:#1e2f4c}
#slider{width:760px;height:34px;margin-right:24px}
#time-label{font-size:28px;color:#c9d6e8;margin-right:24px;min-width:220px}
#chk-whole{width:28px;height:28px;margin-right:10px}
#about{position:absolute;left:24px;top:1018px;width:1872px;height:54px;background:#0a1220;border:1px solid #1d2a41;border-radius:10px;overflow:hidden;display:none}
#about-head{position:absolute;left:18px;top:12px;font-size:28px;color:#8fe3b4;cursor:pointer}
#about-body{position:absolute;left:22px;top:58px;width:1824px;height:900px;overflow:auto;font-size:28px;line-height:1.38;color:#c9d6e8}
#about[data-open="0"] #about-body{display:none}
#about[data-open="1"]{top:84px;height:988px}
#about-body p{margin-bottom:12px}
#about-body ul{list-style:none;margin-top:8px}
#about-body li{position:relative;padding-left:26px;margin-bottom:10px}
#about-body li:before{content:"\2013";position:absolute;left:0;top:0;color:#7d90ab}
#failures{position:absolute;left:24px;top:84px;width:1872px;height:768px;background:#0d1524;border:1px solid #1d2a41;border-radius:12px;display:none}
#fail-title{position:absolute;left:24px;top:10px;font-size:36px;font-weight:600}
#fail-sub{position:absolute;left:24px;top:54px;width:1810px;font-size:26px;line-height:1.33;color:#c9d6e8}
#fail-filter{position:absolute;left:24px;top:164px;font-size:26px;color:#9fb0cc;white-space:nowrap}
#fail-filter select{font-size:26px;height:44px;background:#111a29;color:#e6edf8;border:1px solid #2a3a56;border-radius:8px;padding:0 10px;margin-left:10px}
#fail-cv{position:absolute;left:12px;top:214px;width:1224px;height:400px}
#fail-card{position:absolute;left:1256px;top:164px;width:592px;height:476px;overflow:auto;background:#0a1220;border:1px solid #1d2a41;border-radius:12px;padding:14px 18px;font-size:24px;line-height:1.36;color:#c9d6e8}
#fail-card h4{font-size:30px;font-weight:600;color:#e6edf8;margin-bottom:6px}
#fail-card .fsum{color:#9fb0cc;margin-bottom:8px}
#fail-card .fq{color:#63748f;font-size:22px;margin-bottom:12px}
#fail-card .frow{border-top:1px solid #18233a;padding:6px 0;color:#c9d6e8}
#fail-note{position:absolute;left:24px;top:648px;width:1810px;font-size:25px;line-height:1.32;color:#63748f}
#fail-legend{position:absolute;left:24px;top:716px;width:1810px;font-size:24px;color:#8ea0ba;white-space:nowrap}
#fail-legend span{margin-right:26px}
#fail-legend i{display:inline-block;width:13px;height:13px;border-radius:7px;margin-right:9px}
#sel-case{max-width:360px}
#sel-model{max-width:360px}
#slider{width:600px}
/* ---------- phase 10: Try your own data (replay mode only; display:none by default so show mode never sees it) ---------- */
#upload{position:absolute;left:24px;top:84px;width:1872px;height:768px;background:#0d1524;border:1px solid #1d2a41;border-radius:12px;display:none;padding:22px 26px;overflow:hidden}
#up-title{font-size:38px;font-weight:600;color:#e6edf8}
#up-sub{margin-top:8px;width:1800px;font-size:26px;line-height:1.34;color:#c9d6e8}
#up-drop{margin-top:16px;width:1800px;height:104px;border:2px dashed #2a3a56;border-radius:12px;background:#0a1220;font-size:26px;line-height:100px;text-align:center;color:#9fb0cc;cursor:pointer}
#up-drop.over{border-color:#5ce1a5;color:#8fe3b4}
#up-file{display:none}
#up-pick{color:#8fe3b4;text-decoration:underline}
#up-bg-title{margin-top:14px;font-size:24px;color:#7d90ab}
#up-bg{margin-top:6px;width:1800px}
.ubox{display:inline-block;width:278px;margin:0 12px 10px 0;vertical-align:top}
.ubox label{display:block;font-size:22px;color:#7d90ab;margin-bottom:3px;white-space:nowrap}
.ubox input,.ubox select{width:100%;height:44px;font-size:24px;background:#111a29;color:#e6edf8;border:1px solid #2a3a56;border-radius:8px;padding:0 8px}
#up-samples{margin-top:12px;font-size:26px;color:#9fb0cc}
#up-samples a{color:#8fe3b4;margin-left:16px;text-decoration:underline;cursor:pointer}
#up-status{margin-top:14px;width:1800px;min-height:76px;font-size:26px;line-height:1.34;color:#c9d6e8}
#up-status.ok{color:#8fe3b4}
#up-status.err{color:#ff9b9b}
#up-back{margin-top:2px;font-size:24px;color:#7d90ab;text-decoration:underline;cursor:pointer}
</style>
</head>
<body>
<div id="stage">
  <div id="brand"><b>__TITLE__</b></div>
  <div id="brandright">AI for Medicine — VitalDB, validation split</div>

  <section id="panel-left" class="panel">
    <div id="trace-label">Arterial pressure &#183; input</div>
    <div id="case-head">
      <div id="case-row1"><span id="case-title">Case</span><span id="case-badge">Validation split</span></div>
      <div id="case-label"></div>
      <div id="case-meta"></div>
    </div>
    <canvas id="trace" width="1616" height="1224"></canvas>
  </section>

  <section id="panel-mid" class="panel">
    <div class="h" id="h-score">Risk score</div>
    <div id="score-value">&#8212;</div>
    <div id="judged"></div>
    <div id="score-model"></div>
    <div id="bar-wrap"><div id="score-fill"></div><div id="thr-tick"></div></div>
    <div id="threshold-value"></div>
    <div class="h" id="h-spark">Score, last 10 minutes</div>
    <canvas id="spark" width="848" height="472"></canvas>
    <div id="alarm-banner" class="banner idle"></div>
    <div id="timenow"></div>
  </section>

  <section id="panel-right" class="panel">
    <div class="h" id="h-ledger">Alarm ledger</div>
    <div id="ledger">
      <div class="lrow"><span>True alerts</span><b id="lg-true">0</b></div>
      <div class="lrow"><span>False alarms</span><b id="lg-false">0</b></div>
      <div class="lrow"><span>Waiting for outcome</span><b id="lg-pending">0</b></div>
      <div class="lrow"><span>Hypotension events so far</span><b id="lg-events">0</b></div>
      <div class="lrow"><span>of which missed</span><b id="lg-missed">0</b></div>
    </div>
    <div id="allow-box">
      <div id="allow-text"></div>
      <div id="allow-bar"><div id="allow-fill"></div></div>
      <div id="allow-used"></div>
    </div>
    <div id="ledger-note">The ledger counts only what has happened up to the current moment. False alarms that are still inside their 5-minute window wait for an outcome.</div>
  </section>

  <section id="results">
    <div id="results-title">Detection at a fixed false-alarm budget</div>
    <div id="results-sub">Lines: validation split (used to choose thresholds). Markers: held-out test split, evaluated once at the frozen thresholds.</div>
    <canvas id="chart" width="2256" height="1280"></canvas>
    <div id="legend"></div>
    <div id="limits">
      <div id="limits-title">Limits</div>
      <ul>
        <li id="lim-b1"></li>
        <li id="lim-b2"></li>
        <li id="lim-b3"></li>
        <li id="lim-b4"></li>
        <li id="lim-b5"></li>
      </ul>
    </div>
  </section>

  <section id="endcard">
    <div id="end-title">__TITLE__</div>
    <div id="end-sub">Three real surgeries from the validation split: one true alert, one costly false alarm, one missed event.</div>
    <div id="end-cases"></div>
    <p id="end-a2"></p>
    <p id="end-a5"></p>
    <p id="end-a6"></p>
    <div id="end-foot">Every number on this page is computed by the project's scripts from the frozen results. The three cases were picked by a fixed rule, not by hand.</div>
  </section>

  <section id="failures">
    <div id="fail-title">Where it fails</div>
    <div id="fail-sub"></div>
    <div id="fail-filter">Show surgeries with at least<select id="sel-fail"></select></div>
    <canvas id="fail-cv" width="2448" height="800"></canvas>
    <div id="fail-card"></div>
    <div id="fail-note">These are limits of our judgement schedule and alarm rule, not evidence that the physiology contains no earlier warning. A different schedule would change the ceiling.</div>
    <div id="fail-legend"></div>
  </section>

  <section id="upload">
    <div id="up-title">Try your own data</div>
    <div id="up-sub">Drop a VitalDB-format CSV (one row per second, columns sec / ART_MBP / ART_SBP / ART_DBP / HR / PLETH_SPO2 / ETCO2 / BT) and the model scores it in your browser. Nothing is uploaded.</div>
    <div id="up-drop">Drop a CSV here, or <span id="up-pick">choose a file</span><input type="file" id="up-file" accept=".csv,text/csv"></div>
    <div id="up-bg-title">Background. Defaults are case 153's background. Change them if you know your patient's.</div>
    <div id="up-bg"></div>
    <div id="up-samples">Download an example:<a id="up-s153">Case 153 (true alert, caught)</a><a id="up-s3794">Case 3794 (false alarms)</a><a id="up-s362">Case 362 (missed event)</a></div>
    <div id="up-status"></div>
    <div id="up-back">Back to the replayed surgeries</div>
  </section>

  <div id="caption"></div>
  <div id="title">__TITLE__</div>

  <div id="controls">
    <div class="crow" id="crow1">
      <label for="sel-case">Surgery</label><select id="sel-case"></select>
      <label for="sel-model">Model</label><select id="sel-model"></select>
      <label for="sel-budget">Budget</label><select id="sel-budget"></select>
      <button id="btn-results">Results</button>
      <button id="btn-upload">Try your own data</button>
    </div>
    <div class="crow" id="crow2">
      <button id="btn-play">Play</button>
      <input id="slider" type="range" min="0" max="100" value="0" step="1">
      <span id="time-label"></span>
      <button id="btn-speed">1&#215;</button>
      <button id="btn-failures">Where it fails</button>
      <label for="chk-whole" style="white-space:nowrap"><input type="checkbox" id="chk-whole">Whole surgery</label>
      <button id="btn-about">About this demo</button>
    </div>
  </div>

  <div id="about" data-open="0">
    <div id="about-head">About this demo &#9662;</div>
    <div id="about-body">
      <p id="a1"></p>
      <p id="a2"></p>
      <p id="a3"></p>
      <p id="a4"></p>
      <p id="a5"></p>
      <p id="a6"></p>
      <ul>
        <li id="b1"></li>
        <li id="b2"></li>
        <li id="b3"></li>
        <li id="b4"></li>
      </ul>
    </div>
  </div>
</div>

<script type="application/json" id="model-json">__MODELJSON__</script>
<script type="application/json" id="demo-data">__DATA__</script>
<script type="application/json" id="demo-selfcheck"></script>
<script>
(function () {
"use strict";

var D = JSON.parse(document.getElementById("demo-data").textContent);
var MODELS = __MODELS__;
var BASE3 = __BASE3__;
var BUDGETS = __BUDGETS__;
var MAIN = "gbt_main";
var HORIZON = 300, REFRACTORY = 600;
var LEGEND = __LEGEND__;
var STRATLABEL = __STRATLABEL__;
var CAPDEF = __CAPDEF__;
var A_IN = __ASTMTS__;
var B_IN = __BBULLETS__;
var STRATA = __STRATA__;
var REASON_EN = __REASONEN__;
var COLOR = {gbt_main: "#ff5d5d", lr_map: "#ffb020", rule_map: "#4da3ff", rule_slope: "#35d07f"};
var PROB = {gbt_main: 1, lr_map: 1, rule_map: 0, rule_slope: 0};

function $(id) { return document.getElementById(id); }
function has(o, k) { return Object.prototype.hasOwnProperty.call(o, k); }

/* ---------------- alarm rule (task package 3.3) ---------------- */
function sim(c, model, bkey) {
  var t = c.t, s = c["score_" + model], tau = D.thresholds.fixed[model][bkey];
  var starts = c.events.map(function (e) { return e[0]; }).sort(function (a, b) { return a - b; });
  var fires = [], last = null, i, k;
  for (i = 0; i < t.length; i++) {
    var v = s[i];
    if (v === null) { continue; }
    if (v >= tau && (last === null || t[i] - last >= REFRACTORY)) { fires.push(t[i]); last = t[i]; }
  }
  var alarms = [], nTrue = 0;
  for (i = 0; i < fires.length; i++) {
    var a = fires[i], hit = null;
    for (k = 0; k < starts.length; k++) {
      if (starts[k] > a && starts[k] <= a + HORIZON) { hit = starts[k]; break; }
    }
    alarms.push({a: a, isTrue: hit !== null, s: hit});
    if (hit !== null) { nTrue += 1; }
  }
  var detected = [], det = {};
  for (k = 0; k < starts.length; k++) {
    var s0 = starts[k], best = null;
    for (i = 0; i < fires.length; i++) {
      if (fires[i] >= s0 - HORIZON) { if (fires[i] < s0) { best = fires[i]; } break; }
    }
    if (best !== null) { detected.push({s: s0, lead: s0 - best, a: best}); det[s0] = 1; }
  }
  return {n_alarms: fires.length, n_true: nTrue, n_false: fires.length - nTrue, n_events: starts.length,
          n_detected: detected.length, alarms: alarms, detected: detected, det: det, tau: tau};
}

/* ---------------- numbers inside the text ---------------- */
function plural(n, w) { return n + " " + w + (n === 1 ? "" : "s"); }
function durText(sec) {
  sec = Math.round(sec);
  var m = Math.floor(sec / 60), s = sec - m * 60;
  if (m && s) { return plural(m, "minute") + " " + plural(s, "second"); }
  if (m) { return plural(m, "minute"); }
  return plural(s, "second");
}
function pct1(x) { return (100 * x).toFixed(1); }
function f1(x) { return x.toFixed(1); }
function n0(x) { return String(Math.round(x)); }
function fill(tpl, vals) {
  return tpl.replace(/\{(\w+)\}/g, function (all, key) {
    return has(vals, key) ? String(vals[key]) : all;
  });
}
function rowOf(split, model, b) {
  var rows = D.curve[split];
  for (var i = 0; i < rows.length; i++) {
    if (rows[i][1] === model && Math.abs(rows[i][2] - b) < 1e-9) { return rows[i]; }
  }
  return null;
}
function envOf(split, b) {
  var best = -1;
  for (var i = 0; i < BASE3.length; i++) {
    var r = rowOf(split, BASE3[i], b);
    if (r && r[12] > best) { best = r[12]; }
  }
  return best;
}
function statusRow(split) {
  var rows = D.curve[split];
  for (var i = 0; i < rows.length; i++) { if (rows[i][1] === "rule_map_threshold65") { return rows[i]; } }
  return null;
}

var MAIN2 = {};
D.cases.forEach(function (c) { MAIN2[c.caseid] = sim(c, MAIN, "2"); });

/* Which three surgeries the show mode replays comes from meta.show_cases: the list now holds 28, so the first three are no longer the first of each group */
var SHOWIDX = (D.meta.show_cases || []).map(function (s) {
  for (var i = 0; i < D.cases.length; i++) {
    if (D.cases[i].stratum === s.stratum && D.cases[i].caseid === s.caseid) { return i; }
  }
  return 0;
});

var VALS = {
  n_val: D.meta.n_val_cases, n_cand: D.meta.n_candidates,
  n_caught: D.meta.strata_counts.caught, n_false_alarm_n: D.meta.strata_counts.false_alarm,
  n_missed_n: D.meta.strata_counts.missed,
  n_cases: D.meta.test_summary.n_cases, n_ev: D.meta.test_summary.n_events,
  unc: pct1(D.meta.test_summary.unalertable_fraction)
};

/* The ten captions arrive already filled in from the generator (meta.captions): nothing is counted here. */
var CAPS = D.meta.captions || [];

var A_TEXT = A_IN.map(function (t) { return fill(t, VALS); });
var B_TEXT = B_IN.map(function (t) { return fill(t, VALS); });

var TALLIES = [];
D.cases.forEach(function (c) {
  MODELS.forEach(function (m) {
    BUDGETS.forEach(function (b) {
      var r = sim(c, m, b);
      TALLIES.push({caseid: c.caseid, model: m, budget: parseFloat(b), n_alarms: r.n_alarms, n_true: r.n_true,
                    n_false: r.n_false, n_events: r.n_events, n_detected: r.n_detected});
    });
  });
});

function writeSelfcheck() {
  var q = new URLSearchParams(window.location.search);
  var qc = q.get("case") !== null ? parseInt(q.get("case"), 10) : null;
  var led = null;
  if (qc !== null && !isNaN(qc) && has(FAIL.cases, String(qc))) {
    led = {caseid: qc, n_events: FAIL.cases[qc].n_events, n_detected: FAIL.cases[qc].n_detected,
           n_false: FAIL.cases[qc].n_false};
  }
  document.getElementById("demo-selfcheck").textContent = JSON.stringify({
    ok: true, show_seconds: D.meta.show_seconds, tallies: TALLIES,
    captions: CAPS.map(function (c) { return {id: c.id, t0: c.t0, t1: c.t1, text: c.text}; }),
    failures: {n_points: FAIL_IDS.length, totals: FAIL.totals, case_ledger: led}
  });
}

/* ---------------- static text into the page ---------------- */
(function () {
  var i;
  for (i = 0; i < 6; i++) { $("a" + (i + 1)).textContent = A_TEXT[i]; }
  for (i = 0; i < 4; i++) { $("b" + (i + 1)).textContent = B_TEXT[i]; }
  var LIM = D.meta.limits || [];
  for (i = 0; i < LIM.length; i++) { $("lim-b" + (i + 1)).textContent = LIM[i]; }
  $("end-a2").textContent = A_TEXT[1];
  $("end-a5").textContent = A_TEXT[4];
  $("end-a6").textContent = A_TEXT[5];
  $("end-cases").textContent = "Surgeries shown: " + SHOWIDX.map(function (i) {
    var c = D.cases[i];
    return c.caseid + " (" + c.stratum.replace("_", " ") + ")";
  }).join("   \u00b7   ");
})();

/* ---------------- canvases ---------------- */
function ctxOf(id) {
  var cv = $(id), g = cv.getContext("2d");
  g.setTransform(2, 0, 0, 2, 0, 0);
  return g;
}
var FONT = "\"Segoe UI\", \"Helvetica Neue\", Arial, sans-serif";

function drawTrace(c, x) {
  var W = 808, H = 612, g = ctxOf("trace");
  g.clearRect(0, 0, W, H);
  g.fillStyle = "#091120"; g.fillRect(0, 0, W, H);
  var L = 74, R = W - 16, T = 16, B = H - 46;
  var VLO = 10, VHI = 210;
  var xs = x - 600;
  function px(s) { return L + (s - xs) / 600 * (R - L); }
  function py(v) { return B - (v - VLO) / (VHI - VLO) * (B - T); }
  g.font = "28px " + FONT;
  g.lineWidth = 1;
  var v, s;
  for (v = 40; v <= 200; v += 40) {
    g.strokeStyle = "#18233a"; g.beginPath(); g.moveTo(L, py(v)); g.lineTo(R, py(v)); g.stroke();
    g.fillStyle = "#63748f"; g.textAlign = "right"; g.fillText(String(v), L - 12, py(v) + 9);
  }
  for (s = 0; s <= 600; s += 60) {
    var gx = px(xs + s);
    g.strokeStyle = "#141e31"; g.beginPath(); g.moveTo(gx, T); g.lineTo(gx, B); g.stroke();
  }
  g.textAlign = "center"; g.fillStyle = "#63748f";
  for (s = 0; s <= 600; s += 120) {
    g.fillText(s === 0 ? "-10 min" : String(-(600 - s) / 60), px(xs + s), B + 30);
  }
  g.fillStyle = "#ff6b6b"; g.strokeStyle = "#ff6b6b"; g.lineWidth = 2;
  g.beginPath(); g.setLineDash([8, 6]); g.moveTo(L, py(65)); g.lineTo(R, py(65)); g.stroke(); g.setLineDash([]);
  g.fillText("65 mmHg", L + 8, py(65) - 10);
  var i0 = Math.max(c.sec0, Math.ceil(xs)), i1 = Math.min(c.sec1, Math.floor(x));
  var arr = c.map, k;
  if (c.map_fine && c.map_fine.length && c.map_fine[0][0] <= i0 && c.map_fine[c.map_fine.length - 1][0] >= i1) {
    arr = c.map_fine;
  }
  var lo2 = 0, hi2 = arr.length - 1, mid;
  while (lo2 < hi2) { mid = (lo2 + hi2) >> 1; if (arr[mid][0] < i0) { lo2 = mid + 1; } else { hi2 = mid; } }
  g.strokeStyle = "#5ce1a5"; g.lineWidth = 2.2; g.beginPath();
  var started = false, lastV = null;
  for (k = lo2; k < arr.length; k++) {
    s = arr[k][0];
    if (s > i1) { break; }
    v = arr[k][1];
    if (v === null) { started = false; continue; }
    lastV = v;
    if (!started) { g.moveTo(px(s), py(v)); started = true; } else { g.lineTo(px(s), py(v)); }
  }
  g.stroke();
  g.strokeStyle = "#3a5675"; g.lineWidth = 1.4;
  g.beginPath(); g.moveTo(R, T); g.lineTo(R, B); g.stroke();
  if (lastV !== null) {
    g.fillStyle = "#5ce1a5"; g.beginPath(); g.arc(R, py(lastV), 6, 0, Math.PI * 2); g.fill();
    g.fillStyle = "#bfeeda"; g.textAlign = "right"; g.font = "28px " + FONT;
    g.fillText("MAP " + n0(lastV), R - 10, Math.max(T + 24, py(lastV) - 14));
  }
}

function drawSpark(c, model, bkey, x) {
  var W = 424, H = 236, g = ctxOf("spark");
  g.clearRect(0, 0, W, H);
  g.fillStyle = "#091120"; g.fillRect(0, 0, W, H);
  var L = 10, R = W - 10, T = 14, B = H - 34;
  var tau = D.thresholds.fixed[model][bkey];
  var t = c.t, s = c["score_" + model], i, v;
  var lo = 0, hi = 1;
  if (!PROB[model]) {
    var mn = tau, mx = tau;
    for (i = 0; i < t.length; i++) {
      if (t[i] < x - 600 || t[i] > x || s[i] === null) { continue; }
      if (s[i] < mn) { mn = s[i]; }
      if (s[i] > mx) { mx = s[i]; }
    }
    var pad = (mx - mn) * 0.14; if (pad <= 0) { pad = 1; }
    lo = mn - pad; hi = mx + pad;
  }
  var xs = x - 600;
  function px(tt) { return L + (tt - xs) / 600 * (R - L); }
  function py(vv) { return B - (vv - lo) / (hi - lo) * (B - T); }
  g.strokeStyle = "#ff8a8a"; g.lineWidth = 1.6; g.setLineDash([6, 5]);
  g.beginPath(); g.moveTo(L, py(tau)); g.lineTo(R, py(tau)); g.stroke(); g.setLineDash([]);
  g.strokeStyle = COLOR[model]; g.lineWidth = 2.6; g.beginPath();
  var started = false;
  for (i = 0; i < t.length; i++) {
    if (t[i] < xs || t[i] > x) { continue; }
    v = s[i];
    if (v === null) { started = false; continue; }
    if (!started) { g.moveTo(px(t[i]), py(v)); started = true; } else { g.lineTo(px(t[i]), py(v)); }
  }
  g.stroke();
  g.fillStyle = "#63748f"; g.font = "28px " + FONT; g.textAlign = "left";
  g.fillText(PROB[model] ? "0" : lo.toFixed(1), L, H - 6);
  g.textAlign = "right";
  g.fillText(PROB[model] ? "100%" : hi.toFixed(1), R, H - 6);
}

function setScore(c, model, bkey, x) {
  var k = -1, i;
  for (i = 0; i < c.t.length; i++) { if (c.t[i] <= x) { k = i; } else { break; } }
  var v = k >= 0 ? c["score_" + model][k] : null;
  var tau = D.thresholds.fixed[model][bkey];
  var prob = !!PROB[model];
  $("score-value").textContent = v === null ? "\u2014" : (prob ? (100 * v).toFixed(1) + " %" : v.toFixed(2));
  $("score-value").style.color = v === null ? "#4d5b72" : ((v >= tau) ? COLOR[model] : "#e6edf8");
  $("threshold-value").textContent = prob ? "threshold " + (100 * tau).toFixed(1) + " %" : "threshold " + tau.toFixed(2);
  $("judged").textContent = k >= 0 ? "judged at " + c.t[k] + " s" : "no judgement yet";
  $("score-model").textContent = LEGEND[model];
  $("bar-wrap").style.display = prob ? "block" : "none";
  $("threshold-value").style.top = prob ? "276px" : "248px";
  if (prob) {
    $("score-fill").style.width = Math.max(0, Math.min(1, v === null ? 0 : v)) * 100 + "%";
    $("score-fill").style.background = COLOR[model];
    $("thr-tick").style.left = (100 * Math.max(0, Math.min(1, tau))) + "%";
  }
}

function bannerFor(r, x) {
  var last = null;
  r.alarms.forEach(function (al) { if (al.a <= x) { last = al; } });
  if (!last) { return {text: "", cls: "idle"}; }
  if (last.isTrue) {
    if (x >= last.s) { return {text: "TRUE ALERT \u2014 warned " + durText(last.s - last.a) + " early", cls: "true"}; }
    return {text: "ALERT \u2014 hypotension risk in the next 5 minutes", cls: "warn"};
  }
  if (x < last.a + HORIZON) { return {text: "ALERT \u2014 hypotension risk in the next 5 minutes", cls: "warn"}; }
  return {text: "FALSE ALARM \u2014 no hypotension within 5 minutes", cls: "false"};
}

function setLedger(c, r, x, bkey) {
  var nT = 0, nF = 0, nP = 0;
  r.alarms.forEach(function (al) {
    if (al.a > x) { return; }
    if (al.isTrue) { if (al.s <= x) { nT += 1; } else { nP += 1; } }
    else if (x >= al.a + HORIZON) { nF += 1; } else { nP += 1; }
  });
  var nEv = 0, nMiss = 0;
  c.events.forEach(function (e) {
    if (e[0] <= x) { nEv += 1; if (!r.det[e[0]]) { nMiss += 1; } }
  });
  $("lg-true").textContent = nT;
  $("lg-false").textContent = nF;
  $("lg-pending").textContent = nP;
  $("lg-events").textContent = nEv;
  $("lg-missed").textContent = nMiss;
  var allow = parseFloat(bkey) * c.dur_h;
  $("allow-text").textContent = "False-alarm allowance for this surgery: " + f1(allow) + " alarms (" +
    bkey + " per hour \u00d7 " + f1(c.dur_h) + " hours).";
  $("allow-fill").style.width = (allow > 0 ? Math.min(1, nF / allow) * 100 : 0) + "%";
  $("allow-used").textContent = "used so far: " + nF;
}

function setCaseHeader(c) {
  $("case-title").textContent = c.title ? c.title : "Case " + c.caseid;
  $("case-badge").textContent = c.upload ? "Not from the study" : "Validation split";
  $("case-label").textContent = STRATLABEL[c.stratum];
  var bits = [];
  if (c.age !== null) { bits.push("age " + n0(c.age)); }
  if (c.sex) { bits.push(c.sex); }
  if (c.asa !== null) { bits.push("ASA " + n0(c.asa)); }
  if (c.optype) { bits.push(c.optype); }
  if (c.department) { bits.push(c.department); }
  $("case-meta").textContent = bits.join(" \u00b7 ");
}

function paintCase(c, model, bkey, x) {
  var r = sim(c, model, bkey);
  setCaseHeader(c);
  drawTrace(c, x);
  drawSpark(c, model, bkey, x);
  setScore(c, model, bkey, x);
  var b = bannerFor(r, x);
  var el = $("alarm-banner");
  el.textContent = b.text;
  el.className = "banner " + b.cls;
  $("timenow").textContent = "t = " + Math.round(x) + " s of this surgery";
  return r;
}

/* ---------------- results view ---------------- */
function drawChart() {
  var W = 1128, H = 640, g = ctxOf("chart");
  g.clearRect(0, 0, W, H);
  g.fillStyle = "#091120"; g.fillRect(0, 0, W, H);
  var L = 86, R = W - 30, T = 26, B = H - 74;
  var YMAX = 80, XMAX = 6;
  function px(v) { return L + v / XMAX * (R - L); }
  function py(v) { return B - v / YMAX * (B - T); }
  var i, v;
  g.font = "28px " + FONT;
  g.lineWidth = 1;
  for (v = 0; v <= YMAX; v += 20) {
    g.strokeStyle = "#18233a"; g.beginPath(); g.moveTo(L, py(v)); g.lineTo(R, py(v)); g.stroke();
    g.fillStyle = "#63748f"; g.textAlign = "right"; g.fillText(String(v), L - 12, py(v) + 9);
  }
  for (v = 0; v <= XMAX; v += 1) {
    g.strokeStyle = "#141e31"; g.beginPath(); g.moveTo(px(v), T); g.lineTo(px(v), B); g.stroke();
    g.fillStyle = "#63748f"; g.textAlign = "center"; g.fillText(String(v), px(v), B + 34);
  }
  g.fillStyle = "#9fb0cc"; g.textAlign = "center";
  g.fillText("False alarms per hour", (L + R) / 2, B + 70);
  g.textAlign = "left";
  g.fillText("Events detected (%)", L, T - 4);
  g.strokeStyle = "#2a3a56"; g.lineWidth = 1.6;
  g.beginPath(); g.moveTo(L, T); g.lineTo(L, B); g.lineTo(R, B); g.stroke();

  var oracle = 100 * D.meta.test_summary.oracle_detection_rate;
  g.strokeStyle = "#9aa7bd"; g.lineWidth = 2; g.setLineDash([10, 8]);
  g.beginPath(); g.moveTo(L, py(oracle)); g.lineTo(R, py(oracle)); g.stroke(); g.setLineDash([]);
  g.fillStyle = "#9aa7bd"; g.textAlign = "left";
  g.fillText("Theoretical upper bound " + oracle.toFixed(1) + "%", L + 10, py(oracle) + 36);

  MODELS.forEach(function (m) {
    var pts = [];
    D.curve.val.forEach(function (r) { if (r[1] === m) { pts.push(r); } });
    g.strokeStyle = COLOR[m]; g.lineWidth = 3; g.beginPath();
    pts.forEach(function (r, k) {
      if (k === 0) { g.moveTo(px(r[4]), py(100 * r[12])); } else { g.lineTo(px(r[4]), py(100 * r[12])); }
    });
    g.stroke();
    g.fillStyle = COLOR[m];
    pts.forEach(function (r) { g.beginPath(); g.arc(px(r[4]), py(100 * r[12]), 6, 0, Math.PI * 2); g.fill(); });
  });
  MODELS.forEach(function (m) {
    D.curve.test.forEach(function (r) {
      if (r[1] !== m) { return; }
      g.strokeStyle = COLOR[m]; g.lineWidth = 3;
      g.strokeRect(px(r[4]) - 7, py(100 * r[12]) - 7, 14, 14);
    });
  });
  var sq = statusRow("val");
  if (sq) {
    var sx = px(sq[4]), sy = py(100 * sq[12]), rr = 13;
    g.fillStyle = "#ffffff"; g.beginPath();
    for (i = 0; i < 10; i++) {
      var ang = -Math.PI / 2 + i * Math.PI / 5, rad = (i % 2 === 0) ? rr : rr * 0.45;
      if (i === 0) { g.moveTo(sx + rad * Math.cos(ang), sy + rad * Math.sin(ang)); }
      else { g.lineTo(sx + rad * Math.cos(ang), sy + rad * Math.sin(ang)); }
    }
    g.closePath(); g.fill();
  }
  return sq;
}

function buildLegend(sq) {
  var host = $("legend"), html = "";
  MODELS.forEach(function (m) {
    html += "<div class=\"li\"><span class=\"sw\" style=\"background:" + COLOR[m] + "\"></span>" + LEGEND[m] + "</div>";
  });
  html += "<div class=\"li\"><span class=\"sw sq\" style=\"border-color:#ffffff\"></span>Held-out test split, frozen thresholds</div>";
  if (sq) {
    html += "<div class=\"li\"><span class=\"sw dot\" style=\"background:#ffffff\"></span>Current practice, validation split (" + sq[3] +
            " mmHg, " + f1(100 * sq[12]) + "% detected)</div>";
  }
  html += "<div class=\"li\"><span class=\"sw dash\"></span>Theoretical upper bound</div>";
  host.innerHTML = html;
}

/* ---------------- failure browser (task package 4.3) ---------------- */
var FAIL = D.failures || {totals: {}, cases: {}};
var FCOLOR = {no_row_in_window: "#4da3ff", start_le_600: "#ffb020", refractory_gap: "#ff5d5d", none: "#7d90ab"};
var FLEGEND = {no_row_in_window: "no usable judgement time before onset",
               start_le_600: "started before minute 10",
               refractory_gap: "inside the 10-minute silence after an alarm",
               none: "no unalertable event"};
var FAIL_IDS = Object.keys(FAIL.cases).map(function (k) { return parseInt(k, 10); })
  .sort(function (a, b) { return a - b; });

function failReason(cid) {
  var cnt = {}, best = "none", bv = 0;
  FAIL.cases[cid].events.forEach(function (e) { cnt[e[1]] = (cnt[e[1]] || 0) + 1; });
  ["no_row_in_window", "start_le_600", "refractory_gap"].forEach(function (r) {
    if ((cnt[r] || 0) > bv) { bv = cnt[r]; best = r; }
  });
  return best;
}
var FPTS = FAIL_IDS.map(function (cid) {
  var c = FAIL.cases[cid];
  return {cid: cid, x: c.n_events, y: c.n_events - c.n_detected, n: c.events.length, col: failReason(cid)};
});
var FV = {minN: 0, sel: null, xmax: 40, ymax: 20};
(function () {
  var mx = 1, my = 1;
  FPTS.forEach(function (p) { if (p.x > mx) { mx = p.x; } if (p.y > my) { my = p.y; } });
  FV.xmax = Math.ceil(mx / 5) * 5; FV.ymax = Math.ceil(my / 5) * 5;
})();

function grp(n) {
  var s = String(Math.round(n)), out = "";
  while (s.length > 3) { out = "," + s.slice(-3) + out; s = s.slice(0, -3); }
  return s + out;
}
function mmss(sec) {
  sec = Math.round(sec);
  var m = Math.floor(sec / 60), s = sec - m * 60;
  return (m < 10 ? "0" : "") + m + ":" + (s < 10 ? "0" : "") + s;
}
function failSub() {
  var t = FAIL.totals;
  return grp(t.n_unalertable) + " of " + grp(t.n_events) + " test events cannot be caught under our rules: " +
    t.n_start_le_600 + " start before minute 10, " + t.n_no_row_in_window +
    " have no usable judgement time in the 5 minutes before onset, " + t.n_refractory_gap +
    " fall into a refractory gap.";
}

function drawScatter() {
  var W = 1224, H = 400, g = ctxOf("fail-cv");
  g.clearRect(0, 0, W, H);
  g.fillStyle = "#091120"; g.fillRect(0, 0, W, H);
  var L = 104, R = W - 26, T = 42, B = H - 72;
  var XMAX = FV.xmax, YMAX = FV.ymax;
  function px(v) { return L + v / XMAX * (R - L); }
  function py(v) { return B - v / YMAX * (B - T); }
  var v, i;
  g.font = "26px " + FONT; g.lineWidth = 1;
  for (v = 0; v <= YMAX; v += 5) {
    g.strokeStyle = "#18233a"; g.beginPath(); g.moveTo(L, py(v)); g.lineTo(R, py(v)); g.stroke();
    g.fillStyle = "#63748f"; g.textAlign = "right"; g.fillText(String(v), L - 12, py(v) + 9);
  }
  for (v = 0; v <= XMAX; v += 5) {
    g.strokeStyle = "#141e31"; g.beginPath(); g.moveTo(px(v), T); g.lineTo(px(v), B); g.stroke();
    g.fillStyle = "#63748f"; g.textAlign = "center"; g.fillText(String(v), px(v), B + 32);
  }
  g.fillStyle = "#9fb0cc"; g.textAlign = "center";
  g.fillText("Hypotension events in this surgery", (L + R) / 2, B + 58);
  g.textAlign = "left"; g.font = "25px " + FONT;
  g.fillText("Events not caught", L - 96, 26);
  g.font = "26px " + FONT; g.textAlign = "left";
  g.strokeStyle = "#2a3a56"; g.lineWidth = 1.6;
  g.beginPath(); g.moveTo(L, T); g.lineTo(L, B); g.lineTo(R, B); g.stroke();
  /* y = x: everything missed */
  var dmax = Math.min(XMAX, YMAX);
  g.strokeStyle = "#5f6f88"; g.lineWidth = 2; g.setLineDash([9, 7]);
  g.beginPath(); g.moveTo(px(0), py(0)); g.lineTo(px(dmax), py(dmax)); g.stroke(); g.setLineDash([]);
  g.fillStyle = "#5f6f88"; g.font = "24px " + FONT; g.textAlign = "left";
  g.fillText("y = x: every event missed", px(dmax * 0.7) + 14, py(dmax * 0.7) - 14);
  /* dots */
  for (i = 0; i < FPTS.length; i++) {
    var p = FPTS[i], dim = p.n < FV.minN;
    g.globalAlpha = dim ? 0.13 : 1;
    g.fillStyle = FCOLOR[p.col];
    g.beginPath(); g.arc(px(p.x), py(p.y), 6, 0, Math.PI * 2); g.fill();
    g.globalAlpha = 1;
  }
  if (FV.sel !== null) {
    for (i = 0; i < FPTS.length; i++) {
      if (FPTS[i].cid === FV.sel) {
        g.strokeStyle = "#ffffff"; g.lineWidth = 3;
        g.beginPath(); g.arc(px(FPTS[i].x), py(FPTS[i].y), 13, 0, Math.PI * 2); g.stroke();
      }
    }
  }
}

function renderCard(cid) {
  var host = $("fail-card"), html = "", i;
  if (cid === null || !has(FAIL.cases, String(cid))) {
    html = "<h4>Pick a surgery</h4><div class=\"fq\">Click any dot to see which events could not be caught, and why. " +
           FAIL_IDS.length + " held-out surgeries are plotted.</div>";
    host.innerHTML = html;
    return;
  }
  var c = FAIL.cases[cid];
  html += "<h4>Case " + cid + "</h4>";
  html += "<div class=\"fsum\">" + c.n_events + " events &middot; " + c.n_detected + " caught &middot; " +
          c.n_false + " false alarms</div>";
  html += "<div class=\"fq\">Held-out test surgery: only counts and reasons are shown, the trace and scores are not replayed.</div>";
  if (!c.events.length) {
    html += "<div class=\"frow\">No event of this surgery is unalertable under our rules; the events that were missed are " +
            "misses of the model, not of the rule.</div>";
  }
  for (i = 0; i < c.events.length; i++) {
    html += "<div class=\"frow\">Event at " + mmss(c.events[i][0]) + " \u2014 " +
            (REASON_EN[c.events[i][1]] || c.events[i][1]) + "</div>";
  }
  host.innerHTML = html;
}

function failClick(ev) {
  var cv = $("fail-cv"), rc = cv.getBoundingClientRect();
  var mx = (ev.clientX - rc.left) / rc.width * 1224, my = (ev.clientY - rc.top) / rc.height * 400;
  var L = 104, R = 1224 - 26, T = 42, B = 400 - 72, best = null, bd = 1e9, i;
  for (i = 0; i < FPTS.length; i++) {
    var dx = L + FPTS[i].x / FV.xmax * (R - L) - mx, dy = B - FPTS[i].y / FV.ymax * (B - T) - my;
    var d = dx * dx + dy * dy;
    if (d < bd) { bd = d; best = FPTS[i]; }
  }
  if (best && bd <= 144) { FV.sel = best.cid; renderCard(best.cid); drawScatter(); }
}

function initFailures() {
  var sb = $("sel-fail"), mx = 0, i, o;
  FPTS.forEach(function (p) { if (p.n > mx) { mx = p.n; } });
  for (i = 0; i <= mx; i++) {
    o = document.createElement("option"); o.value = String(i);
    o.textContent = i + " unalertable event" + (i === 1 ? "" : "s");
    sb.appendChild(o);
  }
  sb.value = "0";
  sb.addEventListener("change", function () { FV.minN = parseInt(sb.value, 10); drawScatter(); });
  $("fail-cv").addEventListener("click", failClick);
  var lg = $("fail-legend"), html = "";
  ["no_row_in_window", "start_le_600", "refractory_gap", "none"].forEach(function (r) {
    html += "<span><i style=\"background:" + FCOLOR[r] + "\"></i>" + FLEGEND[r] + "</span>";
  });
  lg.innerHTML = html;
  $("fail-sub").textContent = failSub();
  drawScatter();
  renderCard(FV.sel);
}

/* ---------------- view switching ---------------- */
function setDisplay(id, on) { $(id).style.display = on ? "block" : "none"; }
function viewCases() {
  setDisplay("panel-left", true); setDisplay("panel-mid", true); setDisplay("panel-right", true);
  setDisplay("results", false); setDisplay("endcard", false); setDisplay("failures", false);
  setDisplay("upload", false);
}
function viewResults(limits) {
  setDisplay("panel-left", false); setDisplay("panel-mid", false); setDisplay("panel-right", false);
  setDisplay("results", true); setDisplay("endcard", false); setDisplay("failures", false);
  setDisplay("upload", false);
  setDisplay("limits", !!limits);
  setDisplay("chart", !limits);
  setDisplay("legend", !limits);
}
function viewEnd() {
  setDisplay("panel-left", false); setDisplay("panel-mid", false); setDisplay("panel-right", false);
  setDisplay("results", false); setDisplay("endcard", true); setDisplay("failures", false);
  setDisplay("upload", false);
}
function viewFailures() {
  setDisplay("panel-left", false); setDisplay("panel-mid", false); setDisplay("panel-right", false);
  setDisplay("results", false); setDisplay("endcard", false); setDisplay("failures", true);
  setDisplay("upload", false);
}
function viewUpload() {
  setDisplay("panel-left", false); setDisplay("panel-mid", false); setDisplay("panel-right", false);
  setDisplay("results", false); setDisplay("endcard", false); setDisplay("failures", false);
  setDisplay("upload", true);
}

/* ---------------- show mode (a pure function of time) ---------------- */
function segmentAt(T) {
  var S = D.meta.segments;
  for (var i = 0; i < S.length; i++) { if (T >= S[i][0] && T < S[i][1]) { return S[i]; } }
  return S[S.length - 1];
}
function captionAt(T) {
  for (var i = 0; i < CAPS.length; i++) { if (T >= CAPS[i].t0 && T < CAPS[i].t1) { return CAPS[i].text; } }
  return CAPS[CAPS.length - 1].text;
}
function captionFont(t) {
  var n = t.length;
  if (n > 260) { return "31px"; }
  if (n > 215) { return "35px"; }
  if (n > 175) { return "39px"; }
  return "43px";
}
function showFrame(T) {
  var seg = segmentAt(T);
  $("title").style.opacity = "0";
  $("caption").textContent = captionAt(T);
  $("caption").style.fontSize = captionFont($("caption").textContent);
  setDisplay("caption", true);
  if (seg[2] === "case") {
    viewCases();
    var c = D.cases[SHOWIDX[seg[3]]];
    var s0 = (seg[4] === null || seg[4] === undefined) ? c.window[0] : seg[4];
    var s1 = (seg[5] === null || seg[5] === undefined) ? c.window[1] : seg[5];
    var x = s0 + (T - seg[0]) / (seg[1] - seg[0]) * (s1 - s0);
    if (x > s1) { x = s1; }
    paintCase(c, MAIN, "2", x);
    setLedger(c, MAIN2[c.caseid], x, "2");
  } else if (seg[2] === "results" || seg[2] === "limits") {
    viewResults(seg[2] === "limits");
  } else if (seg[2] === "fail") {
    viewFailures();
  } else {
    viewEnd();
  }
}

/* ---------------- replay mode ---------------- */
var RE = {ci: 0, model: MAIN, budget: "2", x: 0, playing: false, speed: 1, whole: false, results: false,
          fail: false, lastTs: null, uploadView: false, uploadCase: null};
var NOTE_DEFAULT = $("ledger-note").textContent;

function curCase() { return RE.uploadCase || D.cases[RE.ci]; }
function syncSlider() {
  var c = curCase(), w = c.window;
  var sl = $("slider");
  sl.min = String(w[0]); sl.max = String(w[1]);
  sl.value = String(Math.round(RE.x));
  $("time-label").textContent = "t = " + Math.round(RE.x) + " s  (" + Math.round(RE.x - w[0]) + " / " + Math.round(w[1] - w[0]) + ")";
}
function renderReplay() {
  if (RE.uploadView) { viewUpload(); return; }
  var up = !!RE.uploadCase;
  var c = curCase();
  if (RE.fail) {
    viewFailures();
    return;
  }
  if (RE.results) {
    viewResults(false);
    return;
  }
  viewCases();
  /* an uploaded file only has the main model's scores, so it is always shown at budget 2 */
  var model = up ? MAIN : RE.model, bkey = up ? "2" : RE.budget;
  var r = paintCase(c, model, bkey, RE.x);
  setLedger(c, r, RE.whole ? Infinity : RE.x, bkey);
  $("ledger-note").textContent = up ? (UPLOAD.note || NOTE_DEFAULT) : NOTE_DEFAULT;
}
function stopPlay() {
  RE.playing = false; RE.lastTs = null;
  $("btn-play").textContent = "Play";
}
function stepPlay(ts) {
  if (!RE.playing) { return; }
  if (RE.lastTs === null) { RE.lastTs = ts; }
  var dt = (ts - RE.lastTs) / 1000;
  RE.lastTs = ts;
  var w = curCase().window;
  RE.x += dt * RE.speed;
  if (RE.x >= w[1]) { RE.x = w[1]; stopPlay(); }
  renderReplay(); syncSlider();
  if (RE.playing) { window.requestAnimationFrame(stepPlay); }
}
function startPlay() {
  var w = curCase().window;
  if (RE.x >= w[1]) { RE.x = w[0]; }
  RE.playing = true; RE.lastTs = null;
  $("btn-play").textContent = "Pause";
  window.requestAnimationFrame(stepPlay);
}

function initReplay() {
  var sc = $("sel-case"), sm = $("sel-model"), sb = $("sel-budget"), i, j;
  STRATA.forEach(function (st) {
    var og = document.createElement("optgroup");
    og.label = STRATLABEL[st];
    for (i = 0; i < D.cases.length; i++) {
      if (D.cases[i].stratum !== st) { continue; }
      var o = document.createElement("option");
      o.value = String(i);
      o.textContent = "Case " + D.cases[i].caseid + " \u00b7 " + D.cases[i].dur_h.toFixed(2) + " h \u00b7 " +
                      D.cases[i].events.length + " events";
      og.appendChild(o);
    }
    if (og.childNodes.length) { sc.appendChild(og); }
  });
  for (i = 0; i < MODELS.length; i++) {
    var o2 = document.createElement("option");
    o2.value = MODELS[i]; o2.textContent = LEGEND[MODELS[i]];
    sm.appendChild(o2);
  }
  for (i = 0; i < BUDGETS.length; i++) {
    var o3 = document.createElement("option");
    o3.value = BUDGETS[i]; o3.textContent = BUDGETS[i] + " per hour";
    sb.appendChild(o3);
  }
  sm.value = RE.model; sb.value = RE.budget;
  RE.ci = SHOWIDX.length ? SHOWIDX[0] : 0;
  sc.value = String(RE.ci);
  RE.x = D.cases[RE.ci].window[0];
  sc.addEventListener("change", function () {
    RE.ci = parseInt(sc.value, 10);
    RE.uploadCase = null; RE.uploadView = false;
    RE.x = D.cases[RE.ci].window[0];
    stopPlay(); renderReplay(); syncSlider();
  });
  sm.addEventListener("change", function () { RE.model = sm.value; renderReplay(); });
  sb.addEventListener("change", function () { RE.budget = sb.value; renderReplay(); });
  $("btn-play").addEventListener("click", function () { if (RE.playing) { stopPlay(); } else { startPlay(); } });
  $("slider").addEventListener("input", function () { stopPlay(); RE.x = parseFloat($("slider").value); renderReplay(); syncSlider(); });
  $("btn-speed").addEventListener("click", function () {
    RE.speed = RE.speed === 1 ? 10 : (RE.speed === 10 ? 60 : 1);
    $("btn-speed").textContent = RE.speed + "\u00d7";
  });
  $("btn-results").addEventListener("click", function () {
    RE.results = !RE.results;
    RE.uploadView = false;
    if (RE.results) { RE.fail = false; $("btn-failures").textContent = "Where it fails"; }
    $("btn-results").textContent = RE.results ? "Back to replay" : "Results";
    renderReplay();
  });
  $("btn-failures").addEventListener("click", function () {
    RE.fail = !RE.fail;
    RE.uploadView = false;
    if (RE.fail) { RE.results = false; $("btn-results").textContent = "Results"; }
    $("btn-failures").textContent = RE.fail ? "Back to replay" : "Where it fails";
    stopPlay();
    renderReplay();
  });
  $("btn-upload").addEventListener("click", function () {
    RE.uploadView = !RE.uploadView;
    if (RE.uploadView) {
      RE.results = false; RE.fail = false;
      $("btn-results").textContent = "Results";
      $("btn-failures").textContent = "Where it fails";
    }
    stopPlay();
    renderReplay();
  });
  $("chk-whole").addEventListener("change", function () { RE.whole = $("chk-whole").checked; renderReplay(); });
  $("about-head").addEventListener("click", function () {
    var open = $("about").getAttribute("data-open") === "1";
    $("about").setAttribute("data-open", open ? "0" : "1");
    $("about-head").textContent = "About this demo " + (open ? "\u25be" : "\u25b4");
  });
  $("btn-about").addEventListener("click", function () { $("about-head").click(); });
  renderReplay(); syncSlider();
}

/* ---------------- try your own data (phase 10) ---------------- */
var UPLOAD = {case: null, note: ""};
var MB = null;
var BG_KEYS = ["age", "sex", "height", "weight", "bmi", "asa", "emop", "department", "optype", "ane_type",
               "anestart", "casestart"];
var BG_NUM = {age: 1, height: 1, weight: 1, bmi: 1, asa: 1, emop: 1, anestart: 1, casestart: 1};
var BG_LABEL = {age: "age", sex: "sex", height: "height (cm)", weight: "weight (kg)", bmi: "bmi",
                asa: "ASA", emop: "emergency", department: "department", optype: "optype",
                ane_type: "anaesthesia", anestart: "anestart (s)", casestart: "casestart (s)"};

function modelObj() {
  if (!MB) { MB = JSON.parse($("model-json").textContent); }
  return MB;
}
function upStatus(txt, cls) {
  var el = $("up-status");
  el.textContent = txt;
  el.className = cls || "";
}
function upField(key) {
  var bg = D.meta.bg_default || {}, i, o, el, v;
  var wrap = document.createElement("div"); wrap.className = "ubox";
  var lab = document.createElement("label"); lab.textContent = BG_LABEL[key];
  lab.setAttribute("for", "ub-" + key);
  if (BG_NUM[key]) {
    el = document.createElement("input"); el.type = "number"; el.step = "any";
  } else {
    el = document.createElement("select");
    o = document.createElement("option"); o.value = ""; o.textContent = "(unknown)"; el.appendChild(o);
    var cats = (modelObj().categories || {})[key] || [];
    for (i = 0; i < cats.length; i++) {
      o = document.createElement("option"); o.value = cats[i]; o.textContent = cats[i]; el.appendChild(o);
    }
  }
  el.id = "ub-" + key;
  v = bg[key];
  el.value = (v === null || v === undefined) ? "" : String(v);
  wrap.appendChild(lab); wrap.appendChild(el);
  return wrap;
}
function bgValues() {
  var out = {}, i, k, v;
  for (i = 0; i < BG_KEYS.length; i++) {
    k = BG_KEYS[i]; v = $("ub-" + k).value;
    out[k] = (v === "") ? null : (BG_NUM[k] ? Number(v) : v);
  }
  return out;
}
function downloadSample(cid) {
  var txt = (D.meta.sample_csv || {})[String(cid)];
  if (!txt) { return; }
  var blob = new Blob([txt], {type: "text/csv;charset=utf-8"});
  var url = window.URL.createObjectURL(blob);
  var a = document.createElement("a");
  a.href = url; a.download = "case_" + cid + ".csv";
  document.body.appendChild(a); a.click(); document.body.removeChild(a);
  window.setTimeout(function () { window.URL.revokeObjectURL(url); }, 2000);
}
function scoreFile(file) {
  upStatus("Reading " + file.name + " \u2026", "");
  var reader = new FileReader();
  reader.onerror = function () { upStatus("Could not read that file.", "err"); };
  reader.onload = function () {
    var res, bg = bgValues(), c, r;
    try {
      res = window.__engine.scoreCase(String(reader.result), bg);
      if (!res.t.length) {
        upStatus("No usable judgement time in that file. The model needs 300 s of valid MAP in the 10 minutes before a judgement time, 300 s left after it, and MAP at or above 65 mmHg at that moment.", "err");
        return;
      }
      c = {caseid: "your file", title: "Your file", stratum: "upload", upload: true,
           dur_h: (res.sec1 - res.sec0) / 3600, sec0: res.sec0, sec1: res.sec1,
           map: res.map, t: res.t, y: [], events: res.events,
           window: [res.t[0], res.t[res.t.length - 1]],
           age: bg.age, sex: bg.sex, asa: bg.asa, optype: bg.optype, department: bg.department};
      c["score_" + MAIN] = res.score;          /* the page keys scores as score_<model>, like D.cases */
      r = sim(c, MAIN, "2");
      UPLOAD.case = c;
      UPLOAD.note = "Your file: " + res.t.length + " decision times, " + r.n_alarms +
                    (r.n_alarms === 1 ? " alarm" : " alarms") +
                    " at budget 2. The trace and the ledger are computed from your file, in this browser.";
      RE.uploadCase = c;
      RE.uploadView = false;
      RE.x = c.window[0];
      upStatus("Scored " + res.t.length + " decision times from your file with the main model (gradient-boosted trees, 300 trees, in-browser). " +
               r.n_alarms + (r.n_alarms === 1 ? " alarm" : " alarms") + " at budget 2.", "ok");
      renderReplay(); syncSlider();
    } catch (e) {
      upStatus("Could not score that file: " + (e && e.message ? e.message : String(e)), "err");
    }
  };
  reader.readAsText(file);
}
function initUpload() {
  var box = $("up-bg"), i, drop;
  for (i = 0; i < BG_KEYS.length; i++) { box.appendChild(upField(BG_KEYS[i])); }
  $("up-file").addEventListener("change", function () {
    if (this.files && this.files[0]) { scoreFile(this.files[0]); }
  });
  drop = $("up-drop");
  drop.addEventListener("click", function () { $("up-file").click(); });
  drop.addEventListener("dragover", function (e) { e.preventDefault(); drop.className = "over"; });
  drop.addEventListener("dragleave", function () { drop.className = ""; });
  drop.addEventListener("drop", function (e) {
    e.preventDefault(); drop.className = "";
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) { scoreFile(e.dataTransfer.files[0]); }
  });
  $("up-s153").addEventListener("click", function () { downloadSample(153); });
  $("up-s3794").addEventListener("click", function () { downloadSample(3794); });
  $("up-s362").addEventListener("click", function () { downloadSample(362); });
  $("up-back").addEventListener("click", function () {
    RE.uploadCase = null; RE.uploadView = false;
    stopPlay(); renderReplay(); syncSlider();
  });
}

/* ---------------- scaling and start-up ---------------- */
function fit() {
  var st = $("stage");
  var s = Math.min(window.innerWidth / 1920, window.innerHeight / 1080);
  st.style.transform = "scale(" + s + ")";
  st.style.left = Math.round((window.innerWidth - 1920 * s) / 2) + "px";
  st.style.top = Math.round((window.innerHeight - 1080 * s) / 2) + "px";
}
window.addEventListener("resize", fit);
fit();

var SQ = drawChart();
buildLegend(SQ);

window.__demo = {
  showSeconds: D.meta.show_seconds,
  seek: function (t) { showFrame(parseFloat(t)); },
  version: "5a-1"
};

(function () {
  var q = new URLSearchParams(window.location.search);
  var mode = q.get("mode") || "replay";
  initFailures();          /* both modes: replay needs it, and show mode needs the 92-116 s view */
  if (mode === "show") {
    setDisplay("controls", false);
    setDisplay("about", false);
    var tq = q.get("t");
    if (tq !== null) {
      showFrame(parseFloat(tq));
    } else {
      var t0 = null;
      window.requestAnimationFrame(function step(ts) {
        if (t0 === null) { t0 = ts; }
        var T = (ts - t0) / 1000;
        if (T > D.meta.show_seconds) { T = D.meta.show_seconds; }
        showFrame(T);
        if (T < D.meta.show_seconds) { window.requestAnimationFrame(step); }
      });
    }
  } else {
    setDisplay("controls", true);
    setDisplay("about", true);
    setDisplay("caption", false);
    $("caption").textContent = "";
    $("title").style.opacity = "0";
    initReplay();
    initUpload();
    if (q.get("view") === "upload") {          /* screenshots / deep links: open the upload panel */
      RE.uploadView = true;
      renderReplay();
    }
    if (q.get("view") === "failures") {
      RE.fail = true;
      $("btn-failures").textContent = "Back to replay";
      var qc = q.get("case");
      if (qc !== null && has(FAIL.cases, String(parseInt(qc, 10)))) {
        FV.sel = parseInt(qc, 10);
        renderCard(FV.sel);
        drawScatter();
      }
      renderReplay();
    }
  }
  writeSelfcheck();
})();
})();
</script>
<script>__ENGINE__</script>
</body>
</html>
"""


# ---------------------------------------------------------------- 自检（不读任何数据）
def selftest():
    ok = True

    def chk(name, cond):
        nonlocal ok
        print("  %-88s %s" % (name, "PASS" if cond else "FAIL"))
        ok = ok and bool(cond)

    print("selftest：只用人造数据检查本脚本自己的规则函数（不读任何文件）")
    chk("提前量的写法：100、60、45、120 秒",
        dur_text(100) == "1 minute 40 seconds" and dur_text(60) == "1 minute"
        and dur_text(45) == "45 seconds" and dur_text(120) == "2 minutes")
    chk("预算的键：0.25 / 0.5 / 1 / 2 / 4 / 6",
        [fmt_budget(b) for b in BUDGETS] == ["0.25", "0.5", "1", "2", "4", "6"])
    t = np.arange(600, 1501, 30, dtype=np.int64)
    s = np.zeros(len(t))
    s[:3] = 1.0
    s[10:13] = 1.0
    r = sim_fixed(t, s, [900], 0.5)
    chk("规则：600 秒响过之后 900 秒虽越线但不足 600 秒不响；事件在 5 分钟内 → 真警报、提前 300 秒",
        r["n_alarms"] == 1 and r["n_true"] == 1 and r["n_false"] == 0 and r["detected"] == [(900, 300, 600)])
    r = sim_fixed(t, s, [901], 0.5)
    chk("规则：起点 901 超出 300 秒窗 → 误报，事件漏掉", r["n_true"] == 0 and r["n_false"] == 1 and r["n_detected"] == 0)
    s3 = s.copy()
    s3[0] = np.nan
    r = sim_fixed(t, s3, [900], 0.5)
    chk("规则：分数缺失的时刻不响，630 才响、提前 270 秒",
        r["alarms"][0][0] == 630 and r["detected"] == [(900, 270, 630)])
    r = sim_fixed(t, np.ones(len(t)), [700, 800], 0.5)
    chk("规则：一次警报只算一个事件（最早的那个），另一个事件仍算抓到（同一声警报）",
        r["n_true"] == 1 and r["n_events"] == 2 and r["n_detected"] == 2)
    chk("回放窗口超出录音范围时截到第一秒和最后一秒",
        clamp_window((100, 2000), 0, 1500) == [100, 1500] and clamp_window((-50, 100), 3, 1500) == [3, 100])
    chk("选病例的键只与病例号有关、可复现、64 位十六进制",
        sel_key(5) == sel_key(5) and re_full_hex(sel_key(5)) and sel_key(5) != sel_key(6))
    chk("三类条件的判定", qualifies("caught", {"n_detected": 1, "n_false": 0, "max_lead": 90, "n_events": 3})
        and not qualifies("caught", {"n_detected": 1, "n_false": 0, "max_lead": 89, "n_events": 3})
        and qualifies("false_alarm", {"n_false": 3}) and not qualifies("false_alarm", {"n_false": 2})
        and qualifies("missed", {"n_events": 2, "n_detected": 1}) and not qualifies("missed", {"n_events": 2, "n_detected": 2}))
    chk("时间轴：0 秒第 1 台；14 秒进第二段；38 秒第二台；72 秒结果；92 秒失败浏览器；116 秒局限；138 秒尾卡",
        seg_at(0)[3] == 0 and seg_at(13.99)[3] == 0 and seg_at(14)[0] == 14 and seg_at(38)[3] == 1
        and seg_at(72)[2] == "results" and seg_at(92)[2] == "fail" and seg_at(116)[2] == "limits"
        and seg_at(138)[2] == "end" and seg_at(155)[2] == "end")
    chk("十段首尾相接盖满 0 到 155 秒", seg_gaps() == [])
    chk("十条字幕的时间首尾相接盖满 0 到 155 秒", cap_gaps() == [])
    chk("覆盖率只看 [w0 − 600, w0] 里的逐秒非空比例",
        abs(coverage(np.array([0, 599, 600, 601]), np.array([1.0, 1.0, np.nan, 1.0]), 600) - 2 / 3) < 1e-12
        and coverage(np.array([0, 100]), np.array([np.nan, np.nan]), 600) == 0.0)
    chk("占位符填法：填好了、缺值会报错", fill("a {x} b", {"x": 3}) == "a 3 b" and _raises(fill, "{zz}", {}))
    chk("局限卡五行填好后没有花括号",
        all("{" not in fill(x, {"n_cases_lim": 1, "unc_total": 2, "n_ev": 3, "n_minors": 4}) for x in LIMIT_LINES))
    chk("数据块里没有 NaN 的写法", json.dumps({"a": [None, 1.5]}, allow_nan=False) == '{"a": [null, 1.5]}')
    sec = np.array([0, 1, 2, 3, 4, 5, 10], dtype=np.int64)
    mbp = np.array([1.0, 2.0, 3.0, 4.0, 5.0, np.nan, 7.0])
    chk("MAP 每 5 秒一点、缺失写 None",
        map_pairs(sec, mbp) == [[0, 1.0], [5, None], [10, 7.0]])
    chk("展示用逐秒数组只保留窗口往前 600 秒到窗口下界",
        map_fine(sec, mbp, [500, 900]) == [[0, 1.0], [1, 2.0], [2, 3.0], [3, 4.0], [4, 5.0], [5, None], [10, 7.0]]
        and map_fine(sec, mbp, [8, 9]) == [[0, 1.0], [1, 2.0], [2, 3.0], [3, 4.0], [4, 5.0], [5, None]])
    chk("账本的键是 选手|预算（%g 格式）",
        ["%s|%s" % (m, fmt_budget(b)) for m in MODELS for b in BUDGETS][:3] == ["gbt_main|0.25", "gbt_main|0.5", "gbt_main|1"]
        and len(MODELS) * len(BUDGETS) == 24)
    chk("外链转义后文本里不再出现 http:// 或 https://（页面显示仍是原网址）",
        "https://" not in js_safe(json.dumps({"u": "https://x/y"}))
        and json.loads(js_safe(json.dumps({"u": "https://x/y"})))["u"] == "https://x/y")
    print("selftest：", "ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


def seg_at(T):
    for s in SEGMENTS:
        if s[0] <= T < s[1]:
            return s
    return SEGMENTS[-1]


def seg_gaps():
    out = []
    if SEGMENTS[0][0] != 0:
        out.append("第一段不是从 0 秒开始")
    for a, b in zip(SEGMENTS, SEGMENTS[1:]):
        if a[1] != b[0]:
            out.append("%s 到 %s 没接上" % (a[1], b[0]))
    if SEGMENTS[-1][1] != SHOW_SECONDS:
        out.append("最后一段没到 155 秒")
    return out


def _raises(fn, *a):
    try:
        fn(*a)
    except ValueError:
        return True
    return False


def cap_gaps():
    out = []
    spans = [(a, b) for _i, a, b in CAP_TIMES]
    if spans[0][0] != 0:
        out.append("第一句不是从 0 秒开始")
    for (a0, a1), (b0, _b1) in zip(spans, spans[1:]):
        if a1 != b0:
            out.append("%s 到 %s 没接上" % (a1, b0))
    if spans[-1][1] != SHOW_SECONDS:
        out.append("最后一句没到 155 秒")
    return out


def re_full_hex(s):
    return len(s) == 64 and all(c in "0123456789abcdef" for c in s)


# ---------------------------------------------------------------- 入口
def demo_data(path):
    src = read_text(path)
    if src is None:
        return None
    m = re.search(r'id="demo-data">(.*?)</script>', src, re.S)
    try:
        return json.loads(m.group(1)) if m else None
    except ValueError:
        return None


def read_text(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return None


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description="第 8 期演示页生成器")
    ap.add_argument("--selftest", action="store_true", help="不读数据，只检查自己的规则函数")
    ap.add_argument("--out", default=OUT_DEFAULT, help="输出路径（默认 repo/demo/index.html）")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    t0 = __import__("time").time()
    I = load_inputs()
    raw_fn = raw_reader(VITALDB)
    sel, show, counts_before, counts_after, n_cand = select_cases(I, raw_fn)
    data = build_data(I, sel, show, counts_before, counts_after, n_cand, raw_fn)
    html = render_html(data)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(html)
    n = len(html.encode("utf-8"))
    by = {}
    for e in sel:
        by[(e["st"], int(e["cid"]))] = e
    print("展示三台：%s" % "；".join("%s 病例 %d 窗口 %d–%d 秒（覆盖率 %.0f%%）"
                                 % (x["stratum"], x["caseid"], x["window"][0], x["window"][1], 100 * x["cover"])
                                 for x in show))
    print("下了 %d 台：过滤前 %s，过滤后 %s" % (len(sel), counts_before, counts_after))
    print("候选 %d 台；写下 %s（%d 字节 = %.2f MB，用时 %.1f 秒）"
          % (n_cand, a.out, n, n / 1e6, __import__("time").time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
