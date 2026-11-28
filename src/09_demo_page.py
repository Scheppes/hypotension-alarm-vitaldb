# -*- coding: utf-8 -*-
"""
09_demo_page.py  —  第 5a 期 · 演示页生成器
============================================
读冻结的调参份产出（只读）→ 按任务包 3.4 / 3.5 节的写死规则选三台手术 → 生成单文件网页
`repo/demo/index.html`（样式、脚本、数据全在一个文件里，双击就能开，完全离线）。

它做什么：
  1. 读 phase3_scores_val / phase2_scores_val / phase3_frozen / events / cases_table / splits /
     两张曲线表 / 考试份的两个汇总数字（只取汇总，不碰任何逐行、逐病例、逐事件的考试份文件）；
  2. 按任务包 3.4 节的三类条件各选一台（同类里 SHA-256 最小）；
  3. 按 3.5 节算每台的十分钟回放窗口；
  4. 按 3.7 节拼两个数据块（demo-data 由本脚本写，demo-selfcheck 留空、由页面脚本填）；
  5. 写 index.html。同一份输入跑两遍，输出逐字节相同（不写生成时间、随机数、机器名）。

页面里的警报不是存好的，是页面脚本按 3.3 节规则对内嵌分数现算的；验收脚本用自己的一套实现核对。

用法：
  python src/09_demo_page.py            # 写 demo/index.html
  python src/09_demo_page.py --selftest # 不读任何数据，只检查本脚本自己的规则函数
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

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
SHOW_SECONDS = 110.0
SEGMENTS = [[0, 30, "case", 0], [30, 54, "case", 1], [54, 78, "case", 2],
            [78, 96, "results", None], [96, 104, "limits", None], [104, 110, "end", None]]
REFRACTORY, HORIZON = 600, 300
DUR_MIN, DUR_MAX = 1.0, 6.0
MIN_LEAD, MIN_FALSE = 90, 3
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
                 "missed": "Failure: at least one event missed"}
CAP_TIMES = [("T1", 0, 8), ("T2", 8, 18), ("T3", 18, 30), ("T4", 30, 42), ("T5", 42, 54),
             ("T6", 54, 66), ("T7", 66, 78), ("T8", 78, 96), ("T9", 96, 104), ("T10", 104, 110)]
CAPTIONS = {
    "T1": "During surgery, blood pressure can fall without warning. We built an alarm that reads the last 10 minutes of vital signs "
          "and asks: will mean arterial pressure drop below 65 mmHg in the next 5 minutes?",
    "T2": "Left: the arterial pressure trace. Middle: the model's risk score and its alarm threshold. Right: the alarm ledger for this surgery.",
    "T3": "Case {caseid}: the alarm fired, and blood pressure fell {lead} later \u2014 a true alert. "
          "Whole surgery: {n_true} true alert(s), {n_false} false alarm(s).",
    "T4": "Case {caseid}: the alarm fires. Does hypotension start within 5 minutes?",
    "T5": "No. A false alarm \u2014 the cost side of the ledger. Whole surgery: {n_true} true alert(s), {n_false} false alarm(s). "
          "At 2 false alarms per hour, this {dur_h}-hour surgery is allowed {allow}.",
    "T6": "Case {caseid}: blood pressure is about to fall. Watch the risk score in the 5 minutes before it.",
    "T7": "No alarm fired in time: this event was missed. Whole surgery: {n_det} of {n_ev_case} hypotension events caught, {n_false} false alarm(s).",
    "T8": "Held-out test set, evaluated once. At 0.5 false alarms per hour: {det_half}% of events detected, versus {env_half}% for the "
          "best of three simple comparators. At 2 per hour the gap closes: {det_two}% versus {env_two}%.",
    "T9": "Limits: {n_cases} surgeries and {n_ev} events from one hospital database; {unc}% of test events cannot be caught under our "
          "rules (judgements start at minute 10; look 5 minutes ahead). Not a medical device.",
    "T10": "Independent reimplementation and extension of Yang et al., Br J Anaesth 2025. Data: VitalDB (Lee et al., 2022), CC BY 4.0. "
           "Code and text written with AI assistance; see the README.",
}
A_STMTS = [
    "How cases were chosen: {n_val} validation-split surgeries were screened ({n_cand} lasted 1 to 6 hours). One surgery was picked "
    "from each of three groups by a fixed rule (smallest SHA-256 of the string \"demo5a/2026/{{caseid}}\"): a true alert with no false "
    "alarms ({n_caught} surgeries qualify), three or more false alarms ({n_false_alarm_n}), and at least one missed event ({n_missed_n}). "
    "Successes and failures are both shown.",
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
    return I


def case_dur_h(I, cid):
    return float(I.rows[cid]["dur_h"].iloc[0])


def main_point(I, cid):
    g = I.rows[cid]
    r = sim_fixed(g["t_sec"].to_numpy(np.int64), g["score_gbt"].to_numpy(float),
                  [e[0] for e in I.events_by.get(cid, [])], I.tau[MAIN][MAIN_BUDGET])
    r["max_lead"] = max([d[1] for d in r["detected"]], default=-1)
    return r


# ---------------------------------------------------------------- 选三台（任务包 3.4 / 3.5 节）
def select_cases(I, raw_fn):
    cands = [c for c in I.case_ids if DUR_MIN <= case_dur_h(I, c) <= DUR_MAX]
    info = {c: main_point(I, c) for c in cands}
    counts = {st: sum(1 for c in cands if qualifies(st, info[c])) for st in STRATA}
    taken, sel, alt = set(), [], {}
    for st in STRATA:
        elig = sorted([c for c in cands if c not in taken and qualifies(st, info[c])], key=sel_key)
        if not elig:
            raise ValueError("类别 %s 里没有符合条件的手术" % st)
        sel.append(entry_for(I, st, elig[0], info[elig[0]], raw_fn))
        taken.add(elig[0])
        alt[st] = elig[1] if len(elig) > 1 else None
    return sel, alt, counts, len(cands)


def entry_for(I, st, cid, r, raw_fn):
    sec, _mbp = raw_fn(cid)
    if st == "caught":
        s0, _lead, a = max(r["detected"], key=lambda d: (d[1], -d[0]))
        w = (a + WINDOW_PAD[st][0], s0 + WINDOW_PAD[st][1])
    elif st == "false_alarm":
        f = min(a for a, is_t, _s in r["alarms"] if not is_t)
        w = (f + WINDOW_PAD[st][0], f + WINDOW_PAD[st][1])
    else:
        hit = set(d[0] for d in r["detected"])
        s0 = min(e[0] for e in I.events_by.get(cid, []) if e[0] not in hit)
        w = (s0 + WINDOW_PAD[st][0], s0 + WINDOW_PAD[st][1])
    return {"st": st, "cid": int(cid), "window": clamp_window(w, sec[0], sec[-1]),
            "info": {"n_true": r["n_true"], "n_false": r["n_false"], "n_events": r["n_events"],
                     "n_detected": r["n_detected"], "lead": (r["max_lead"] if st == "caught" else None),
                     "dur_h": case_dur_h(I, cid)}}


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


def build_data(I, sel, counts, n_cand, raw_fn):
    cases = []
    for e in sel:
        cid = e["cid"]
        g, m = I.rows[cid], I.meta.loc[cid]
        sec, mbp = raw_fn(cid)
        c = {"caseid": cid, "subjectid": int(g["subjectid"].iloc[0]), "stratum": e["st"],
             "dur_h": case_dur_h(I, cid), "sec0": int(sec[0]), "sec1": int(sec[-1]),
             "map": [None if np.isnan(v) else float(v) for v in mbp],
             "t": [int(x) for x in g["t_sec"]], "y": [int(x) for x in g["y"]],
             "events": I.events_by.get(cid, []), "window": [int(e["window"][0]), int(e["window"][1])]}
        for k in ("age", "asa"):
            c[k] = _num(m[k])
        c["sex"] = None if pd.isna(m["sex"]) else str(m["sex"])
        c["emop"] = None if pd.isna(m["emop"]) else int(m["emop"])
        c["optype"] = None if pd.isna(m["optype"]) else str(m["optype"])
        c["department"] = None if pd.isna(m["department"]) else str(m["department"])
        for mm in MODELS:
            c["score_" + mm] = [_num(v) for v in g[SCORE_COL[mm]]]
        cases.append(c)
    return {
        "meta": {"builder": "src/09_demo_page.py",
                 "data_version": "phase3-frozen-" + str(I.frozen["frozen_at"]),
                 "split": "val", "seed_tag": SEED_TAG, "show_seconds": SHOW_SECONDS, "segments": SEGMENTS,
                 "n_val_cases": len(I.case_ids), "n_candidates": int(n_cand),
                 "strata_counts": {k: int(counts[k]) for k in STRATA},
                 "test_summary": {"n_cases": int(I.splits["summary"]["test"]["cases"]),
                                  "n_events": int(I.oracle_test["n_events"]),
                                  "unalertable_fraction": float(I.oracle_test["unalertable_fraction"]),
                                  "oracle_detection_rate": float(I.oracle_test["detection_rate"])}},
        "thresholds": {"fixed": {m: {fmt_budget(b): I.tau[m][b] for b in BUDGETS} for m in MODELS}},
        "cases": cases,
        "curve": {"val": curve_rows(I.curve_val), "test": curve_rows(I.curve_test)},
        "columns": list(CURVE_COLS),
    }


# ---------------------------------------------------------------- 页面
def render_html(data):
    data_txt = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True)
    if "</script" in data_txt.lower() or "<" in data_txt:
        raise ValueError("数据块里出现了 < ，按任务包要写成 \\u003c")
    caps = [[cid, t0, t1, CAPTIONS[cid]] for cid, t0, t1 in CAP_TIMES]
    a_js = [s.replace("{{caseid}}", "{caseid}") for s in A_STMTS]
    html = HTML_TEMPLATE
    html = html.replace("__TITLE__", SHOW_TITLE)
    html = html.replace("__MODELS__", json.dumps(MODELS))
    html = html.replace("__BASE3__", json.dumps(BASE3))
    html = html.replace("__BUDGETS__", json.dumps([fmt_budget(b) for b in BUDGETS]))
    html = html.replace("__LEGEND__", json.dumps(LEGEND, ensure_ascii=True, sort_keys=True))
    html = html.replace("__STRATLABEL__", json.dumps(STRATUM_LABEL, ensure_ascii=True, sort_keys=True))
    html = html.replace("__CAPDEF__", json.dumps(caps, ensure_ascii=True))
    html = html.replace("__ASTMTS__", json.dumps(a_js, ensure_ascii=True))
    html = html.replace("__BBULLETS__", json.dumps(B_BULLETS, ensure_ascii=True))
    html = html.replace("__DATA__", data_txt)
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
#limits{position:absolute;left:1176px;top:116px;width:676px;display:none}
#limits-title{font-size:28px;color:#ffd479;margin-bottom:10px}
#limits ul{list-style:none}
#limits li{position:relative;padding-left:28px;font-size:28px;line-height:1.32;color:#c9d6e8;margin-bottom:12px}
#limits li:before{content:"\2013";position:absolute;left:0;top:0;color:#7d90ab}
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

  <div id="caption"></div>
  <div id="title">__TITLE__</div>

  <div id="controls">
    <div class="crow" id="crow1">
      <label for="sel-case">Surgery</label><select id="sel-case"></select>
      <label for="sel-model">Model</label><select id="sel-model"></select>
      <label for="sel-budget">Budget</label><select id="sel-budget"></select>
      <button id="btn-results">Results</button>
      <label for="chk-whole" style="white-space:nowrap"><input type="checkbox" id="chk-whole">Whole surgery</label>
    </div>
    <div class="crow" id="crow2">
      <button id="btn-play">Play</button>
      <input id="slider" type="range" min="0" max="100" value="0" step="1">
      <span id="time-label"></span>
      <button id="btn-speed">1&#215;</button>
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
var COLOR = {gbt_main: "#ff5d5d", lr_map: "#ffb020", rule_map: "#4da3ff", rule_slope: "#35d07f"};
var PROB = {gbt_main: 1, lr_map: 1, rule_map: 0, rule_slope: 0};

function $(id) { return document.getElementById(id); }
function has(o, k) { return Object.prototype.hasOwnProperty.call(o, k); }

/* ---------------- 警报规则（任务包 3.3 节） ---------------- */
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

/* ---------------- 文字里的数字 ---------------- */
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

var VALS = {
  n_val: D.meta.n_val_cases, n_cand: D.meta.n_candidates,
  n_caught: D.meta.strata_counts.caught, n_false_alarm_n: D.meta.strata_counts.false_alarm,
  n_missed_n: D.meta.strata_counts.missed,
  det_half: pct1(rowOf("test", MAIN, 0.5)[12]), env_half: pct1(envOf("test", 0.5)),
  det_two: pct1(rowOf("test", MAIN, 2)[12]), env_two: pct1(envOf("test", 2)),
  n_cases: D.meta.test_summary.n_cases, n_ev: D.meta.test_summary.n_events,
  unc: pct1(D.meta.test_summary.unalertable_fraction)
};

function caseVals(idx) {
  var c = D.cases[idx], r = MAIN2[c.caseid], lead = -1;
  r.detected.forEach(function (d) { if (d.lead > lead) { lead = d.lead; } });
  return {caseid: c.caseid, lead: lead >= 0 ? durText(lead) : "", n_true: r.n_true, n_false: r.n_false,
          n_det: r.n_detected, n_ev_case: r.n_events, dur_h: f1(c.dur_h), allow: f1(2 * c.dur_h)};
}

var CAPS = CAPDEF.map(function (d) {
  var vals = {}, key, idx = -1;
  for (key in VALS) { if (has(VALS, key)) { vals[key] = VALS[key]; } }
  if (d[0] === "T3") { idx = 0; }
  else if (d[0] === "T4" || d[0] === "T5") { idx = 1; }
  else if (d[0] === "T6" || d[0] === "T7") { idx = 2; }
  if (idx >= 0) {
    var cv = caseVals(idx);
    for (key in cv) { if (has(cv, key)) { vals[key] = cv[key]; } }
  }
  return {id: d[0], t0: d[1], t1: d[2], text: fill(d[3], vals)};
});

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

document.getElementById("demo-selfcheck").textContent = JSON.stringify({
  ok: true, show_seconds: D.meta.show_seconds, tallies: TALLIES,
  captions: CAPS.map(function (c) { return {id: c.id, t0: c.t0, t1: c.t1, text: c.text}; })
});

/* ---------------- 静态文字填进页面 ---------------- */
(function () {
  var i;
  for (i = 0; i < 6; i++) { $("a" + (i + 1)).textContent = A_TEXT[i]; }
  for (i = 0; i < 4; i++) { $("b" + (i + 1)).textContent = B_TEXT[i]; $("lim-b" + (i + 1)).textContent = B_TEXT[i]; }
  $("end-a2").textContent = A_TEXT[1];
  $("end-a5").textContent = A_TEXT[4];
  $("end-a6").textContent = A_TEXT[5];
  $("end-cases").textContent = "Surgeries shown: " + D.cases.map(function (c) {
    return c.caseid + " (" + c.stratum.replace("_", " ") + ")";
  }).join("   \u00b7   ");
})();

/* ---------------- 画布 ---------------- */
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
  g.strokeStyle = "#5ce1a5"; g.lineWidth = 2.2; g.beginPath();
  var started = false, lastV = null;
  for (s = i0; s <= i1; s++) {
    v = c.map[s - c.sec0];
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
  $("case-title").textContent = "Case " + c.caseid;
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

/* ---------------- 结果视图 ---------------- */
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

/* ---------------- 视图切换 ---------------- */
function setDisplay(id, on) { $(id).style.display = on ? "block" : "none"; }
function viewCases() {
  setDisplay("panel-left", true); setDisplay("panel-mid", true); setDisplay("panel-right", true);
  setDisplay("results", false); setDisplay("endcard", false);
}
function viewResults(limits) {
  setDisplay("panel-left", false); setDisplay("panel-mid", false); setDisplay("panel-right", false);
  setDisplay("results", true); setDisplay("endcard", false);
  setDisplay("limits", !!limits);
  setDisplay("legend", !limits);
}
function viewEnd() {
  setDisplay("panel-left", false); setDisplay("panel-mid", false); setDisplay("panel-right", false);
  setDisplay("results", false); setDisplay("endcard", true);
}

/* ---------------- 展示模式（时间的纯函数） ---------------- */
function segmentAt(T) {
  var S = D.meta.segments;
  for (var i = 0; i < S.length; i++) { if (T >= S[i][0] && T < S[i][1]) { return S[i]; } }
  return S[S.length - 1];
}
function captionAt(T) {
  for (var i = 0; i < CAPS.length; i++) { if (T >= CAPS[i].t0 && T < CAPS[i].t1) { return CAPS[i].text; } }
  return CAPS[CAPS.length - 1].text;
}
function showFrame(T) {
  var seg = segmentAt(T);
  $("title").style.opacity = String(T < 6 ? 1 : Math.max(0, Math.min(1, (8 - T) / 2)));
  $("caption").textContent = captionAt(T);
  setDisplay("caption", true);
  if (seg[2] === "case") {
    viewCases();
    var c = D.cases[seg[3]], w0 = c.window[0], w1 = c.window[1];
    var x = w0 + (T - seg[0]) / (seg[1] - seg[0]) * (w1 - w0);
    paintCase(c, MAIN, "2", x);
    setLedger(c, MAIN2[c.caseid], x, "2");
  } else if (seg[2] === "results" || seg[2] === "limits") {
    viewResults(seg[2] === "limits");
    $("title").style.opacity = "0";
  } else {
    viewEnd();
    $("title").style.opacity = "0";
  }
}

/* ---------------- 回放模式 ---------------- */
var RE = {ci: 0, model: MAIN, budget: "2", x: 0, playing: false, speed: 1, whole: false, results: false, lastTs: null};

function syncSlider() {
  var c = D.cases[RE.ci], w = c.window;
  var sl = $("slider");
  sl.min = String(w[0]); sl.max = String(w[1]);
  sl.value = String(Math.round(RE.x));
  $("time-label").textContent = "t = " + Math.round(RE.x) + " s  (" + Math.round(RE.x - w[0]) + " / " + Math.round(w[1] - w[0]) + ")";
}
function renderReplay() {
  var c = D.cases[RE.ci];
  if (RE.results) {
    viewResults(false);
    return;
  }
  viewCases();
  var r = paintCase(c, RE.model, RE.budget, RE.x);
  setLedger(c, r, RE.whole ? Infinity : RE.x, RE.budget);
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
  var w = D.cases[RE.ci].window;
  RE.x += dt * RE.speed;
  if (RE.x >= w[1]) { RE.x = w[1]; stopPlay(); }
  renderReplay(); syncSlider();
  if (RE.playing) { window.requestAnimationFrame(stepPlay); }
}
function startPlay() {
  var w = D.cases[RE.ci].window;
  if (RE.x >= w[1]) { RE.x = w[0]; }
  RE.playing = true; RE.lastTs = null;
  $("btn-play").textContent = "Pause";
  window.requestAnimationFrame(stepPlay);
}

function initReplay() {
  var sc = $("sel-case"), sm = $("sel-model"), sb = $("sel-budget"), i;
  for (i = 0; i < D.cases.length; i++) {
    var o = document.createElement("option");
    o.value = String(i);
    o.textContent = "Case " + D.cases[i].caseid + " (" + D.cases[i].stratum.replace("_", " ") + ")";
    sc.appendChild(o);
  }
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
  sm.value = RE.model; sb.value = RE.budget; sc.value = "0";
  RE.x = D.cases[0].window[0];
  sc.addEventListener("change", function () {
    RE.ci = parseInt(sc.value, 10);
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
    $("btn-results").textContent = RE.results ? "Back to replay" : "Results";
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

/* ---------------- 缩放与启动 ---------------- */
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
  }
})();
})();
</script>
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
    chk("时间轴：0 与 29.99 秒在第 1 台；30 秒在第 2 台；96 秒是局限；110 秒是尾卡",
        seg_at(0)[3] == 0 and seg_at(29.99)[3] == 0 and seg_at(30)[3] == 1 and seg_at(96)[2] == "limits" and seg_at(110)[2] == "end")
    chk("十条字幕的时间首尾相接盖满 0 到 110 秒", cap_gaps() == [])
    chk("数据块里没有 NaN 的写法", json.dumps({"a": [None, 1.5]}, allow_nan=False) == '{"a": [null, 1.5]}')
    print("selftest：", "ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


def seg_at(T):
    for s in SEGMENTS:
        if s[0] <= T < s[1]:
            return s
    return SEGMENTS[-1]


def cap_gaps():
    out = []
    spans = [(a, b) for _i, a, b in CAP_TIMES]
    if spans[0][0] != 0:
        out.append("第一句不是从 0 秒开始")
    for (a0, a1), (b0, _b1) in zip(spans, spans[1:]):
        if a1 != b0:
            out.append("%s 到 %s 没接上" % (a1, b0))
    if spans[-1][1] != SHOW_SECONDS:
        out.append("最后一句没到 110 秒")
    return out


def re_full_hex(s):
    return len(s) == 64 and all(c in "0123456789abcdef" for c in s)


# ---------------------------------------------------------------- 入口
def main(argv=None):
    ap = argparse.ArgumentParser(description="第 5a 期演示页生成器")
    ap.add_argument("--selftest", action="store_true", help="不读数据，只检查自己的规则函数")
    ap.add_argument("--out", default=OUT_DEFAULT, help="输出路径（默认 repo/demo/index.html）")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    t0 = __import__("time").time()
    I = load_inputs()
    raw_fn = raw_reader(VITALDB)
    sel, alt, counts, n_cand = select_cases(I, raw_fn)
    data = build_data(I, sel, counts, n_cand, raw_fn)
    html = render_html(data)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(html)
    n = len(html.encode("utf-8"))
    print("三台手术：%s" % "；".join("%s 病例 %d 窗口 %d–%d 秒" % (e["st"], e["cid"], e["window"][0], e["window"][1]) for e in sel))
    print("各类符合条件的台数：%s（候选 %d 台）" % (counts, n_cand))
    print("写下 %s（%d 字节，用时 %.1f 秒）" % (a.out, n, __import__("time").time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
