# -*- coding: utf-8 -*-
"""05 · 警报模拟器（第 2 期 · 任务包 5.1；第 2b 期 V1.1 增加状态型）

V1.1（2026-11-27）改动：`simulate_alarms` 增加 `mode` 参数，支持两种警报逻辑；
固定型的行为一个字节都没变（自检的八种情形原样保留）。

两种警报逻辑：
  fixed（主分析，原规则）：分数不低于阈值就响；响后 600 秒内不再响
        （下一次必须满足「距上一次触发 >= 600 秒」）。
  state（敏感性分析）：触发后进入警报状态，分数仍不低于阈值就保持、不重复响；
        分数低于阈值即解除；解除后至少再过 60 秒才能再触发。
        触发的那一格不做解除判断，解除的那一格不做触发判断。
        分数缺失按「低于阈值」处理：会解除警报，但永远不会触发。

两种逻辑共用的口径：
  - 只在特征表里有的判断时刻上看分数；分数有缺失的时刻不响。
  - 分数**不低于**阈值（>=）就响。
  - 响的时候看之后 300 秒：在 (t, t+300] 内出现低血压事件的起点 → 真警报；否则 → 误报。
  - 一次事件算「被提前抓到」，当且仅当存在一个真警报 t 使 t < 起点 <= t+300。
    状态型下两声真警报的预测窗可能重叠，这时算**最早**那一声的功劳。

为什么固定型的不应期比预测窗长：不然一个事件可能被两声警报同时"抓到"，检出率就会重复计数。
状态型下预测窗会重叠，所以检出按「最早那声」记账、每个事件只算一次。

跑法：
    python src\\05_alarm_sim.py --selftest     # 只用造出来的数据检查这个模拟器对不对
"""
import argparse
import sys

import numpy as np

REFRACTORY_SEC = 600        # 固定型：响过一次之后，600 秒内不重复响
RESET_SEC = 60              # 状态型：警报解除之后，至少再过 60 秒才能再触发
HORIZON_SEC = 300           # 响警之后 300 秒内出现事件起点，才算真警报

MODES = ("fixed", "state")


def _fires_fixed(t, above, refractory_sec):
    """固定型：分数越线的时刻里，按 600 秒不应期挑出真正响的那几声。

    `above` 已经排除了缺失（NaN >= 阈值为 False）。响过的时刻之后直接跳到
    t + 不应期 的第一个判断时刻，等价于逐格跳过，只是快。
    """
    cand = np.flatnonzero(above)
    fires = []
    pos = 0
    while pos < len(cand):
        tk = int(t[cand[pos]])
        fires.append(tk)
        nxt = int(np.searchsorted(t, tk + refractory_sec, side="left"))
        pos = max(int(np.searchsorted(cand, nxt, side="left")), pos + 1)
    return fires


def _fires_state(t, above, reset_sec):
    """状态型：触发—持续—解除。

    按「above 的连续段」推进，每个 True 段至多响一声：
      - 段的起点若已满足「距上一次解除 >= reset_sec」，就在段里第一个满足的格点触发；
      - 段结束后的第一个格点（分数低于阈值或缺失）就是解除时刻。
    这与逐格扫描完全等价（自检与随机对拍都验过），只是把没有变化的格子整段跳过。
    """
    idx = np.flatnonzero(above)
    if len(idx) == 0:
        return []
    n = len(t)
    brk = np.flatnonzero(np.diff(idx) > 1)
    run_lo = np.concatenate(([idx[0]], idx[brk + 1]))
    run_hi = np.concatenate((idx[brk], [idx[-1]]))
    fires = []
    released = None                      # 上一次解除的时刻；None = 从没解除过
    for a, b in zip(run_lo.tolist(), run_hi.tolist()):
        if released is None:
            k = a
        else:
            k = int(np.searchsorted(t, released + reset_sec, side="left"))
            if k < a:
                k = a
        if k <= b:                       # 这一段里有一个格点满足复位条件 → 触发
            fires.append(int(t[k]))
            if b + 1 >= n:               # 之后再也没有格点 → 不会解除
                break
            released = int(t[b + 1])     # 段的下一格分数低于阈值 → 解除
    return fires


def simulate_alarms(t_sec, score, event_starts, threshold,
                    refractory_sec=REFRACTORY_SEC, horizon_sec=HORIZON_SEC,
                    mode="fixed"):
    """一台手术、一个阈值、一种警报逻辑下的模拟。

    参数
    ----
    t_sec         : 这台手术全部判断时刻（秒），升序
    score         : 与 t_sec 一一对应的分数；NaN 表示这一刻没有分数（不响）
    event_starts  : 这台手术全部低血压事件的起点（秒），会先排序
    threshold     : 阈值；分数 >= 阈值就响
    mode          : "fixed"（600 秒不应期）或 "state"（触发—持续—解除）

    返回 dict
    ---------
    n_alarms / n_true / n_false : 警报总数、真警报数、误报数
    n_events / n_detected       : 这台手术的事件总数、被提前抓到的事件数
    detected                    : 每个被抓到的事件一条
                                  {event_start_sec, alarm_t_sec, lead_sec}
    true_alarm_times            : 全部真警报的时刻（升序）
    alarm_times                 : 全部响过的时刻（真＋假，升序；自检对拍用）
    """
    if mode not in MODES:
        raise ValueError("mode 只能是 %s，收到 %r" % (MODES, mode))

    t = np.asarray(t_sec, dtype=np.int64)
    s = np.asarray(score, dtype=float)
    starts = np.sort(np.asarray(event_starts, dtype=np.int64))
    above = s >= threshold                   # NaN >= 阈值 为 False，缺失天然不会响

    fires = _fires_fixed(t, above, refractory_sec) if mode == "fixed" \
        else _fires_state(t, above, reset_sec=RESET_SEC)

    if fires:
        fa = np.asarray(fires, dtype=np.int64)
        # 真警报：之后 300 秒内有事件起点
        n_after_lo = np.searchsorted(starts, fa, side="right")
        n_after_hi = np.searchsorted(starts, fa + horizon_sec, side="right")
        is_true = n_after_hi > n_after_lo
        true_alarms = fa[is_true]
        n_true = int(len(true_alarms))
        n_false = int(len(fa) - n_true)
    else:
        true_alarms = np.empty(0, dtype=np.int64)
        n_true = n_false = 0

    detected = []
    if n_true and len(starts):
        # 最早那声覆盖它的真警报：ta 落在 [起点 − 300, 起点) 里的第一个
        pos = np.searchsorted(true_alarms, starts - horizon_sec, side="left")
        inside = pos < n_true
        pos_c = np.clip(pos, 0, max(n_true - 1, 0))
        valid = inside & (true_alarms[pos_c] < starts)
        for s0, k in zip(starts[valid].tolist(), pos_c[valid].tolist()):
            a0 = int(true_alarms[k])
            detected.append({"event_start_sec": int(s0), "alarm_t_sec": a0,
                             "lead_sec": int(s0 - a0)})

    return {"n_alarms": n_true + n_false, "n_true": n_true, "n_false": int(n_false),
            "n_events": int(len(starts)), "n_detected": len(detected),
            "detected": detected, "true_alarm_times": [int(x) for x in true_alarms],
            "alarm_times": [int(x) for x in fires]}


# ================================================================ 自检
def selftest():
    """固定型八种情形（原样保留）+ 状态型五种情形（第 2b 期任务包 4A）。"""
    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        print("  %-78s %s%s" % (name, "PASS" if cond else "FAIL", ("  " + extra) if not cond else ""))
        ok = ok and bool(cond)

    t = np.arange(600, 1501, 30, dtype=np.int64)      # 600, 630, …, 1500，共 31 个时刻
    ones = np.ones(len(t))
    at = lambda times: np.isin(t, times).astype(float)  # 只在指定时刻越线

    print("  固定型（主分析，规则不变）：")
    # 1. 一声真警报之后 10 分钟内不再响
    r = simulate_alarms(t, at([900, 1170]), [1020], 0.5, mode="fixed")
    chk("1  900 秒真警报（提前 120 秒）；1170 在 600 秒不应期内 → 只响 1 声",
        r["n_alarms"] == 1 and r["n_true"] == 1 and r["n_false"] == 0
        and r["detected"] == [{"event_start_sec": 1020, "alarm_t_sec": 900, "lead_sec": 120}], str(r))

    # 2. 一开始就误报，后面不应期内的事件被漏掉
    r = simulate_alarms(t, ones, [1020], 0.5, mode="fixed")
    chk("2  600 秒误报；不应期内的 1020 被漏掉；1200 恰好满 600 秒再响（仍误报）→ 2 声误报、0 检出",
        r["n_alarms"] == 2 and r["n_true"] == 0 and r["n_false"] == 2 and r["n_detected"] == 0, str(r))

    # 3. 响后恰好满 600 秒的那一刻允许再响
    r = simulate_alarms(t, at([600, 1200]), [1320], 0.5, mode="fixed")
    chk("3  600 误报；1200 − 600 = 600 恰好满不应期 → 1200 再响，抓到 1320（提前 120 秒）",
        r["n_true"] == 1 and r["n_false"] == 1
        and r["detected"] == [{"event_start_sec": 1320, "alarm_t_sec": 1200, "lead_sec": 120}], str(r))

    # 4. 一声警报抓到预测窗内的两个事件
    r = simulate_alarms(t, at([900]), [1020, 1190], 0.5, mode="fixed")
    chk("4  900 一声警报，窗内两个事件（1020、1190）都被抓到，提前 120 / 290 秒",
        r["n_true"] == 1 and r["n_alarms"] == 1 and r["n_detected"] == 2
        and sorted(d["lead_sec"] for d in r["detected"]) == [120, 290], str(r))

    # 5. 右端点算抓到；右端点之外 1 秒算误报
    r = simulate_alarms(t, at([900]), [1200], 0.5, mode="fixed")
    chk("5a 事件正好在窗的右端点 1200 → 算抓到，提前 300 秒",
        r["n_true"] == 1 and r["detected"] == [{"event_start_sec": 1200, "alarm_t_sec": 900, "lead_sec": 300}],
        str(r))
    r = simulate_alarms(t, at([900]), [1201], 0.5, mode="fixed")
    chk("5b 事件在右端点之外 1 秒（1201）→ 这声警报算误报，事件被漏掉",
        r["n_true"] == 0 and r["n_false"] == 1 and r["n_detected"] == 0, str(r))
    r = simulate_alarms(t, at([900]), [901], 0.5, mode="fixed")
    chk("5c 事件在响警之后 1 秒（901）→ 真警报，提前 1 秒",
        r["n_true"] == 1 and r["detected"][0]["lead_sec"] == 1, str(r))

    # 6. 分数恰好等于阈值 → 响
    r = simulate_alarms(t, at([900]) * 0.5, [], 0.5, mode="fixed")
    chk("6  分数 0.5 与阈值 0.5 相等 → 响；阈值 0.5000001 → 不响",
        r["n_alarms"] == 1 and simulate_alarms(t, at([900]) * 0.5, [], 0.5000001, mode="fixed")["n_alarms"] == 0,
        str(r))

    # 7. 分数缺失 → 不响
    s = np.full(len(t), np.nan)
    s[10] = 1.0
    r = simulate_alarms(t, s, [], 0.5, mode="fixed")
    chk("7  只有 1 个时刻有分数（1.0），其余全缺失 → 只响 1 声", r["n_alarms"] == 1, str(r))
    r = simulate_alarms(t, np.full(len(t), np.nan), [], -1e9, mode="fixed")
    chk("7b 全缺失、阈值低到 −1e9 也不响（缺失不参与比较）", r["n_alarms"] == 0, str(r))

    # 8. 没有事件也没有越线 → 全是 0
    r = simulate_alarms(t, np.zeros(len(t)), [], 0.5, mode="fixed")
    chk("8  没有事件、没有越线 → 六个计数全是 0",
        (r["n_alarms"], r["n_true"], r["n_false"], r["n_events"], r["n_detected"]) == (0, 0, 0, 0, 0)
        and r["detected"] == [], str(r))

    # 附加：一个警报可以抓到多个事件，但每个事件只算一次、且只算给一个警报
    r = simulate_alarms(t, np.ones(len(t)), [700, 800, 900, 1400], 0.5, mode="fixed")
    chk("9  一串相邻事件：4 个事件被抓到，只用了 2 声真警报，且每条记录的警报都严格早于事件",
        r["n_true"] == 2 and r["n_detected"] == 4
        and len({d["alarm_t_sec"] for d in r["detected"]}) <= r["n_true"]
        and all(d["alarm_t_sec"] < d["event_start_sec"] <= d["alarm_t_sec"] + 300 for d in r["detected"]),
        str(r))

    print("")
    print("  状态型（敏感性分析，触发—持续—解除）：")

    # S1. 触发后分数一直高：只响一声，不重复
    s = np.zeros(len(t)); s[10:] = 1.0                  # 900 起一直高
    r = simulate_alarms(t, s, [1020], 0.5, mode="state")
    chk("S1 900 触发、窗内有 1020 → 真警报（提前 120）；之后分数一直高 → 只响 1 声、不重复",
        r["n_alarms"] == 1 and r["n_true"] == 1
        and r["detected"] == [{"event_start_sec": 1020, "alarm_t_sec": 900, "lead_sec": 120}], str(r))

    # S2. 回落即解除；解除后 30 秒不能触发、60 秒能触发
    r = simulate_alarms(t, at([900, 960]), [], 0.5, mode="state")
    chk("S2a 900 触发→930 回落解除；960 距解除只有 30 秒 → 不能再触发（只 1 声）",
        r["n_alarms"] == 1 and r["n_true"] == 0 and r["n_false"] == 1, str(r))
    r = simulate_alarms(t, at([900, 960, 990]), [], 0.5, mode="state")
    chk("S2b 同上，但 990 距解除恰好 60 秒 → 能再触发（共 2 声误报）",
        r["n_alarms"] == 2 and r["n_false"] == 2, str(r))

    # S3. 一声误报之后分数回落再升高，能再触发并抓到后面的事件
    r = simulate_alarms(t, at([900, 960, 990]), [1250], 0.5, mode="state")
    chk("S3 900 误报（窗 (900,1200] 内没有事件）→ 930 解除 → 990 再触发，抓到 1250（提前 260）",
        r["n_true"] == 1 and r["n_false"] == 1
        and r["detected"] == [{"event_start_sec": 1250, "alarm_t_sec": 990, "lead_sec": 260}], str(r))

    # S4. 一个事件同时落在两声真警报的预测窗内：只算一次，记最早那声
    r = simulate_alarms(t, at([900, 960, 990, 1020]), [1100], 0.5, mode="state")
    chk("S4 900 与 990 都真（1100 同时落在两个窗内）→ 只算 1 次检出，提前量记 900 那声的 200 秒",
        r["n_true"] == 2 and r["n_detected"] == 1
        and r["detected"] == [{"event_start_sec": 1100, "alarm_t_sec": 900, "lead_sec": 200}], str(r))

    # S5. 分数缺失：会解除警报，不会触发
    s = at([900, 990]); s[11] = np.nan                  # 930 缺失
    r = simulate_alarms(t, s, [], 0.5, mode="state")
    chk("S5a 900 触发；930 分数缺失按「低于阈值」处理 → 解除；990 距解除 60 秒 → 再触发（2 声误报）",
        r["n_alarms"] == 2 and r["n_true"] == 0 and r["n_false"] == 2, str(r))
    r = simulate_alarms(t, np.full(len(t), np.nan), [], -1e9, mode="state")
    chk("S5b 全缺失、阈值低到 −1e9 → 一声都不响（缺失永远不会触发）", r["n_alarms"] == 0, str(r))

    # S6. 没有事件也没有越线 → 全是 0
    r = simulate_alarms(t, np.zeros(len(t)), [], 0.5, mode="state")
    chk("S6 没有事件、没有越线 → 六个计数全是 0",
        (r["n_alarms"], r["n_true"], r["n_false"], r["n_events"], r["n_detected"]) == (0, 0, 0, 0, 0), str(r))

    print("")
    print("自检：", "ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="用造出来的数据检查模拟器")
    a = ap.parse_args()
    if not a.selftest:
        ap.print_help()
        return 0
    return selftest()


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            if not s.isatty() and (s.encoding or "").lower().replace("-", "") != "utf8":
                s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    sys.exit(main())
