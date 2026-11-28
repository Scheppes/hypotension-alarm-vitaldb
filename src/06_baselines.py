# -*- coding: utf-8 -*-
"""06 · 三个对照选手、按预算定线、敏感性分析与理论上界（第 2 期 · 第 2b 期 V1.1 修订）

V1.1（2026-11-27）相对 V1.0 的改动：
  - 定线规则：「满足预算的最低阈值」→「预算内抓到的事件最多」（并列取误报少、再并列取阈值高）；
  - 预算集合：1、2、4、6、8、12 → 0.25、0.5、1、2、4、6（固定不应期下「全部触发」也只有约 5.2 次/小时）；
  - 阈值从二分搜索改成整条扫描轨迹（401 个分位点），每个扫描点一行写进 phase2_sweep_val.parquet；
  - 新增状态型警报逻辑（触发—持续—解除）作为敏感性分析，与固定型并列报出；
  - 新增理论上界（固定不应期下、零误报、能预知事件时最多能抓到多少，动态规划精确求解）；
  - 删掉 --diagnose-b5 与旧的 phase2_thresholds.csv / phase2_b5_diagnosis.json。
  - 「拟合逻辑回归、输出分数表」那部分没有动：分数表、系数表、模型文件只在内容变了时才重写。

三个选手（第 2 期任务包 5.4，不变）：
  rule_map    血压规则：分数 = −MAP_w60_mean（最近 1 分钟平均动脉压越低，分数越高）
  rule_slope  趋势规则：分数 = −MAP_w300_slope（最近 5 分钟降得越快，分数越高）
  lr_map      仅血压的逻辑回归：21 个「过去 10 分钟 MAP 的统计量」→ 是正例的概率
  （no_alarm 是「不报警」的下限，不是选手；「现状」点 rule_map 阈值 −65 也不算预算扫描。）

纪律（任务包第 8 节）：
  - 读特征表之后第一件事就是把考试份拿掉，此后所有统计只涉及练习份与调参份；
  - 不训练第 3 期的主模型；不做置信区间；不读考试份。

跑法（在仓库根目录）：python src\\06_baselines.py
产出：results/ 下五张表 + 四张图 + 理论上界；models/lr_map.joblib；reports/phase2_checks.json
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

BUDGETS = [0.25, 0.5, 1, 2, 4, 6]          # 第 2b 期：固定型下「全部触发」也只有约 5.2 次误报/小时
MODES = ["fixed", "state"]                  # 主分析：固定 600 秒不应期；对照：状态型
MODELS = ["rule_map", "rule_slope", "lr_map"]
SCORE_COLS = {"rule_map": "score_rule_map", "rule_slope": "score_rule_slope", "lr_map": "score_lr_map"}
N_QUANTILES = 401                           # 阈值扫描：分数的 401 个分位点（任务包 3.4，不许减点）
CURRENT_PRACTICE_THRESHOLD = -65.0          # rule_map 的分数 = −MAP_w60_mean，−65 就是「1 分钟均值 65」
CURRENT_PRACTICE_MODEL = "rule_map_threshold65"

METRIC_COLS = ["false_alarms_per_hour", "n_alarms", "n_true", "n_false", "ppv", "true_per_100_alarms",
               "n_events", "n_detected", "detection_rate", "median_lead_min", "mean_lead_min",
               "lead_per_event_min", "missed_fraction"]

# 「仅血压」特征集：全部是过去 10 分钟内 MAP 的统计量（任务包 5.4 逐字给出）
LR_COLS = ["MAP_w60_mean", "MAP_w60_min", "MAP_w60_std", "MAP_w60_slope",
           "MAP_w180_mean", "MAP_w180_min", "MAP_w180_std", "MAP_w180_slope",
           "MAP_w300_mean", "MAP_w300_min", "MAP_w300_std", "MAP_w300_slope",
           "MAP_w600_mean", "MAP_w600_min", "MAP_w600_std", "MAP_w600_slope",
           "MAP_w600_max", "MAP_cv_w600", "MAP_drop_from_w600",
           "MAP_below70_sec_w600", "MAP_below75_sec_w600"]

CHECKS = []


def load_alarm_sim():
    """按文件路径加载 05_alarm_sim.py（文件名以数字开头，不能直接 import）。"""
    p = Path(__file__).with_name("05_alarm_sim.py")
    spec = importlib.util.spec_from_file_location("alarm_sim05", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SIM = load_alarm_sim()


def check(code, name, ok, detail):
    CHECKS.append({"check": code, "name": name, "passed": bool(ok), "detail": detail})
    print("  [%s] %-5s %s" % ("PASS" if ok else "FAIL", code, name))
    print("         " + json.dumps(detail, ensure_ascii=False, default=str)[:900])
    return bool(ok)


# ================================================================ 数据
def load_splits():
    with open(C.SPLITS_JSON, encoding="utf-8") as fh:
        return json.load(fh)


def load_scores(splits):
    """读特征表 → 立刻拿掉考试份 → 算三个选手在调参份上的分数。"""
    cols = list(dict.fromkeys(["caseid", "subjectid", "t_sec", "split", "y",
                               "MAP_w60_mean", "MAP_w300_slope"] + LR_COLS))
    feat = pd.read_parquet(C.FEATURES_PARQUET, columns=cols)
    feat = feat[feat["split"] != "test"]                    # ← 第一件事：考试份到此为止
    print("  特征表（不含考试份）：%s 行" % format(len(feat), ","))

    tr = feat[feat["split"] == "train"]
    va = feat[feat["split"] == "val"].sort_values(["caseid", "t_sec"]).reset_index(drop=True)
    print("  练习份 %s 行；调参份 %s 行（%d 台手术）"
          % (format(len(tr), ","), format(len(va), ","), va["caseid"].nunique()))

    # 两个规则选手：分数就是定义里那两列的相反数
    score_map = -va["MAP_w60_mean"].to_numpy(dtype=float)
    score_slope = -va["MAP_w300_slope"].to_numpy(dtype=float)

    # 仅血压的逻辑回归：中位数填补 → 标准化 → lr；全部统计量只在练习份上 fit
    med = tr[LR_COLS].median()
    x_tr = tr[LR_COLS].fillna(med).to_numpy(dtype=float)
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    z_tr = (x_tr - mu) / sd
    z_va = (va[LR_COLS].fillna(med).to_numpy(dtype=float) - mu) / sd

    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
    clf.fit(z_tr, tr["y"].to_numpy(dtype=int))
    p_va = clf.predict_proba(z_va)[:, 1]
    print("  逻辑回归：练习份 %s 行 × %d 列；调参份概率 %d 个（%.4f–%.4f）"
          % (format(len(tr), ","), len(LR_COLS), len(p_va), float(p_va.min()), float(p_va.max())))

    va["score_rule_map"] = score_map
    va["score_rule_slope"] = score_slope
    va["score_lr_map"] = p_va
    return va, {"clf": clf, "median": med.to_numpy(dtype=float), "mean": mu, "std": sd,
                "columns": LR_COLS, "train_rows": int(len(tr))}, tr


def check_lr_independent(tr, va, saved_scores):
    """用 sklearn 的 Pipeline（中位数填补 + 标准化 + 逻辑回归）另做一遍，和存下来的分数比。

    这是一条与主流程不同的代码路径（库函数 vs 手写预处理），数学上等价。两条路径一致，
    就说明主流程里的预处理没有偷用调参份或考试份来 fit。
    """
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    pipe = Pipeline([("fill", SimpleImputer(strategy="median")),
                     ("std", StandardScaler()),
                     ("lr", LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs"))])
    pipe.fit(tr[LR_COLS].to_numpy(dtype=float), tr["y"].to_numpy(dtype=int))
    p = pipe.predict_proba(va[LR_COLS].to_numpy(dtype=float))[:, 1]
    return float(np.max(np.abs(p - np.asarray(saved_scores, dtype=float))))


def hours_of_val(splits, va):
    """误报/小时的分母：调参份全部病例的监测小时之和（event_summary.csv 的 dur_h）。"""
    evsum = pd.read_csv(C.EVENT_SUMMARY_CSV)
    case_subj = va.drop_duplicates("caseid").set_index("caseid")["subjectid"].astype(int)
    evsum["subjectid"] = evsum["caseid"].map(case_subj)
    val_subj = set(int(s) for s in splits["val"])
    val_cases = evsum.loc[evsum["subjectid"].isin(val_subj), "caseid"]
    hours = float(evsum.loc[evsum["caseid"].isin(set(val_cases.astype(int))), "dur_h"].sum())
    n_cases = int(len(set(val_cases.astype(int))))
    return hours, n_cases, evsum


def build_groups(va, ev):
    """每台手术一组：(caseid, t, score, starts)。缺失分数记 −inf，天然不响、也不进扫描点。"""
    starts_by = {int(cid): np.sort(g["start_sec"].to_numpy(dtype=np.int64))
                 for cid, g in ev.groupby("caseid")}
    groups = {}
    for m, col in SCORE_COLS.items():
        gs = []
        for cid, g in va.groupby("caseid", sort=True):
            s = g[col].to_numpy(dtype=float)
            gs.append({"caseid": int(cid),
                       "t": g["t_sec"].to_numpy(dtype=np.int64),
                       "score": np.where(np.isnan(s), -np.inf, s),
                       "starts": starts_by.get(int(cid), np.empty(0, dtype=np.int64))})
        groups[m] = gs
    return groups


# ================================================================ 汇总、扫描与定线
def summarize(results, hours_total):
    """把逐病例结果汇总成任务包 3.5 要的那些数（第 2 期全部指标 + lead_per_event_min）。"""
    n_alarms = sum(r["n_alarms"] for r in results)
    n_true = sum(r["n_true"] for r in results)
    n_false = sum(r["n_false"] for r in results)
    n_events = sum(r["n_events"] for r in results)
    n_det = sum(r["n_detected"] for r in results)
    leads = np.array([d["lead_sec"] for r in results for d in r["detected"]], dtype=float)
    return {
        "n_alarms": int(n_alarms), "n_true": int(n_true), "n_false": int(n_false),
        "false_alarms_per_hour": float(n_false / hours_total) if hours_total else float("nan"),
        "ppv": float(n_true / n_alarms) if n_alarms else float("nan"),
        "true_per_100_alarms": float(100.0 * n_true / n_alarms) if n_alarms else float("nan"),
        "n_events": int(n_events), "n_detected": int(n_det),
        "detection_rate": float(n_det / n_events) if n_events else float("nan"),
        "median_lead_min": float(np.median(leads) / 60.0) if len(leads) else float("nan"),
        "mean_lead_min": float(np.mean(leads) / 60.0) if len(leads) else float("nan"),
        "lead_per_event_min": float(leads.sum() / 60.0 / n_events) if n_events else float("nan"),
        "missed_fraction": float(1.0 - n_det / n_events) if n_events else float("nan"),
    }


def run_all(groups, tau, mode):
    out = []
    for g in groups:
        r = SIM.simulate_alarms(g["t"], g["score"], g["starts"], tau, mode=mode)
        r["caseid"] = g["caseid"]
        out.append(r)
    return out


def scan_points(groups):
    """任务包 3.4 的扫描点：分数的 401 个分位点 ∪ {最小分数 − 1.0}（＝全部触发）。"""
    finite = np.concatenate([g["score"][np.isfinite(g["score"])] for g in groups])
    q = np.quantile(finite, np.linspace(0.0, 1.0, N_QUANTILES))
    taus = np.unique(np.concatenate([q, [float(finite.min() - 1.0)]]))
    return taus, finite


def sweep(groups, hours, mode, tag=""):
    """把整条阈值扫描轨迹跑一遍，返回 (扫描点数组, 每个扫描点的汇总, 每点耗时)。"""
    taus, finite = scan_points(groups)
    rows, secs = [], []
    t0 = time.time()
    for k, tau in enumerate(taus.tolist()):
        t1 = time.time()
        rows.append(summarize(run_all(groups, tau, mode), hours))
        secs.append(time.time() - t1)
        if (k + 1) % 100 == 0:
            print("      %s 已扫 %d/%d 点（%.0f 秒）" % (tag, k + 1, len(taus), time.time() - t0), flush=True)
    return taus, rows, secs, finite


def pick_budget(taus, rows, budget):
    """任务包 3.4 的预算点：误报/小时 ≤ 预算的扫描点里，抓到的事件最多；
    并列时误报最少；再并列时阈值最高。返回 (阈值, 汇总)，没有满足的点则 (None, None)。"""
    best_key, best = None, (None, None)
    for tau, s in zip(taus.tolist(), rows):
        if s["false_alarms_per_hour"] <= budget + 1e-9:
            key = (s["n_detected"], -s["n_false"], float(tau))
            if best_key is None or key > best_key:
                best_key, best = key, (float(tau), s)
    return best


# ================================================================ 理论上界（固定不应期）
def oracle_fixed_case(T, S, refractory_sec=None, horizon_sec=None):
    """一台手术、固定不应期规则下，零误报且能预知事件时最多能抓到多少（动态规划精确解）。

    T = 判断时刻（升序）；S = 事件起点（升序）。
    cov[i] = S 落在 (T[i], T[i]+300] 内的个数；nxt[i] = 最小的 j 使 T[j] ≥ T[i]+600（没有则为 n）。
    f[n] = 0；f[i] = max(f[i+1], cov[i] + f[nxt[i]])，后一项只在 cov[i] ≥ 1 时可选。
    相邻两声警报间隔 ≥ 600 > 300，覆盖窗互不重叠，所以检出数可以直接相加。
    回溯（平局时选「在这一刻响」）：i = 0 起，若 cov[i] ≥ 1 且 cov[i] + f[nxt[i]] ≥ f[i+1]，
    就在 T[i] 响、跳到 nxt[i]；否则 i 加 1。
    """
    ref = SIM.REFRACTORY_SEC if refractory_sec is None else refractory_sec
    hor = SIM.HORIZON_SEC if horizon_sec is None else horizon_sec
    T = np.asarray(T, dtype=np.int64)
    S = np.sort(np.asarray(S, dtype=np.int64))
    n = len(T)
    if n == 0:
        return {"n_alarms": 0, "n_detected": 0, "n_events": int(len(S)),
                "alarm_times": [], "event_starts": [], "leads": []}
    lo = np.searchsorted(S, T, side="right")
    hi = np.searchsorted(S, T + hor, side="right")
    cov = (hi - lo).astype(np.int64)
    nxt = np.searchsorted(T, T + ref, side="left").astype(np.int64)
    f = np.zeros(n + 1, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        best = f[i + 1]
        if cov[i] >= 1:
            cand = cov[i] + f[nxt[i]]
            if cand > best:
                best = cand
        f[i] = best

    alarms, det_starts, leads = [], [], []
    i = 0
    while i < n:
        if cov[i] >= 1 and cov[i] + f[nxt[i]] >= f[i + 1]:
            alarms.append(int(T[i]))
            for s0 in S[lo[i]:hi[i]].tolist():
                det_starts.append(int(s0))
                leads.append(int(s0) - int(T[i]))
            i = int(nxt[i])
        else:
            i += 1
    return {"n_alarms": len(alarms), "n_detected": len(det_starts), "n_events": int(len(S)),
            "alarm_times": alarms, "event_starts": det_starts, "leads": leads}


def build_oracle(groups, hours):
    """逐病例做动态规划，汇总成任务包 3.6 要报的那几个数。"""
    per_case, all_leads = [], []
    for g in groups:
        r = oracle_fixed_case(g["t"], g["starts"])
        per_case.append({"caseid": g["caseid"], "n_events": r["n_events"],
                         "n_alarms": r["n_alarms"], "n_detected": r["n_detected"]})
        all_leads.extend(r["leads"])
    n_events = int(sum(r["n_events"] for r in per_case))
    n_det = int(sum(r["n_detected"] for r in per_case))
    n_al = int(sum(r["n_alarms"] for r in per_case))
    leads = np.asarray(all_leads, dtype=float)
    summary = {
        "n_events": n_events,
        "n_detected": n_det,
        "detection_rate": float(n_det / n_events) if n_events else float("nan"),
        "n_alarms": n_al,
        "alarms_per_hour": float(n_al / hours) if hours else float("nan"),
        "n_unalertable": int(n_events - n_det),
        "unalertable_fraction": float(1.0 - n_det / n_events) if n_events else float("nan"),
        "median_lead_min": float(np.median(leads) / 60.0) if len(leads) else float("nan"),
        "monitoring_hours": float(hours),
    }
    return summary, pd.DataFrame(per_case)


# ================================================================ 写文件（内容没变就不动它）
def _commit(tmp: Path, path: Path) -> bool:
    """临时文件与目标逐字节相同就不替换（返回 False），否则替换（返回 True）。"""
    if path.exists() and path.read_bytes() == tmp.read_bytes():
        tmp.unlink()
        return False
    tmp.replace(path)
    return True


def write_parquet_if_changed(df, path):
    path = Path(path)
    tmp = path.with_name(path.stem + ".__tmp__.parquet")
    df.to_parquet(tmp, index=False)
    return _commit(tmp, path)


def write_csv_if_changed(df, path):
    path = Path(path)
    tmp = path.with_name(path.stem + ".__tmp__.csv")
    df.to_csv(tmp, index=False)
    return _commit(tmp, path)


def write_json_if_changed(obj, path):
    path = Path(path)
    tmp = path.with_name(path.stem + ".__tmp__.json")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return _commit(tmp, path)


# ================================================================ 出图
STYLE = {
    "rule_map": ("#c0392b", "BP rule (score = −MAP 1-min mean)"),
    "rule_slope": ("#2c7fb8", "Trend rule (score = −MAP 5-min slope)"),
    "lr_map": ("#27ae60", "Logistic regression (MAP only)"),
}
# 预算数字标签的摆放方向：三个选手各偏一个方向，免得预算 0.25/0.5 挤在原点上互相压住
LABEL_OFFSET = {"rule_map": (8, -12), "rule_slope": (9, 6), "lr_map": (-36, 1)}
POLICY_NOTE = {
    "fixed": "fixed 600-s refractory policy (main analysis)",
    "state": "state-based policy: trigger → hold → release, 60-s reset (sensitivity analysis)",
}


def fmt_budget(b):
    return ("%g" % float(b))


def plot_curve(mode, sw, cv, out_png, metric, ylabel, oracle_rate=None):
    """一张图：每个选手的完整扫描轨迹（细线）+ 六个预算点（圆点加数字）+ 现状 + 不报警。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.2, 5.6), dpi=170)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.855, bottom=0.215)
    d_mode = sw[sw["mode"] == mode]
    c_mode = cv[(cv["mode"] == mode) & (cv["budget"] > 0)]

    for m in MODELS:
        color, label = STYLE[m]
        d = d_mode[d_mode["model"] == m][["false_alarms_per_hour", metric]].dropna()
        d = d.sort_values("false_alarms_per_hour")
        # 状态型的扫描轨迹点密得多，线画得更淡，不然会糊成一片
        ax.plot(d["false_alarms_per_hour"], d[metric], color=color, linewidth=0.6,
                alpha=0.35 if mode == "fixed" else 0.18,
                label=label, zorder=2, solid_capstyle="round")
        # 预算点：同一个阈值被多个预算选中时，标签合并成 "4/6"
        c = c_mode[c_mode["model"] == m].sort_values("budget")
        by_thr = {}
        for _, r in c.iterrows():
            by_thr.setdefault(round(float(r["threshold"]), 10), []).append(r)
        for _, rs in by_thr.items():
            x = float(rs[0]["false_alarms_per_hour"])
            y = float(rs[0][metric])
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            ax.scatter([x], [y], s=62, color=color, edgecolor="white", linewidth=1.1, zorder=6)
            ax.annotate("/".join(fmt_budget(r["budget"]) for r in rs), (x, y),
                        textcoords="offset points", xytext=LABEL_OFFSET[m], fontsize=7.6,
                        color=color, zorder=7,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.72))

    if oracle_rate is not None and np.isfinite(oracle_rate):
        ax.axhline(oracle_rate, color="#333333", linestyle=(0, (5, 3)), linewidth=1.2, zorder=3,
                   label="Theoretical upper bound (oracle, zero false alarms): %.1f%%" % (100 * oracle_rate))

    # 现状点（黑色五角星）
    cp = cv[(cv["mode"] == mode) & (cv["model"] == CURRENT_PRACTICE_MODEL)].iloc[0]
    if np.isfinite(float(cp[metric])):
        ax.scatter([cp["false_alarms_per_hour"]], [cp[metric]], s=190, marker="*",
                   color="#111111", edgecolor="white", linewidth=0.8, zorder=8,
                   label="Current practice: alarm at MAP < 65")
        ax.annotate("Current practice: MAP < 65",
                    (cp["false_alarms_per_hour"], cp[metric]), textcoords="axes fraction",
                    xytext=(0.335, 0.155), fontsize=8.2, color="#111111", zorder=8,
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.75),
                    arrowprops=dict(arrowstyle="-", color="#777777", linewidth=0.7,
                                    shrinkA=2, shrinkB=7))

    # 不报警 = 原点
    ax.scatter([0], [0], s=55, marker="o", facecolor="white", edgecolor="#555555", zorder=5,
               label="No alarm")
    ax.annotate("No alarm", (0, 0), textcoords="offset points", xytext=(10, -3), fontsize=8.2,
                color="#555555")

    ax.set_xlabel("False alarms per hour", fontsize=10.5)
    ax.set_ylabel(ylabel, fontsize=10.5)
    kind = "Cost" if metric == "median_lead_min" else "Detection"
    ax.set_title("%s curve on the validation split (preview; test split untouched)\n%s"
                 % (kind, POLICY_NOTE[mode]), fontsize=9.4, pad=9)
    ax.grid(alpha=0.28, linewidth=0.7)
    ax.set_xlim(left=-0.3, right=6.1)
    ax.set_ylim(bottom=-0.03 if metric == "detection_rate" else -0.15)
    ax.legend(fontsize=7.8, loc="lower right", framealpha=0.93)
    fig.text(0.5, 0.012,
             "Thin lines: the whole threshold sweep (401 quantile points plus the all-alarm point), "
             "point by point as the threshold slides.\n"
             "Circles: the six budget points; the number is the false-alarm budget in events per hour "
             "(two numbers joined by “/” mean those budgets pick the same threshold).\n"
             "Alarm policy: score ≥ threshold, 300-s prediction horizon.",
             ha="center", va="bottom", fontsize=6.6, color="#666666", linespacing=1.45)
    fig.savefig(out_png, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# ================================================================ 自检：逐点朴素实现复核状态型
def naive_fire_times(t, score, tau, mode):
    """逐格扫描的朴素实现（只为自检，不进主流程）。"""
    last_fire = None
    in_alarm = False
    released_at = None
    fires = []
    for k in range(len(t)):
        above = bool(score[k] >= tau)
        if mode == "fixed":
            fire = above and (last_fire is None or t[k] - last_fire >= SIM.REFRACTORY_SEC)
            if fire:
                last_fire = int(t[k])
        else:
            if in_alarm:
                if not above:
                    in_alarm = False
                    released_at = int(t[k])
                fire = False
            else:
                can = released_at is None or (t[k] - released_at >= SIM.RESET_SEC)
                fire = above and can
                if fire:
                    in_alarm = True
                    last_fire = int(t[k])
        if fire:
            fires.append(int(t[k]))
    return fires


# ================================================================ 主流程
def main():
    ap = argparse.ArgumentParser(description="三个对照选手、按预算定线、敏感性分析与理论上界")
    ap.parse_args()

    t0 = time.time()
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print("")
    print("=" * 70)
    print("  第 2 期 · 2b 修订：定线规则、敏感性分析与理论上界（调参份）")
    print("=" * 70)

    splits = load_splits()
    va, lr_state, tr = load_scores(splits)

    # ---- 事件表与监测小时
    ev = pd.read_parquet(C.EVENTS_PARQUET)
    hours_val, n_val_cases, evsum = hours_of_val(splits, va)
    print("  调参份：%d 台手术、%s 监测小时" % (n_val_cases, format(hours_val, ",.1f")))

    dur = evsum.set_index("caseid")["dur_h"]
    va["dur_h"] = va["caseid"].map(dur).astype(float)

    groups = build_groups(va, ev)
    n_events_val = int(sum(len(g["starts"]) for g in groups["rule_map"]))
    print("  调参份事件：%s 次" % format(n_events_val, ","))

    # ---- 分数表 / 系数表 / 模型：内容没变就不重写（任务包 4B）
    score_cols = ["caseid", "subjectid", "t_sec", "y", "dur_h"] + list(SCORE_COLS.values())
    sc = va[score_cols].copy()
    for c in SCORE_COLS.values():
        sc[c] = sc[c].astype(np.float64)
    sc = sc.sort_values(["caseid", "t_sec"]).reset_index(drop=True)
    if write_parquet_if_changed(sc, C.RESULTS_DIR / "phase2_scores_val.parquet"):
        print("  分数表已重写 → results/phase2_scores_val.parquet")
    else:
        print("  分数表逐字节未变，没有重写 → results/phase2_scores_val.parquet")

    coef = pd.DataFrame({"feature": LR_COLS, "coefficient": lr_state["clf"].coef_[0]})
    if write_csv_if_changed(coef, C.RESULTS_DIR / "phase2_lr_map_coefficients.csv"):
        print("  逻辑回归系数已重写 → results/phase2_lr_map_coefficients.csv")
    else:
        print("  逻辑回归系数逐字节未变，没有重写 → results/phase2_lr_map_coefficients.csv")

    job_path = C.MODELS_DIR / "lr_map.joblib"
    job_tmp = C.MODELS_DIR / "lr_map.__tmp__.joblib"
    joblib.dump({"columns": LR_COLS, "median": lr_state["median"], "mean": lr_state["mean"],
                 "std": lr_state["std"], "model": lr_state["clf"],
                 "note": "预处理=练习份中位数填补+练习份均值/总体标准差标准化；模型=LogisticRegression(C=1.0,lbfgs)"},
                job_tmp)
    print("  模型文件%s → models/lr_map.joblib" % ("已重写" if _commit(job_tmp, job_path) else "逐字节未变，没有重写"))

    # ---- 理论不算：逐病例动态规划（固定不应期，零误报）
    print("")
    print("  理论上界（固定不应期，零误报，能预知事件）…", flush=True)
    oracle, oracle_pc = build_oracle(groups["rule_map"], hours_val)
    print("    事件 %s 次，最多能抓到 %s 次（%.1f%%），原则上抓不到 %s 次（%.1f%%）；"
          "只需 %.2f 声警报/小时，提前量中位 %.2f 分"
          % (format(oracle["n_events"], ","), format(oracle["n_detected"], ","),
             100 * oracle["detection_rate"], format(oracle["n_unalertable"], ","),
             100 * oracle["unalertable_fraction"], oracle["alarms_per_hour"], oracle["median_lead_min"]))

    # ---- 扫描 + 定线：两种警报逻辑 × 三个选手
    sweep_rows, all_secs = [], []
    picks = {}                     # (mode, model) -> {budget: (tau, summary)}
    taus_by = {}
    for mode in MODES:
        print("")
        print("  —— 警报逻辑：%s ——" % ("fixed（主分析，600 秒不应期）" if mode == "fixed" else "state（敏感性分析）"))
        for m in MODELS:
            taus, rows, secs, _finite = sweep(groups[m], hours_val, mode, tag="%s/%s" % (mode, m))
            taus_by[(mode, m)] = taus
            all_secs.extend(secs)
            prices = {b: pick_budget(taus, rows, b) for b in BUDGETS}
            picks[(mode, m)] = prices
            picked = set(round(v[0], 12) for v in prices.values() if v[0] is not None)
            for tau, s in zip(taus.tolist(), rows):
                row = {"mode": mode, "model": m, "threshold": float(tau)}
                for k in METRIC_COLS:
                    row[k] = s[k]
                row["is_budget_point"] = 1 if round(float(tau), 12) in picked else 0
                sweep_rows.append(row)
            print("    %-10s 扫描点 %d 个 | 预算点：%s"
                  % (m, len(taus),
                     "；".join("%s→%.4f(%.1f%%)" % (fmt_budget(b), prices[b][0],
                                                    100 * prices[b][1]["detection_rate"])
                              for b in BUDGETS)), flush=True)

    sw = pd.DataFrame(sweep_rows)[["mode", "model", "threshold"] + METRIC_COLS + ["is_budget_point"]]

    # ---- 曲线表、逐病例表、提前量表（预算点下重跑一遍，只跑 36 个组合）
    print("")
    print("  预算点下重跑逐病例与提前量…", flush=True)
    curve_rows, pc_rows, lead_rows = [], [], []
    for mode in MODES:
        for m in MODELS:
            for b in BUDGETS:
                tau, summ = picks[(mode, m)][b]
                res = run_all(groups[m], tau, mode)
                curve_rows.append({"mode": mode, "model": m, "budget": float(b), "threshold": tau,
                                   **{k: summ[k] for k in METRIC_COLS}})
                for r in res:
                    pc_rows.append({"mode": mode, "model": m, "budget": float(b), "caseid": r["caseid"],
                                    "n_alarms": r["n_alarms"], "n_true": r["n_true"],
                                    "n_false": r["n_false"], "n_events": r["n_events"],
                                    "n_detected": r["n_detected"]})
                    for d in r["detected"]:
                        lead_rows.append({"mode": mode, "model": m, "budget": float(b),
                                          "caseid": r["caseid"],
                                          "event_start_sec": d["event_start_sec"],
                                          "alarm_t_sec": d["alarm_t_sec"], "lead_sec": d["lead_sec"]})

    # ---- 不报警（六个预算各一行，全 0；mode 记 fixed）
    for b in BUDGETS:
        curve_rows.append({"mode": "fixed", "model": "no_alarm", "budget": float(b), "threshold": np.nan,
                           "false_alarms_per_hour": 0.0, "n_alarms": 0, "n_true": 0, "n_false": 0,
                           "ppv": np.nan, "true_per_100_alarms": np.nan, "n_events": n_events_val,
                           "n_detected": 0, "detection_rate": 0.0, "median_lead_min": np.nan,
                           "mean_lead_min": np.nan, "lead_per_event_min": np.nan, "missed_fraction": 1.0})

    # ---- 「现状」点：rule_map 阈值 = −65，两种逻辑各一行，不算预算扫描
    print("")
    for mode in MODES:
        cp_res = run_all(groups["rule_map"], CURRENT_PRACTICE_THRESHOLD, mode)
        cp_summ = summarize(cp_res, hours_val)
        curve_rows.append({"mode": mode, "model": CURRENT_PRACTICE_MODEL, "budget": -1.0,
                           "threshold": CURRENT_PRACTICE_THRESHOLD,
                           **{k: cp_summ[k] for k in METRIC_COLS}})
        print("  现状点（rule_map，阈值 %.0f，%s）：%.2f 次误报/小时，检出 %.1f%%，中位提前 %.1f 分"
              % (CURRENT_PRACTICE_THRESHOLD, mode, cp_summ["false_alarms_per_hour"],
                 100 * cp_summ["detection_rate"], cp_summ["median_lead_min"]))

    cv = pd.DataFrame(curve_rows)[["mode", "model", "budget", "threshold"] + METRIC_COLS]
    order_mode = {m: i for i, m in enumerate(MODES)}
    order_model = {m: i for i, m in enumerate(MODELS + ["no_alarm", CURRENT_PRACTICE_MODEL])}
    cv["_om"] = cv["mode"].map(order_mode)
    cv["_od"] = cv["model"].map(order_model)
    cv = cv.sort_values(["_om", "_od", "budget"]).drop(columns=["_om", "_od"]).reset_index(drop=True)
    for c in ["budget", "threshold"] + METRIC_COLS:
        cv[c] = cv[c].astype(np.float64)

    pc = pd.DataFrame(pc_rows)
    ld = pd.DataFrame(lead_rows)
    for c in ["budget", "caseid", "n_alarms", "n_true", "n_false", "n_events", "n_detected"]:
        pc[c] = pc[c].astype(np.int64) if c != "budget" else pc[c].astype(np.float64)
    for c in ["budget", "caseid", "event_start_sec", "alarm_t_sec", "lead_sec"]:
        ld[c] = ld[c].astype(np.int64) if c != "budget" else ld[c].astype(np.float64)

    # ---- 写表
    print("")
    wrote = []
    if write_parquet_if_changed(sw, C.RESULTS_DIR / "phase2_sweep_val.parquet"):
        wrote.append("phase2_sweep_val.parquet")
    if write_csv_if_changed(cv, C.RESULTS_DIR / "phase2_curve_val.csv"):
        wrote.append("phase2_curve_val.csv")
    if write_parquet_if_changed(pc, C.RESULTS_DIR / "phase2_per_case_val.parquet"):
        wrote.append("phase2_per_case_val.parquet")
    if write_parquet_if_changed(ld, C.RESULTS_DIR / "phase2_leads_val.parquet"):
        wrote.append("phase2_leads_val.parquet")
    if write_json_if_changed(oracle, C.RESULTS_DIR / "phase2_oracle_fixed_val.json"):
        wrote.append("phase2_oracle_fixed_val.json")
    if write_parquet_if_changed(oracle_pc, C.RESULTS_DIR / "phase2_oracle_fixed_per_case_val.parquet"):
        wrote.append("phase2_oracle_fixed_per_case_val.parquet")
    print("  写出的表：%s" % (", ".join(wrote) if wrote else "无（内容全都没变）"))

    # ---- 四张图
    print("  出图…", flush=True)
    plot_curve("fixed", sw, cv, C.RESULTS_DIR / "fig_phase2_val_cost_curve.png",
               "median_lead_min", "Median lead time of detected events (min)")
    plot_curve("fixed", sw, cv, C.RESULTS_DIR / "fig_phase2_val_detection_curve.png",
               "detection_rate", "Detection rate of hypotensive events",
               oracle_rate=oracle["detection_rate"])
    plot_curve("state", sw, cv, C.RESULTS_DIR / "fig_phase2_val_cost_curve_state_alarm.png",
               "median_lead_min", "Median lead time of detected events (min)")
    plot_curve("state", sw, cv, C.RESULTS_DIR / "fig_phase2_val_detection_curve_state_alarm.png",
               "detection_rate", "Detection rate of hypotensive events")

    # ---- 自检
    print("")
    print("  自检：")
    test_subj = set(splits["test"])
    check("T1", "考试份没被碰：分数表里的病例一个都不属于考试份的病人",
          not (set(va["subjectid"].astype(int)) & test_subj),
          {"调参份病人数": int(va["subjectid"].nunique()),
           "与考试份病人重合": len(set(va["subjectid"].astype(int)) & test_subj)})

    va_sorted = va.sort_values(["caseid", "t_sec"])
    check("S1", "分数表的行与特征表调参份逐行对应",
          len(sc) == len(va)
          and np.array_equal(sc["caseid"].to_numpy(), va_sorted["caseid"].to_numpy())
          and np.array_equal(sc["t_sec"].to_numpy(), va_sorted["t_sec"].to_numpy()),
          {"分数表行数": int(len(sc)), "调参份行数": int(len(va))})
    same_nan = bool(np.array_equal(np.isnan(sc["score_rule_map"].to_numpy(dtype=float)),
                                   np.isnan(va_sorted["MAP_w60_mean"].to_numpy(dtype=float))))
    msk = np.isfinite(sc["score_rule_map"].to_numpy(dtype=float))
    msk2 = np.isfinite(sc["score_rule_slope"].to_numpy(dtype=float))
    gap1 = float(np.abs(sc["score_rule_map"].to_numpy(dtype=float)[msk]
                        + va_sorted["MAP_w60_mean"].to_numpy(dtype=float)[msk]).max())
    gap2 = float(np.abs(sc["score_rule_slope"].to_numpy(dtype=float)[msk2]
                        + va_sorted["MAP_w300_slope"].to_numpy(dtype=float)[msk2]).max())
    check("S3", "两个规则选手的分数就是定义里那两列（含缺失位置一致）",
          gap1 < 1e-6 and gap2 < 1e-6 and same_nan,
          {"score_rule_map 最大差": gap1, "score_rule_slope 最大差": gap2,
           "缺失位置与来源列一致": same_nan,
           "MAP_w60_mean 缺失行数": int(np.isnan(va_sorted["MAP_w60_mean"].to_numpy(dtype=float)).sum())})

    # 每条扫描轨迹的点数与间隔
    gaps = {}
    for mode in MODES:
        for m in MODELS:
            t = np.sort(taus_by[(mode, m)])
            gaps["%s|%s" % (mode, m)] = float(np.min(np.diff(t))) if len(t) > 1 else float("nan")
    check("Q1", "扫描点齐全（每对逻辑/选手 401 个分位点 ∪ 全部触发，去重后成一条升序轨迹）",
          all(len(taus_by[(mode, m)]) >= 300 for mode in MODES for m in MODELS)
          and min(gaps.values()) > 1e-12,
          {"点数": {k: int(len(taus_by[tuple(k.split("|"))])) for k in gaps},
           "相邻扫描点的最小间隔": {k: v for k, v in gaps.items()}})

    # 预算点确实落在预算内，且检出数随预算单调不降
    over, nonmono = [], []
    for mode in MODES:
        for m in MODELS:
            seq = []
            for b in BUDGETS:
                tau, s = picks[(mode, m)][b]
                seq.append(s["n_detected"])
                if s["false_alarms_per_hour"] > b + 1e-9:
                    over.append([mode, m, fmt_budget(b), round(s["false_alarms_per_hour"], 3)])
            if any(seq[i + 1] < seq[i] for i in range(len(seq) - 1)):
                nonmono.append([mode, m, seq])
    check("C0", "每个（逻辑, 选手, 预算）的实际误报/小时都不超过预算", not over, {"超预算的组合": over})
    check("C0b", "预算放宽时「抓到的事件数」单调不降（新定线规则的直接结果）", not nonmono,
          {"不单调的组合": nonmono,
           "检出数": {"%s|%s" % (mode, m): [picks[(mode, m)][b][1]["n_detected"] for b in BUDGETS]
                      for mode in MODES for m in MODELS}})

    # 扫描表里 is_budget_point 的标记与选点一致
    flag_bad = []
    for mode in MODES:
        for m in MODELS:
            picked = set(round(picks[(mode, m)][b][0], 12) for b in BUDGETS)
            d = sw[(sw["mode"] == mode) & (sw["model"] == m)]
            want = np.array([1 if round(float(t), 12) in picked else 0 for t in d["threshold"]])
            if not np.array_equal(want, d["is_budget_point"].to_numpy(dtype=int)):
                flag_bad.append("%s|%s" % (mode, m))
    check("Q2", "扫描表的 is_budget_point 与预算点选出的阈值一一对应", not flag_bad, {"不一致": flag_bad})

    # 模拟器复核：逐点朴素实现 vs 主流程（两种逻辑）
    rng = np.random.RandomState(11)
    bad_sim, n_cmp = [], 0
    for mode in MODES:
        for m in MODELS:
            gs = groups[m]
            taus = taus_by[(mode, m)]
            for cid_pick in rng.choice(len(gs), size=3, replace=False).tolist():
                g = gs[int(cid_pick)]
                for tau in rng.choice(taus, size=5, replace=False).tolist():
                    fast = SIM.simulate_alarms(g["t"], g["score"], g["starts"], float(tau), mode=mode)
                    slow = naive_fire_times(g["t"], g["score"], float(tau), mode)
                    n_cmp += 1
                    if fast["alarm_times"] != slow:
                        bad_sim.append({"mode": mode, "model": m, "caseid": g["caseid"], "threshold": float(tau)})
    check("X1", "警报时刻：主流程与逐格朴素实现一致（两种逻辑、随机 90 组）", not bad_sim,
          {"比对组数": n_cmp, "不一致": bad_sim})

    # 提前量必须为正且不超过 300 秒；逐病例的事件数与事件表一致
    lead_arr = ld["lead_sec"].to_numpy(dtype=float) if len(ld) else np.array([])
    check("L0", "每条提前量都在 1–300 秒内",
          bool(len(lead_arr)) and lead_arr.min() >= 1 and lead_arr.max() <= 300,
          {"记录数": int(len(lead_arr)),
           "范围": [float(lead_arr.min()), float(lead_arr.max())] if len(lead_arr) else None})
    ev_sum_bad = []
    for mode in MODES:
        for m in MODELS:
            for b in BUDGETS:
                tot = int(pc[(pc["mode"] == mode) & (pc["model"] == m)
                             & (pc["budget"] == float(b))]["n_events"].sum())
                if tot != n_events_val:
                    ev_sum_bad.append([mode, m, fmt_budget(b), tot])
    check("E0", "逐病例表里的事件总数等于调参份事件总数", not ev_sum_bad, {"不一致": ev_sum_bad,
                                                                "事件总数": n_events_val})

    # 理论上界：逐病例不超过事件数、总检出不超过事件数
    o_bad = oracle_pc[(oracle_pc["n_detected"] > oracle_pc["n_events"]) | (oracle_pc["n_detected"] < 0)]
    no_ev_cases = oracle_pc[oracle_pc["n_events"] == 0]
    check("O2", "理论上界：逐病例的检出数不超过该例事件数；没有事件的病例不报警",
          len(o_bad) == 0 and int(no_ev_cases["n_alarms"].sum()) == 0,
          {"越界的病例数": int(len(o_bad)), "没有事件的病例数": int(len(no_ev_cases)),
           "这些病例上的警报数": int(no_ev_cases["n_alarms"].sum()),
           "逐病例检出合计": int(oracle_pc["n_detected"].sum()),
           "事件合计": int(oracle_pc["n_events"].sum())})

    b5 = picks[("fixed", "rule_map")][6][1]["detection_rate"]
    check("B5", "防呆门：「血压规则」（固定型）在每小时 6 次误报的预算下，调参份检出率 ≥ 30%", b5 >= 0.30,
          {"rule_map 固定型 预算 6 的检出率": round(float(b5), 4), "门槛": 0.30})

    gap_lr = check_lr_independent(tr, va_sorted, sc["score_lr_map"].to_numpy(dtype=float))
    check("L1x", "「仅血压的逻辑回归」：换一套代码（sklearn Pipeline）复算，调参份分数一致",
          gap_lr < 1e-6, {"最大绝对差": gap_lr, "门槛": 1e-6})

    pngs = ["fig_phase2_val_cost_curve.png", "fig_phase2_val_detection_curve.png",
            "fig_phase2_val_cost_curve_state_alarm.png", "fig_phase2_val_detection_curve_state_alarm.png"]
    bad_png = []
    for f in pngs:
        p = C.RESULTS_DIR / f
        try:
            if p.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
                bad_png.append(f)
        except Exception:
            bad_png.append(f)
    check("G6", "四张图存在且是有效的 PNG", not bad_png, {"应到": len(pngs), "有问题的": bad_png})

    # ---- 自检结果落盘
    elapsed = time.time() - t0
    payload = {
        "version": "V1.1 (2026-11-27)",
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hours_val": round(hours_val, 4), "n_val_cases": int(n_val_cases),
        "n_val_rows": int(len(va)), "n_events_val": int(n_events_val),
        "budgets": BUDGETS, "modes": MODES, "models": MODELS,
        "budget_points": [{"mode": mode, "model": m, "budget": float(b),
                           "threshold": float(picks[(mode, m)][b][0]),
                           "false_alarms_per_hour": float(picks[(mode, m)][b][1]["false_alarms_per_hour"]),
                           "detection_rate": float(picks[(mode, m)][b][1]["detection_rate"])}
                          for mode in MODES for m in MODELS for b in BUDGETS],
        "oracle_fixed": oracle,
        "seconds_per_sweep_point": {"mean": float(np.mean(all_secs)), "max": float(np.max(all_secs)),
                                    "n_points": int(len(all_secs))},
        "gates": CHECKS, "all_passed": all(c["passed"] for c in CHECKS),
        "elapsed_seconds": round(elapsed, 1)}
    write_json_if_changed(payload, C.REPORTS_DIR / "phase2_checks.json")

    # ---- 打印两张表
    for mode in MODES:
        print("")
        print("  —— %s ——" % ("固定型（主分析）：代价曲线" if mode == "fixed" else "状态型（敏感性分析）：代价曲线"))
        print("  %-11s %6s %11s %9s %9s %8s %10s %10s"
              % ("选手", "预算", "阈值", "误报/时", "检出率", "中位提前", "每事件平均", "每百声真"))
        d = cv[(cv["mode"] == mode) & (cv["model"].isin(MODELS))]
        for _, r in d.iterrows():
            print("  %-11s %6s %11.4f %9.3f %9.3f %8.2f %10.3f %10.1f"
                  % (r["model"], fmt_budget(r["budget"]), r["threshold"], r["false_alarms_per_hour"],
                     r["detection_rate"], r["median_lead_min"], r["lead_per_event_min"],
                     r["true_per_100_alarms"]))

    print("")
    print("  理论上界：抓到 %d/%d（%.1f%%），原则上抓不到 %d 次（%.1f%%），%.2f 声警报/小时，提前量中位 %.2f 分"
          % (oracle["n_detected"], oracle["n_events"], 100 * oracle["detection_rate"],
             oracle["n_unalertable"], 100 * oracle["unalertable_fraction"],
             oracle["alarms_per_hour"], oracle["median_lead_min"]))
    print("")
    print("  没过的自检：%s" % ([c["check"] for c in CHECKS if not c["passed"]] or "无"))
    print("  用时 %.0f 秒" % elapsed)
    return 0 if all(c["passed"] for c in CHECKS) else 1


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            if not s.isatty() and (s.encoding or "").lower().replace("-", "") != "utf8":
                s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    sys.exit(main())
