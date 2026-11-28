# -*- coding: utf-8 -*-
"""08a · 第 4 期 · A 路 · 审计与压力测试（A1–A4）

任务包：`任务包\\第4期_审计与压力测试.md` 第 3 节。只写本路允许的路径：
  repo\\src\\08a_*.py、repo\\results\\phase4\\a_*、repo\\models\\gbt_case_split.joblib、
  repo\\reports\\phase4a_report.md 与 phase4a_checks.json。

四个问题：
  A1  按手术切（而不是按病人切）成绩会不会虚高？——一次独立的新实验，与第 3 期主结果并存
  A2  用「挑过的考法」（只拿血压平稳的时段当反例）成绩会虚高多少？
  A3  「现状」（血压低于 65 才响）在完整时间轴上到底有多吵？
  A4  「起点前 5 分钟里没有可用判断时刻」的那些事件，是被第 1 期的哪个条件排掉的？

复用的东西（都只读，不改）：config.py 的常量、07_phase3_train.py 的读数/预处理/矩阵/扫描/汇总/
理论上界/置信区间、05_alarm_sim.py 的警报模拟器。

跑法（仓库根目录）：
  python src\\08a_phase4_audit.py                # 全部
  python src\\08a_phase4_audit.py --only a2,a3   # 只跑其中几段（A1 最贵，约 3 分钟）
"""
import argparse
import gc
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


def _load(fn, name):
    p = Path(__file__).with_name(fn)
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _load("07_phase3_train.py", "p3train")          # 只读：复用第 3 期的读数与评估件
SIM = T.SIM

OUT = C.RESULTS_DIR / "phase4"
OUT.mkdir(parents=True, exist_ok=True)

BUDGETS = list(T.BUDGETS)
MODELS4 = list(T.MODELS4)
BASE3 = list(T.BASELINES)
MAIN = T.MAIN
SCORE_COLS = dict(T.SCORE_COLS)
METRIC_COLS = list(T.METRIC_COLS)
CURVE_COLS = ["mode", "model", "budget", "threshold"] + METRIC_COLS
PER_CASE_COLS = ["mode", "model", "budget", "caseid", "n_alarms", "n_true", "n_false", "n_events", "n_detected"]
LEAD_COLS = ["mode", "model", "budget", "caseid", "event_start_sec", "alarm_t_sec", "lead_sec"]
CP_MODEL = T.CURRENT_PRACTICE_MODEL
CP_THRESHOLD = T.CURRENT_PRACTICE_THRESHOLD
GAIN_MODEL = "gain_vs_envelope"
BOOT_N, BOOT_SEED = C.P3_BOOT_N, C.P3_BOOT_SEED
SPLITS = ["val", "test"]

# 与第 3 期、第 2 期完全相同的 21 个「仅血压」列（06_baselines.py / 07_phase3_test.py 的原样清单）
LR_COLS = ["MAP_w60_mean", "MAP_w60_min", "MAP_w60_std", "MAP_w60_slope",
           "MAP_w180_mean", "MAP_w180_min", "MAP_w180_std", "MAP_w180_slope",
           "MAP_w300_mean", "MAP_w300_min", "MAP_w300_std", "MAP_w300_slope",
           "MAP_w600_mean", "MAP_w600_min", "MAP_w600_std", "MAP_w600_slope",
           "MAP_w600_max", "MAP_cv_w600", "MAP_drop_from_w600",
           "MAP_below70_sec_w600", "MAP_below75_sec_w600"]

CHECKS = []


def say(*a):
    print(*a, flush=True)


def check(name, ok, detail):
    CHECKS.append({"check": name, "passed": bool(ok), "detail": detail})
    say("  [%s] %s" % ("PASS" if ok else "FAIL", name))
    if not ok:
        say("         " + json.dumps(detail, ensure_ascii=False, default=str)[:800])
    return bool(ok)


# ================================================================ 公共：读数
def feature_columns():
    import pyarrow.parquet as pq
    names = pq.read_schema(C.FEATURES_PARQUET).names
    return T.feature_spec(names)


NUMERIC, STRINGS = feature_columns()


def load_basics():
    evsum = pd.read_csv(C.EVENT_SUMMARY_CSV)
    dur = evsum.set_index("caseid")["dur_h"].astype(float)
    ev = pd.read_parquet(C.EVENTS_PARQUET, columns=["caseid", "start_sec"])
    starts_by = {int(c): np.sort(g["start_sec"].to_numpy(dtype=np.int64)) for c, g in ev.groupby("caseid")}
    return evsum, dur, starts_by


def read_cases(ids, columns):
    """按 caseid 集合从特征表里只取这些手术的行（parquet 层就筛掉别的），按 caseid、t_sec 稳定排序。"""
    df = pd.read_parquet(C.FEATURES_PARQUET, columns=list(columns),
                         filters=[("caseid", "in", [int(x) for x in ids])])
    keys = ["caseid", "t_sec"] if "t_sec" in df.columns else ["caseid"]
    return df.sort_values(keys, kind="stable").reset_index(drop=True)


def build_xy(ids, spec, need_meta=True):
    """按冻结/新算的预处理参数建矩阵（列顺序：数值 → 指示列 → 独热列）。
    分两趟读（先数值、后字符串），把峰值内存压到只比矩阵本身多一点。"""
    numeric, strings, imputed = spec["numeric"], spec["strings"], spec["imputed"]
    d = read_cases(ids, ["caseid", "subjectid", "t_sec", "y"] + list(numeric))
    n = len(d)
    y = d["y"].to_numpy(dtype=int)
    meta = d[["caseid", "subjectid", "t_sec", "y", "MAP_w60_mean", "MAP_w300_slope"]].copy() if need_meta else None
    n_ind, n_oh = len(imputed), sum(len(v) for v in spec["categories"].values())
    X = np.empty((n, len(numeric) + n_ind + n_oh), dtype=np.float64)
    for j, c in enumerate(numeric):          # 逐列搬，避免整块 float64 副本（省一半峰值内存）
        X[:, j] = d[c].to_numpy(dtype=np.float64)
    del d
    gc.collect()
    k = len(numeric)
    for c in imputed:
        j = numeric.index(c)
        col = X[:, j]
        mask = np.isnan(col)
        X[:, k] = mask.astype(np.float64)
        col[mask] = spec["medians"][c]
        k += 1
    ds = read_cases(ids, ["caseid", "t_sec"] + list(strings))
    unknown = 0
    for c in strings:
        v = ds[c].to_numpy(dtype=object)
        known = np.zeros(len(v), dtype=bool)
        for cat in spec["categories"][c]:
            m = (v == cat)
            known |= m
            X[:, k] = m.astype(np.float64)
            k += 1
        unknown += int((~known).sum())
    del ds
    gc.collect()
    order = list(numeric) + [c + "_isna" for c in imputed] + \
        ["%s=%s" % (c, cat) for c in strings for cat in spec["categories"][c]]
    return X, y, meta, order, unknown


def fit_lr_new(tr_ids, spec_meta=None):
    """「仅血压的逻辑回归」，照第 2 期配方在新 train 上重新拟合（中位数填补 → 标准化 → LR）。"""
    from sklearn.linear_model import LogisticRegression
    d = read_cases(tr_ids, ["caseid", "t_sec", "y"] + LR_COLS)
    med = d[LR_COLS].median()
    x_tr = d[LR_COLS].fillna(med).to_numpy(dtype=float)
    mu, sd = x_tr.mean(axis=0), x_tr.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
    clf.fit((x_tr - mu) / sd, d["y"].to_numpy(dtype=int))
    del d, x_tr
    gc.collect()
    return clf, (med, mu, sd)


def lr_apply(clf, state, ids):
    med, mu, sd = state
    d = read_cases(ids, ["caseid", "t_sec"] + LR_COLS)
    p = clf.predict_proba((d[LR_COLS].fillna(med).to_numpy(dtype=float) - mu) / sd)[:, 1]
    del d
    gc.collect()
    return p


# ================================================================ 曲线/逐病例/逐事件
def curve_rows(groups, taus, hours, n_events):
    """四个选手 × 六个预算（固定型）+「不报警」六行 +「现状」一行。返回 (cv, pc, ld, res)。"""
    cv, pc, ld, res = [], [], [], {}
    for m in MODELS4:
        for b in BUDGETS:
            tau = float(taus[m]["%g" % float(b)])
            r = T.run_all(groups[m], tau, "fixed")
            s = T.summarize(r, hours)
            cv.append(dict({"mode": "fixed", "model": m, "budget": float(b), "threshold": tau}, **s))
            for x in r:
                pc.append({"mode": "fixed", "model": m, "budget": float(b), "caseid": x["caseid"],
                           "n_alarms": x["n_alarms"], "n_true": x["n_true"], "n_false": x["n_false"],
                           "n_events": x["n_events"], "n_detected": x["n_detected"]})
                for dd in x["detected"]:
                    ld.append({"mode": "fixed", "model": m, "budget": float(b), "caseid": x["caseid"],
                               "event_start_sec": dd["event_start_sec"], "alarm_t_sec": dd["alarm_t_sec"],
                               "lead_sec": dd["lead_sec"]})
            res[("fixed", m, float(b))] = (tau, r, s)
    for b in BUDGETS:
        cv.append({"mode": "fixed", "model": "no_alarm", "budget": float(b), "threshold": np.nan,
                   "false_alarms_per_hour": 0.0, "n_alarms": 0, "n_true": 0, "n_false": 0,
                   "ppv": np.nan, "true_per_100_alarms": np.nan, "n_events": int(n_events), "n_detected": 0,
                   "detection_rate": 0.0, "median_lead_min": np.nan, "mean_lead_min": np.nan,
                   "lead_per_event_min": np.nan, "missed_fraction": 1.0})
    cp = T.run_all(groups["rule_map"], CP_THRESHOLD, "fixed")
    cps = T.summarize(cp, hours)
    cv.append(dict({"mode": "fixed", "model": CP_MODEL, "budget": -1.0, "threshold": CP_THRESHOLD}, **cps))
    for x in cp:
        pc.append({"mode": "fixed", "model": CP_MODEL, "budget": -1.0, "caseid": x["caseid"],
                   "n_alarms": x["n_alarms"], "n_true": x["n_true"], "n_false": x["n_false"],
                   "n_events": x["n_events"], "n_detected": x["n_detected"]})
        for dd in x["detected"]:
            ld.append({"mode": "fixed", "model": CP_MODEL, "budget": -1.0, "caseid": x["caseid"],
                       "event_start_sec": dd["event_start_sec"], "alarm_t_sec": dd["alarm_t_sec"],
                       "lead_sec": dd["lead_sec"]})
    res[("fixed", CP_MODEL, -1.0)] = (CP_THRESHOLD, cp, cps)

    cvdf = pd.DataFrame(cv)[CURVE_COLS]
    om = {m: i for i, m in enumerate(MODELS4 + ["no_alarm", CP_MODEL])}
    cvdf["_o"] = cvdf["model"].map(om)
    cvdf = cvdf.sort_values(["_o", "budget"]).drop(columns="_o").reset_index(drop=True)
    for c in ["budget", "threshold"] + METRIC_COLS:
        cvdf[c] = cvdf[c].astype(np.float64)
    pcdf = pd.DataFrame(pc)[PER_CASE_COLS]
    pcdf["budget"] = pcdf["budget"].astype(np.float64)
    for c in ["caseid", "n_alarms", "n_true", "n_false", "n_events", "n_detected"]:
        pcdf[c] = pcdf[c].astype(np.int64)
    pcdf["_o"] = pcdf["model"].map({m: i for i, m in enumerate(MODELS4 + [CP_MODEL])})
    pcdf = pcdf[pcdf["model"] != CP_MODEL]          # 逐病例表只含 24 个预算点组合（同第 3 期）
    pcdf = pcdf.sort_values(["_o", "budget", "caseid"]).drop(columns="_o").reset_index(drop=True)
    lddf = pd.DataFrame(ld, columns=LEAD_COLS)
    lddf["budget"] = lddf["budget"].astype(np.float64)
    for c in ["caseid", "event_start_sec", "alarm_t_sec", "lead_sec"]:
        lddf[c] = lddf[c].astype(np.int64)
    lddf["_o"] = lddf["model"].map({m: i for i, m in enumerate(MODELS4)})
    lddf = lddf[lddf["model"] != CP_MODEL]
    lddf = lddf.sort_values(["_o", "budget", "caseid", "event_start_sec"]).drop(columns="_o").reset_index(drop=True)
    return cvdf, pcdf, lddf, res


# ================================================================ A1
def a1_split_ids(evsum):
    cases = np.array(sorted(int(c) for c in evsum["caseid"]), dtype=np.int64)
    sh = cases[np.random.RandomState(C.SPLIT_SEED).permutation(len(cases))]
    n1, n2 = int(round(0.70 * len(cases))), int(round(0.85 * len(cases)))
    return sorted(sh[:n1].tolist()), sorted(sh[n1:n2].tolist()), sorted(sh[n2:].tolist())


def run_a1(evsum, dur, starts_by):
    t0 = time.time()
    say("")
    say("=" * 78)
    say("  A1 · 按手术切对按病人切（一次独立的新实验，不取代第 3 期主结果）")
    say("=" * 78)
    tr_ids, va_ids, te_ids = a1_split_ids(evsum)
    say("  新切分：train %d / val %d / test %d 台手术（合计 %d）"
        % (len(tr_ids), len(va_ids), len(te_ids), len(tr_ids) + len(va_ids) + len(te_ids)))

    # 病人跨份：一台手术一个病人，一个病人可能有多台手术落在不同份里
    ids_map = read_cases(sorted(set(tr_ids + va_ids + te_ids)), ["caseid", "subjectid"]).drop_duplicates("caseid")
    case_subj = ids_map.set_index("caseid")["subjectid"].astype(int)
    part_of = {}
    for name, s in (("train", tr_ids), ("val", va_ids), ("test", te_ids)):
        for c in s:
            part_of[int(c)] = name
    pbs = {}
    for c, sid in case_subj.items():
        p = part_of.get(int(c))
        if p is not None:
            pbs.setdefault(int(sid), set()).add(p)
    n_straddle = int(sum(1 for v in pbs.values() if len(v) > 1))

    hours = {name: float(sum(float(dur[c]) for c in s)) for name, s in (("val", va_ids), ("test", te_ids))}
    n_events = {name: int(sum(len(starts_by.get(int(c), [])) for c in s))
                for name, s in (("train", tr_ids), ("val", va_ids), ("test", te_ids))}

    # --- 拟合：预处理与配置 C 都只用新 train
    say("  读新 train 并算预处理…")
    tr_full = read_cases(tr_ids, ["caseid", "t_sec"] + NUMERIC + STRINGS)
    spec = T.fit_preproc(tr_full, NUMERIC, STRINGS)
    n_train_rows = int(len(tr_full))
    del tr_full
    gc.collect()
    say("  填补列 %d 个、字符串变量 %d 个；新 train %s 行" % (len(spec["imputed"]), len(spec["strings"]), format(n_train_rows, ",")))

    clf_lr, lr_state = fit_lr_new(tr_ids)
    say("  逻辑回归已在新 train 上重新拟合。")

    X, y, _meta, order, _u = build_xy(tr_ids, spec, need_meta=False)
    say("  矩阵 %s × %d；开始拟合配置 C（约 1–2 分钟）…" % (format(X.shape[0], ","), X.shape[1]))
    t1 = time.time()
    clf = T.fit_model(X, y, "C")
    fit_sec = time.time() - t1
    peak = T.peak_mb()
    del X, y
    gc.collect()
    say("  拟合完成：%.1f 秒；本进程峰值工作集 %.0f MB" % (fit_sec, peak))

    bundle = {
        "model": clf, "config": "C", "params": dict(C.P3_CONFIGS["C"], **C.P3_GBM_EXTRA),
        "numeric_columns": list(NUMERIC), "imputed_columns": list(spec["imputed"]),
        "medians": dict(spec["medians"]), "indicator_columns": [c + "_isna" for c in spec["imputed"]],
        "string_columns": list(STRINGS), "categories": {k: list(v) for k, v in spec["categories"].items()},
        "column_order": list(order), "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "train_rows": int(n_train_rows), "sklearn_version": __import__("sklearn").__version__,
        "note": "第 4 期 A1：按 caseid 切的新切分上重新拟合的配置 C；与 models/gbt_main.joblib 并存，不取代它",
    }
    joblib.dump(bundle, C.MODELS_DIR / "gbt_case_split.joblib")
    model_sha = T.sha256_file(C.MODELS_DIR / "gbt_case_split.joblib")

    # --- 三份打分
    sc = {}
    for name, ids in (("val", va_ids), ("test", te_ids)):
        Xv, yv, meta, _o, unknown = build_xy(ids, spec)
        p = clf.predict_proba(Xv)[:, 1]
        del Xv
        gc.collect()
        d = pd.DataFrame({"caseid": meta["caseid"].to_numpy(), "subjectid": meta["subjectid"].to_numpy(),
                          "t_sec": meta["t_sec"].to_numpy(), "y": meta["y"].to_numpy(dtype=int),
                          "dur_h": meta["caseid"].astype(int).map(dur).astype(float).to_numpy(),
                          "score_rule_map": -meta["MAP_w60_mean"].to_numpy(dtype=float),
                          "score_rule_slope": -meta["MAP_w300_slope"].to_numpy(dtype=float),
                          "score_lr_map": lr_apply(clf_lr, lr_state, ids),
                          "score_gbt": p})
        for c in [x for x in d.columns if x.startswith("score_")]:
            d[c] = d[c].astype(np.float64)
        d = d.sort_values(["caseid", "t_sec"]).reset_index(drop=True)
        sc[name] = d
        say("  %s：%s 行、%d 台手术、%d 名病人；练习份没见过的类别 %d 行"
            % (name, format(len(d), ","), d["caseid"].nunique(), d["subjectid"].nunique(), unknown))
    for name in sc:
        T.write_parquet_if_changed(sc[name], OUT / ("a_scores_%s.parquet" % name))

    # --- 新 val 上定线（四个选手各做一遍完整扫描，只做固定型）
    gv = {m: T.build_groups(sc["val"], SCORE_COLS[m], starts_by) for m in MODELS4}
    gt = {m: T.build_groups(sc["test"], SCORE_COLS[m], starts_by) for m in MODELS4}
    taus, sw_rows = {}, []
    for m in MODELS4:
        say("  扫描 %s（新 val）…" % m)
        taus_m, rows, _secs = T.sweep(gv[m], hours["val"], "fixed", tag=m)
        bp = {b: T.pick_budget(taus_m, rows, float(b)) for b in BUDGETS}
        if any(bp[b][0] is None for b in BUDGETS):
            raise RuntimeError("预算 %s 上没有任何扫描点满足误报上限（%s）" % (m, [b for b in BUDGETS if bp[b][0] is None]))
        # 阈值保留到小数点后 12 位：分位点常常正好等于某一行分数的原值，多出来的那几位是浮点噪声。
        # 验收脚本的重算也是按「舍入到 12 位」的阈值去评估曲线，所以这里同样舍入，数字才对得上。
        taus[m] = {"%g" % float(b): round(float(bp[b][0]), 12) for b in BUDGETS}
        bset = set(float(v) for v in taus[m].values())
        for tau, s in zip(taus_m.tolist(), rows):
            sw_rows.append(dict({"mode": "fixed", "model": m, "threshold": float(tau),
                                 "is_budget_point": int(round(float(tau), 12) in bset)}, **s))
    swdf = pd.DataFrame(sw_rows)[["mode", "model", "threshold"] + METRIC_COLS + ["is_budget_point"]]
    swdf["threshold"] = swdf["threshold"].astype(np.float64)
    swdf["is_budget_point"] = swdf["is_budget_point"].astype(np.int64)
    T.write_parquet_if_changed(swdf, OUT / "a_sweep_val.parquet")

    cv_v, _pcv, _ldv, _resv = curve_rows(gv, taus, hours["val"], n_events["val"])
    cv_t, pc_t, ld_t, res_t = curve_rows(gt, taus, hours["test"], n_events["test"])
    T.write_csv_if_changed(cv_v, OUT / "a_curve_val.csv")
    T.write_csv_if_changed(cv_t, OUT / "a_curve_test.csv")
    T.write_parquet_if_changed(pc_t, OUT / "a_per_case_test.parquet")
    T.write_parquet_if_changed(ld_t, OUT / "a_leads_test.parquet")

    # --- 新 test 的置信区间（按病人重抽样，种子 2026）
    order_t = sorted(int(c) for c in set(sc["test"]["caseid"].tolist()))
    idx_t = {c: i for i, c in enumerate(order_t)}
    subj_t = sc["test"].drop_duplicates("caseid").set_index("caseid")["subjectid"].astype(int)
    combos = {k: T.boot_inputs(v[1], idx_t) for k, v in res_t.items() if k[2] in BUDGETS}
    cis = T.bootstrap_cis([int(subj_t[c]) for c in order_t], [float(dur[c]) for c in order_t], combos)
    rows = []
    for (mode, m, b), (_tau, _r, s) in res_t.items():
        if m == CP_MODEL:
            continue
        ci = cis[(mode, m, float(b))]
        rows.append({"split": "test_case_split", "mode": mode, "model": m, "budget": float(b),
                     "n_boot": BOOT_N, "seed": BOOT_SEED,
                     "detection_rate": s["detection_rate"], "detection_lo": ci["detection"][0], "detection_hi": ci["detection"][1],
                     "false_alarms_per_hour": s["false_alarms_per_hour"], "faph_lo": ci["faph"][0], "faph_hi": ci["faph"][1],
                     "median_lead_min": s["median_lead_min"], "lead_lo": ci["lead"][0], "lead_hi": ci["lead"][1]})
    for b in BUDGETS:
        ci = cis[("fixed", GAIN_MODEL, float(b))]["detection"]
        g = res_t[("fixed", MAIN, float(b))][2]["detection_rate"] - max(res_t[("fixed", m, float(b))][2]["detection_rate"] for m in BASE3)
        rows.append({"split": "test_case_split", "mode": "fixed", "model": GAIN_MODEL, "budget": float(b),
                     "n_boot": BOOT_N, "seed": BOOT_SEED, "detection_rate": g,
                     "detection_lo": ci[0], "detection_hi": ci[1]})
    boot = pd.DataFrame(rows)[["split", "mode", "model", "budget", "n_boot", "seed", "detection_rate", "detection_lo",
                               "detection_hi", "false_alarms_per_hour", "faph_lo", "faph_hi",
                               "median_lead_min", "lead_lo", "lead_hi"]]
    boot["budget"] = boot["budget"].astype(np.float64)
    boot = boot.sort_values(["mode", "model", "budget"]).reset_index(drop=True)
    T.write_csv_if_changed(boot, OUT / "a_bootstrap_test.csv")

    info = {"seed_used": int(C.SPLIT_SEED), "n_cases": len(part_of),
            "train": [int(c) for c in tr_ids], "val": [int(c) for c in va_ids], "test": [int(c) for c in te_ids],
            "n_subjects_straddling": n_straddle, "config": "C", "model_sha256": model_sha,
            "summary": {}}
    for name, s, nrow in (("train", tr_ids, n_train_rows), ("val", va_ids, int(len(sc["val"]))),
                          ("test", te_ids, int(len(sc["test"])))):
        info["summary"][name] = {"n_cases": int(len(s)),
                                 "n_subjects": int(case_subj[case_subj.index.isin(s)].nunique()),
                                 "n_rows": int(nrow), "n_events": int(n_events[name]),
                                 "hours": round(float(sum(float(dur[c]) for c in s)), 4)}
    T.write_json_if_changed(info, OUT / "a_split_case.json")

    # --- 自检
    check("A1 三份大小与合计", (len(tr_ids), len(va_ids), len(te_ids)) == (2456, 526, 526),
          {"train": len(tr_ids), "val": len(va_ids), "test": len(te_ids)})
    check("A1 跨份病人数（有手术落在不止一份里的病人）", True, {"n_subjects_straddling": n_straddle,
                                                          "n_subjects_total": int(case_subj.nunique())})
    for name in ("val", "test"):
        d = sc[name]
        na = {c: int(d[c].isna().sum()) for c in SCORE_COLS.values()}
        # 两个规则分数在少数判断时刻缺（那一刻的 1 分钟均值/5 分钟斜率本身是空的），第 3 期同样如此；
        # 主模型与逻辑回归不该有缺失。
        ok_shape = list(d.columns) == ["caseid", "subjectid", "t_sec", "y", "dur_h"] + list(SCORE_COLS.values())
        check("A1 %s 分数表结构正确；主模型与逻辑回归无缺失；规则分数缺失 <0.5%%" % name,
              ok_shape and na["score_gbt"] == 0 and na["score_lr_map"] == 0
              and max(na["score_rule_map"], na["score_rule_slope"]) < 0.005 * len(d),
              {"columns_ok": ok_shape, "缺失个数": na, "行数": int(len(d))})

    say("  A1 用时 %.0f 秒" % (time.time() - t0))
    return {"info": info, "curve_test": cv_t, "curve_val": cv_v, "bootstrap": boot, "fit_sec": fit_sec,
            "peak_mb": peak, "n_unknown": 0}


# ================================================================ 公共：第 3 期冻结的分数与病人切分
def load_frozen_scores():
    va2 = pd.read_parquet(C.RESULTS_DIR / "phase2_scores_val.parquet",
                          columns=["caseid", "t_sec", "score_rule_map", "score_rule_slope", "score_lr_map"])
    va3 = pd.read_parquet(C.RESULTS_DIR / "phase3_scores_val.parquet",
                          columns=["caseid", "t_sec", "subjectid", "y", "dur_h", "score_gbt"])
    va = va2.merge(va3, on=["caseid", "t_sec"], how="inner")
    te = pd.read_parquet(C.RESULTS_DIR / "phase3_scores_test.parquet",
                         columns=["caseid", "subjectid", "t_sec", "y", "dur_h",
                                  "score_rule_map", "score_rule_slope", "score_lr_map", "score_gbt"])
    cols = ["caseid", "subjectid", "t_sec", "y", "dur_h"] + list(SCORE_COLS.values())
    out = {"val": va[cols].sort_values(["caseid", "t_sec"]).reset_index(drop=True),
           "test": te[cols].sort_values(["caseid", "t_sec"]).reset_index(drop=True)}
    return out


def patient_split_info(dur, starts_by, case_subj):
    splits = T.load_splits()
    subj_by = {s: set(int(x) for x in splits[s]) for s in ("train", "val", "test")}
    ev = pd.DataFrame({"caseid": [int(c) for c in evsum_cases]})
    ev["subjectid"] = ev["caseid"].map(case_subj)
    cases_of = {s: set(int(c) for c in ev.loc[ev["subjectid"].isin(subj_by[s]), "caseid"]) for s in SPLITS}
    hours = {s: float(sum(float(dur[c]) for c in cases_of[s])) for s in SPLITS}
    n_ev = {s: int(sum(len(starts_by.get(c, [])) for c in cases_of[s])) for s in SPLITS}
    return splits, cases_of, hours, n_ev


evsum_cases = []


# ================================================================ A2
def biased_mask(cid, t_rows, y_rows, starts65, raw):
    """A2 的有偏考法：y=1 全留；y=0 且（前后 1200 秒没有 65 事件起点）且（过去 1200 秒每个有效 MAP 都 > 75）。"""
    t = np.asarray(t_rows, dtype=np.int64)
    y = np.asarray(y_rows, dtype=int)
    starts = np.asarray(starts65, dtype=np.int64)
    lo = np.searchsorted(starts, t - 1200, side="left")
    hi = np.searchsorted(starts, t + 1200, side="right")
    if raw is None:
        return (y == 1)
    sec, mbp = raw
    mn = pd.Series(mbp).rolling(1200, min_periods=1).min().to_numpy()
    idx = t - int(sec[0])
    ok = np.ones(len(t), dtype=bool)
    inr = (idx >= 0) & (idx < len(mn))
    ok[~inr] = False
    ok[inr] = (~np.isnan(mn[idx[inr]])) & (mn[idx[inr]] > 75.0)
    return (y == 1) | ((y == 0) & (hi == lo) & ok)


def run_a2(dur, starts_by, case_subj, raw_map):
    t0 = time.time()
    say("")
    say("=" * 78)
    say("  A2 · 有偏考法对无偏考法（冻结的分数与阈值，调参份与考试份各一遍）")
    say("=" * 78)
    with open(C.P3_FROZEN_JSON, encoding="utf-8") as fh:
        frozen = json.load(fh)
    sc = load_frozen_scores()
    _splits, cases_of, hours, n_ev = patient_split_info(dur, starts_by, case_subj)
    rows, counts = [], {}
    for s in SPLITS:
        d = sc[s]
        gs = {m: [] for m in MODELS4}
        masks = []
        for cid, g in d.groupby("caseid", sort=True):
            cid = int(cid)
            mask = biased_mask(cid, g["t_sec"].to_numpy(dtype=np.int64), g["y"].to_numpy(dtype=int),
                               starts_by.get(cid, np.empty(0, dtype=np.int64)), raw_map(cid))
            masks.append(pd.Series(mask, index=g.index))
            t = g["t_sec"].to_numpy(dtype=np.int64)[mask]
            for m in MODELS4:
                gs[m].append({"caseid": cid, "t": t,
                              "score": g[SCORE_COLS[m]].to_numpy(dtype=float)[mask],
                              "starts": starts_by.get(cid, np.empty(0, dtype=np.int64))})
        allm = pd.concat(masks).sort_index()
        n_rows_biased = int(allm.sum())
        counts[s] = {"n_rows": int(len(d)), "n_pos": int((d["y"] == 1).sum()),
                     "n_rows_biased": n_rows_biased,
                     "n_pos_biased": int(((d["y"] == 1) & allm.to_numpy()).sum()),
                     "n_neg_biased": int(((d["y"] == 0) & allm.to_numpy()).sum())}
        gu = {m: T.build_groups(d, SCORE_COLS[m], starts_by) for m in MODELS4}
        for sampling, groups, n_r in (("unbiased", gu, int(len(d))), ("biased", gs, n_rows_biased)):
            for m in MODELS4:
                for b in BUDGETS:
                    tau = float(frozen["thresholds"]["fixed"][m]["%g" % float(b)])
                    r = T.run_all(groups[m], tau, "fixed")
                    n_al = sum(x["n_alarms"] for x in r)
                    n_tr = sum(x["n_true"] for x in r)
                    n_fa = sum(x["n_false"] for x in r)
                    n_de = sum(x["n_detected"] for x in r)
                    rows.append({"split": s, "sampling": sampling, "budget": float(b), "model": m,
                                 "n_rows": n_r, "n_events": n_ev[s], "n_detected": int(n_de),
                                 "n_alarms": int(n_al), "n_true": int(n_tr), "n_false": int(n_fa),
                                 "detection_rate": (n_de / n_ev[s]) if n_ev[s] else np.nan,
                                 "false_alarms_per_dt_hour": (n_fa / (n_r * 30.0 / 3600.0)) if n_r else np.nan,
                                 "ppv": (n_tr / n_al) if n_al else np.nan,
                                 "true_per_100_alarms": (100.0 * n_tr / n_al) if n_al else np.nan})
        say("  %s：全部判断时刻 %s 行（正例 %d）→ 有偏考法留下 %s 行（正例 %d、平稳负例 %d）"
            % (s, format(counts[s]["n_rows"], ","), counts[s]["n_pos"], format(n_rows_biased, ","),
               counts[s]["n_pos_biased"], counts[s]["n_neg_biased"]))
    df = pd.DataFrame(rows)[["split", "sampling", "budget", "model", "n_rows", "n_events", "n_detected", "n_alarms",
                             "n_true", "n_false", "detection_rate", "false_alarms_per_dt_hour", "ppv",
                             "true_per_100_alarms"]]
    df["budget"] = df["budget"].astype(np.float64)
    df = df.sort_values(["split", "sampling", "model", "budget"]).reset_index(drop=True)
    T.write_csv_if_changed(df, OUT / "a_biased_sampling.csv")
    T.write_json_if_changed(counts, OUT / "a_biased_counts.json")
    check("A2 行数 = 2 份 × 2 种取法 × 6 预算 × 4 选手 = 96", len(df) == 96, {"rows": int(len(df))})
    check("A2 有偏考法留下的正例 = 全部正例", all(counts[s]["n_pos_biased"] == counts[s]["n_pos"] for s in SPLITS),
          {s: [counts[s]["n_pos"], counts[s]["n_pos_biased"]] for s in SPLITS})
    say("  A2 用时 %.0f 秒" % (time.time() - t0))
    return {"table": df, "counts": counts}


# ================================================================ A3
def fires_fixed_list(sec, above):
    """固定型：分数越线的秒里，按 600 秒不应期挑出真正响的那几声（逐秒版，A3 专用）。"""
    sl = np.asarray(sec, dtype=np.int64).tolist()
    last, out = None, []
    for k in np.flatnonzero(above).tolist():
        if last is None or sl[k] - last >= SIM.REFRACTORY_SEC:
            out.append(sl[k])
            last = sl[k]
    return out


def statusquo_case(starts65, raw):
    base = {"n_alarms": 0, "n_true": 0, "n_false": 0, "n_events": int(len(starts65)), "n_detected": 0,
            "n_flagged_onset": 0, "leads": np.empty(0, dtype=float)}
    if raw is None:
        return base
    sec, mbp = raw
    starts = np.asarray(starts65, dtype=np.int64)
    m60 = pd.Series(mbp).rolling(60, min_periods=10).mean().to_numpy()
    above = (~np.isnan(m60)) & (m60 <= 65.0)
    al = np.asarray(fires_fixed_list(sec, above), dtype=np.int64)
    base["n_alarms"] = int(len(al))
    if len(al) == 0:
        return base
    lo = np.searchsorted(starts, al, side="right")
    hi = np.searchsorted(starts, al + SIM.HORIZON_SEC, side="right")
    base["n_true"] = int(np.sum(hi > lo))
    base["n_false"] = int(np.sum(hi <= lo))
    if len(starts):
        det = np.zeros(len(starts), dtype=bool)
        flag = np.zeros(len(starts), dtype=bool)
        lead = np.full(len(starts), np.nan)
        k_lo = np.searchsorted(al, starts - SIM.HORIZON_SEC, side="left")
        for j, s0 in enumerate(starts.tolist()):
            k = int(k_lo[j])
            while k < len(al) and al[k] < s0:
                if np.isnan(lead[j]):
                    lead[j] = s0 - al[k]
                det[j] = True
                k += 1
            flag[j] = (np.searchsorted(al, s0 - SIM.HORIZON_SEC, side="right")
                       < np.searchsorted(al, s0 + 60, side="right"))
        base["n_detected"] = int(det.sum())
        base["n_flagged_onset"] = int(flag.sum())
        base["leads"] = lead[det]
    return base


def _nanmedian(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(np.median(x)) if len(x) else float("nan")


def run_a3(dur, starts_by, case_subj, raw_map):
    t0 = time.time()
    say("")
    say("=" * 78)
    say("  A3 ·「现状」点在完整时间轴上重算（逐秒，调参份与考试份各一遍）")
    say("=" * 78)
    _splits, cases_of, hours, _n_ev = patient_split_info(dur, starts_by, case_subj)
    pc_rows, summ = [], []
    for s in SPLITS:
        leads, acc = [], dict(n_alarms=0, n_true=0, n_false=0, n_events=0, n_detected=0, n_flagged_onset=0)
        for cid in sorted(cases_of[s]):
            st = statusquo_case(starts_by.get(cid, []), raw_map(cid))
            pc_rows.append(dict({"split": s, "caseid": int(cid)}, **{k: st[k] for k in acc}))
            for k in acc:
                acc[k] += st[k]
            leads.append(st["leads"])
        leads = np.concatenate(leads) if leads else np.array([])
        summ.append({"split": s, "n_cases": len(cases_of[s]), "n_events": acc["n_events"],
                     "n_alarms": acc["n_alarms"], "n_true": acc["n_true"], "n_false": acc["n_false"],
                     "false_alarms_per_hour": (acc["n_false"] / hours[s]) if hours[s] else np.nan,
                     "n_detected": acc["n_detected"],
                     "detection_rate": (acc["n_detected"] / acc["n_events"]) if acc["n_events"] else np.nan,
                     "n_flagged_onset": acc["n_flagged_onset"],
                     "flagged_fraction": (acc["n_flagged_onset"] / acc["n_events"]) if acc["n_events"] else np.nan,
                     "median_lead_min": (_nanmedian(leads) / 60.0) if len(leads) else np.nan})
        say("  %s：%d 台手术，%s 声警报（真 %d / 假 %d）、%.3f 次误报每小时；及时报到 %d / %d = %.1f%%"
            % (s, len(cases_of[s]), format(acc["n_alarms"], ","), acc["n_true"], acc["n_false"],
               summ[-1]["false_alarms_per_hour"], acc["n_flagged_onset"], acc["n_events"],
               100.0 * summ[-1]["flagged_fraction"]))
    pcdf = pd.DataFrame(pc_rows)[["split", "caseid", "n_alarms", "n_true", "n_false", "n_events", "n_detected", "n_flagged_onset"]]
    for c in ["caseid", "n_alarms", "n_true", "n_false", "n_events", "n_detected", "n_flagged_onset"]:
        pcdf[c] = pcdf[c].astype(np.int64)
    pcdf = pcdf.sort_values(["split", "caseid"]).reset_index(drop=True)
    smdf = pd.DataFrame(summ)[["split", "n_cases", "n_events", "n_alarms", "n_true", "n_false", "false_alarms_per_hour",
                               "n_detected", "detection_rate", "n_flagged_onset", "flagged_fraction", "median_lead_min"]]
    for c in smdf.columns:
        if c != "split":
            smdf[c] = smdf[c].astype(np.float64)
    T.write_csv_if_changed(smdf, OUT / "a_statusquo_full.csv")
    T.write_parquet_if_changed(pcdf, OUT / "a_statusquo_full_per_case.parquet")
    for s in SPLITS:
        sub = pcdf[pcdf["split"] == s]
        r = smdf[smdf["split"] == s].iloc[0]
        check("A3 %s 逐病例加总 = 汇总" % s,
              int(sub["n_alarms"].sum()) == int(r["n_alarms"]) and int(sub["n_flagged_onset"].sum()) == int(r["n_flagged_onset"])
              and int(sub["n_false"].sum()) == int(r["n_false"]),
              {"n_alarms": [int(sub["n_alarms"].sum()), int(r["n_alarms"])]})
    say("  A3 用时 %.0f 秒" % (time.time() - t0))
    return {"summary": smdf, "per_case": pcdf}


# ================================================================ A4
def first_fail_codes(cid, cands, raw_map):
    """按 2.3 节的顺序判 (a)(b)(c)：返回每个候选时刻最先不满足的那一条（'a'/'b'/'c'），三条都满足记 'kept'。"""
    r = raw_map(cid)
    if r is None:
        return ["kept"] * len(cands)
    sec, mbp = r
    s0, n = int(sec[0]), len(sec)
    valid = ~np.isnan(mbp)
    cum = np.concatenate(([0], np.cumsum(valid)))
    last_valid = int(sec[valid].max()) if valid.any() else -10 ** 9
    out = []
    for t in cands:
        idx = int(t) - s0
        if idx < 0 or idx >= n:
            out.append("kept")
            continue
        if (cum[idx + 1] - cum[max(idx - 599, 0)]) < 300:
            out.append("a")
        elif (last_valid - int(t)) < 300:
            out.append("b")
        else:
            v = mbp[idx]
            out.append("c" if (not np.isnan(v) and v < 65.0) else "kept")
    return out


def run_a4(raw_map):
    t0 = time.time()
    say("")
    say("=" * 78)
    say("  A4 ·「起点前 5 分钟里没有可用判断时刻」的事件，被哪个条件排掉")
    say("=" * 78)
    rows = []
    for s in SPLITS:
        ua = pd.read_parquet(C.RESULTS_DIR / ("phase3_unalertable_per_event_%s.parquet" % s))
        sub = ua[ua["sub_reason"].astype(str) == "no_row_in_window"]
        say("  %s：no_row_in_window 共 %d 次（任务包写的是 %s）"
            % (s, len(sub), "285" if s == "val" else "248"))
        for r in sub.itertuples():
            cid, start = int(r.caseid), int(r.event_start_sec)
            cands = np.arange(600, start, 30, dtype=np.int64)
            cands = cands[cands >= start - 300]
            codes = first_fail_codes(cid, cands, raw_map)
            n_a, n_b, n_c, n_k = codes.count("a"), codes.count("b"), codes.count("c"), codes.count("kept")
            ffs = "+".join(x for x, k in (("a", n_a), ("b", n_b), ("c", n_c), ("kept", n_k)) if k)
            rows.append({"split": s, "caseid": cid, "event_start_sec": start, "n_candidates": int(len(cands)),
                         "n_first_fail_a": n_a, "n_first_fail_b": n_b, "n_first_fail_c": n_c, "n_kept": n_k,
                         "first_fail_set": ffs})
    per = pd.DataFrame(rows)[["split", "caseid", "event_start_sec", "n_candidates", "n_first_fail_a",
                              "n_first_fail_b", "n_first_fail_c", "n_kept", "first_fail_set"]]
    for c in ["caseid", "event_start_sec", "n_candidates", "n_first_fail_a", "n_first_fail_b", "n_first_fail_c", "n_kept"]:
        per[c] = per[c].astype(np.int64)
    per = per.sort_values(["split", "caseid", "event_start_sec"]).reset_index(drop=True)
    bd = per.groupby(["split", "first_fail_set"]).size().reset_index(name="n_events")
    bd["n_events"] = bd["n_events"].astype(np.int64)
    T.write_parquet_if_changed(per, OUT / "a_exclusion_per_event.parquet")
    T.write_csv_if_changed(bd, OUT / "a_exclusion_breakdown.csv")
    say("")
    say(bd.to_string(index=False))
    for s in SPLITS:
        n_this = int(per[per["split"] == s].shape[0])
        check("A4 %s 逐事件加总 = 汇总" % s, int(bd.loc[bd["split"] == s, "n_events"].sum()) == n_this,
              {"per_event": n_this, "breakdown": int(bd.loc[bd["split"] == s, "n_events"].sum())})
    say("  A4 用时 %.0f 秒" % (time.time() - t0))
    return {"per_event": per, "breakdown": bd}


# ================================================================ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all", help="all 或逗号分隔的 a1,a2,a3,a4")
    a = ap.parse_args()
    only = [x.strip().lower() for x in a.only.split(",")] if a.only != "all" else ["a1", "a2", "a3", "a4"]
    t0 = time.time()
    say("")
    say("=" * 78)
    say("  第 4 期 · A 路 · 审计与压力测试（A1–A4）")
    say("=" * 78)

    evsum, dur, starts_by = load_basics()
    global evsum_cases
    evsum_cases = sorted(int(c) for c in evsum["caseid"])
    case_subj = read_cases(evsum_cases, ["caseid", "subjectid"]).drop_duplicates("caseid").set_index("caseid")["subjectid"].astype(int)

    _RAW = {}

    def raw_map(cid):
        cid = int(cid)
        if cid in _RAW:
            return _RAW[cid]
        p = C.CASES_DIR / ("%d.csv" % cid)
        out = None
        if p.exists():
            d = pd.read_csv(p, usecols=lambda c: c in ("sec", "ART_MBP"))
            if "ART_MBP" in d.columns:
                out = (d["sec"].to_numpy(dtype=np.int64), d["ART_MBP"].to_numpy(dtype=float))
        _RAW[cid] = out
        return out

    res = {}
    if "a1" in only:
        res["a1"] = run_a1(evsum, dur, starts_by)
    if "a2" in only:
        res["a2"] = run_a2(dur, starts_by, case_subj, raw_map)
    if "a3" in only:
        res["a3"] = run_a3(dur, starts_by, case_subj, raw_map)
    if "a4" in only:
        res["a4"] = run_a4(raw_map)

    # 自检汇总（落盘给总指挥看）
    payload = {"run_time": time.strftime("%Y-%m-%dT%H:%M:%S"), "script": "src/08a_phase4_audit.py",
               "only": only, "n_checks": len(CHECKS), "n_failed": int(sum(1 for c in CHECKS if not c["passed"])),
               "checks": CHECKS, "elapsed_sec": round(time.time() - t0, 1)}
    T.write_json_if_changed(payload, C.REPORTS_DIR / "phase4a_checks.json")
    say("")
    say("  自检 %d 项，未过 %d 项；总用时 %.0f 秒" % (len(CHECKS), payload["n_failed"], time.time() - t0))
    return 0 if payload["n_failed"] == 0 else 1


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            if not s.isatty() and (s.encoding or "").lower().replace("-", "") != "utf8":
                s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    sys.exit(main())
