# -*- coding: utf-8 -*-
"""07 · 第 3 期 · 主模型（梯度提升树）与中心图 —— 冻结之前（只碰练习份与调参份）

任务包：任务包\\第3期_主模型与中心图.md V1.1。这个脚本负责「第一道关」之前的全部工作：
  1. 按 3.1 节做预处理（137 列特征：133 数值 + 4 字符串；缺失率 ≥1% 的 17 列中位数填补 + 指示列；
     四个字符串列独热），列顺序写死；
  2. 按 3.2 节拟合三个复杂度档 A/B/C，输出调参份分数；
  3. 按 3.3 节在调参份上做完整阈值扫描（固定型 + 状态型），按 3.4 节选配置；
  4. 把当选配置的模型与预处理参数冻结进 models\\gbt_main.joblib，算 sha256；
  5. 写调参份的四张表、理论上界、「按现行规则抓不到」的三类拆法、按病人重抽样的置信区间、预演图；
  6. 最后写冻结清单 results\\phase3_frozen.json（写完即冻结，不许再改）。

纪律（任务包第 8 节）：
  - 读特征表时只读练习份与调参份（用 parquet 的 filters 直接把行筛掉，比「读完再删」更严）；
    这个脚本里没有任何一行会碰到考试份；
  - 不做特征挑选、不改三个配置、不加别的模型、不做类别加权、不做概率校准；
  - 特征表、第 2 期的产出、逻辑回归模型一律不动（三个对照的预算点行从第 2 期的表原样抄）。

跑法（在仓库根目录）：python src\\07_phase3_train.py
产出：results/phase3_*.{parquet,csv,json}、results/fig_phase3_val_preview.png、
      models/gbt_main.joblib、reports/phase3_checks.json
"""
import argparse
import gc
import hashlib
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

BUDGETS = list(C.P3_BUDGETS)
MODES = list(C.P3_MODES)
BASELINES = list(C.P3_BASELINES)
MAIN = C.P3_MAIN
MODELS4 = list(C.P3_MODELS)
SCORE_COLS = dict(C.P3_SCORE_COLS)
CONFIGS = {k: dict(v) for k, v in C.P3_CONFIGS.items()}
METRIC_COLS = list(C.P3_METRIC_COLS)
STRINGS = list(C.P3_STRING_COLS)
EXCLUDE = list(C.P3_EXCLUDE_COLS)
CURRENT_PRACTICE_MODEL = C.P3_CURRENT_PRACTICE_MODEL
CURRENT_PRACTICE_THRESHOLD = C.P3_CURRENT_PRACTICE_THRESHOLD
N_QUANTILES = C.P3_N_QUANTILES

CHECKS = []


def load_alarm_sim():
    """按文件路径加载 05_alarm_sim.py（文件名以数字开头，不能直接 import）。"""
    p = Path(__file__).with_name("05_alarm_sim.py")
    spec = importlib.util.spec_from_file_location("alarm_sim05", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SIM = load_alarm_sim()


def check(code, name, ok, detail, quiet=False):
    """记一条自检。quiet=True 的先记下，等「自检」那一段再打印（避免在出表阶段插一条）。"""
    CHECKS.append({"check": code, "name": name, "passed": bool(ok), "detail": detail, "quiet": bool(quiet)})
    if not quiet:
        print("  [%s] %-5s %s" % ("PASS" if ok else "FAIL", code, name))
        print("         " + json.dumps(detail, ensure_ascii=False, default=str)[:900])
    return bool(ok)


def peak_mb():
    """本进程的峰值工作集（MB）。psutil 没装就直接问 Windows（要用 OpenProcess 拿真句柄）。"""
    try:
        import ctypes
        import os
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        h = k32.OpenProcess(0x0410, False, os.getpid())          # PROCESS_QUERY_INFORMATION | PROCESS_VM_READ
        if not h:
            return float("nan")
        f = k32.K32GetProcessMemoryInfo
        f.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        ok = f(h, ctypes.byref(pmc), pmc.cb)
        k32.CloseHandle(h)
        return float(pmc.PeakWorkingSetSize) / 1e6 if ok else float("nan")
    except Exception:
        return float("nan")


# ================================================================ 数据
def load_splits():
    with open(C.SPLITS_JSON, encoding="utf-8") as fh:
        return json.load(fh)


def feature_spec(columns):
    """137 列特征 = 特征表去掉 8 个不作特征的列；其中 4 列是字符串。顺序就是特征表里的列顺序。"""
    feats = [c for c in columns if c not in EXCLUDE]
    numeric = [c for c in feats if c not in STRINGS]
    strings = [c for c in STRINGS if c in feats]
    return numeric, strings


def read_split(name, numeric, strings, extra=()):
    """只读这一份的行（parquet 里直接筛掉别的份），读完按 caseid、t_sec 稳定排序。"""
    cols = list(dict.fromkeys(["caseid", "subjectid", "t_sec", "split", "y"] + list(extra) + numeric + strings))
    df = pd.read_parquet(C.FEATURES_PARQUET, columns=cols, filters=[("split", "==", name)])
    return df.sort_values(["caseid", "t_sec"], kind="stable").reset_index(drop=True)


def fit_preproc(tr, numeric, strings):
    """只用练习份：缺失率 ≥ 1% 的数值列 → 中位数（在 float64 上算）；字符串列 → 类别（字符串升序）。"""
    miss = {c: float(tr[c].isna().mean()) for c in numeric}
    imputed = [c for c in numeric if miss[c] >= C.P3_IMPUTE_MIN_MISSING - 1e-12]
    medians = {c: float(tr[c].astype(np.float64).median()) for c in imputed}
    cats = {c: sorted(set(tr[c].dropna().to_numpy(dtype=object).astype(str).tolist())) for c in strings}
    return {"numeric": numeric, "strings": strings, "imputed": imputed, "medians": medians,
            "categories": cats, "missing_rate": {c: miss[c] for c in imputed}}


def build_matrix(df, spec):
    """列的顺序：133 个数值特征（已填补）→ 17 个指示列（按底列先后）→ 四个字符串变量的独热列。
    逐列填进预先分配好的 float64 矩阵（比整表 astype 省一半内存，数值逐位不变）。
    练习份里没见过的类别 → 这些独热列全为 0。返回 (矩阵, 列名表, 独热列里全为 0 的行数)。"""
    numeric, strings, imputed = spec["numeric"], spec["strings"], spec["imputed"]
    cat_list = [(c, spec["categories"][c]) for c in strings]
    n_ind = len(imputed)
    n_oh = sum(len(cats) for _, cats in cat_list)
    X = np.empty((len(df), len(numeric) + n_ind + n_oh), dtype=np.float64)
    for j, c in enumerate(numeric):
        X[:, j] = df[c].to_numpy(dtype=np.float64)
    ind_cols = []
    k = len(numeric)
    for c in imputed:
        j = numeric.index(c)
        col = X[:, j]
        mask = np.isnan(col)
        X[:, k] = mask.astype(np.float64)
        ind_cols.append(c + "_isna")
        col[mask] = spec["medians"][c]
        k += 1
    oh_cols, unknown = [], 0
    for c, cats in cat_list:
        v = df[c].to_numpy(dtype=object)
        known = np.zeros(len(v), dtype=bool)
        for cat in cats:
            oh_cols.append("%s=%s" % (c, cat))
            m = (v == cat)
            known |= m
            X[:, k] = m.astype(np.float64)
            k += 1
        unknown += int((~known).sum())
    return X, numeric + ind_cols + oh_cols, unknown


def fit_model(X, y, cfg):
    from sklearn.ensemble import HistGradientBoostingClassifier
    p = dict(CONFIGS[cfg])
    p.update(C.P3_GBM_EXTRA)
    clf = HistGradientBoostingClassifier(**p)
    clf.fit(X, np.asarray(y, dtype=int))
    return clf


def apply_bundle(bundle, df):
    """按冻结时存下的预处理参数给一份数据打分（考试份只有这一条路径）。"""
    spec = {"numeric": bundle["numeric_columns"], "strings": bundle["string_columns"],
            "imputed": bundle["imputed_columns"], "medians": bundle["medians"],
            "categories": bundle["categories"]}
    X, cols, unknown = build_matrix(df, spec)
    if cols != list(bundle["column_order"]):
        raise RuntimeError("重建的列顺序与冻结时的列顺序不一致")
    return bundle["model"].predict_proba(X)[:, 1], unknown


def cohort_of(df):
    """手术数、病人数、行数、年龄小于 18 岁的手术数和病人数、年龄最小值与中位数。"""
    per = df.drop_duplicates("caseid")[["caseid", "subjectid", "age"]].astype(float)
    lt = per["age"] < 18
    return {"n_cases": int(len(per)), "n_subjects": int(per["subjectid"].nunique()), "n_rows": int(len(df)),
            "n_cases_age_lt18": int(lt.sum()), "n_subjects_age_lt18": int(per.loc[lt, "subjectid"].nunique()),
            "age_min": float(per["age"].min()), "age_median": float(per["age"].median())}


def hours_and_events(evsum, dur, rows, subjects):
    """一份的手术集合、监测小时、事件数（口径与第 2 期一致：手术按 subjectid 归份）。"""
    case_subj = rows.drop_duplicates("caseid").set_index("caseid")["subjectid"].astype(int)
    es = evsum.copy()
    es["subjectid"] = es["caseid"].map(case_subj)
    cases = set(int(x) for x in es.loc[es["subjectid"].isin(set(int(s) for s in subjects)), "caseid"])
    hours = float(sum(dur[c] for c in cases))
    return cases, hours


# ================================================================ 汇总、扫描与定线（与第 2 期同一套口径）
def summarize(results, hours_total):
    n_alarms = sum(r["n_alarms"] for r in results)
    n_true = sum(r["n_true"] for r in results)
    n_false = sum(r["n_false"] for r in results)
    n_events = sum(r["n_events"] for r in results)
    n_det = sum(r["n_detected"] for r in results)
    leads = np.array([d["lead_sec"] for r in results for d in r["detected"]], dtype=float)
    div = lambda a, b: float(a / b) if b else float("nan")
    return {
        "n_alarms": int(n_alarms), "n_true": int(n_true), "n_false": int(n_false),
        "false_alarms_per_hour": div(n_false, hours_total),
        "ppv": div(n_true, n_alarms),
        "true_per_100_alarms": div(100.0 * n_true, n_alarms),
        "n_events": int(n_events), "n_detected": int(n_det),
        "detection_rate": div(n_det, n_events),
        "median_lead_min": float(np.median(leads) / 60.0) if len(leads) else float("nan"),
        "mean_lead_min": float(np.mean(leads) / 60.0) if len(leads) else float("nan"),
        "lead_per_event_min": div(float(leads.sum() / 60.0), n_events),
        "missed_fraction": div(n_events - n_det, n_events),
    }


def run_all(groups, tau, mode):
    out = []
    for g in groups:
        r = SIM.simulate_alarms(g["t"], g["score"], g["starts"], tau, mode=mode)
        r["caseid"] = g["caseid"]
        out.append(r)
    return out


def scan_points(groups):
    """分数的 401 个分位点 ∪ {最小分数 − 1.0}（＝全部触发）。缺失分数不进扫描点。"""
    finite = np.concatenate([g["score"][np.isfinite(g["score"])] for g in groups])
    q = np.quantile(finite, np.linspace(0.0, 1.0, N_QUANTILES))
    return np.unique(np.concatenate([q, [float(finite.min() - 1.0)]])), finite


def sweep(groups, hours, mode, tag=""):
    taus, _finite = scan_points(groups)
    rows, secs = [], []
    t0 = time.time()
    for k, tau in enumerate(taus.tolist()):
        t1 = time.time()
        rows.append(summarize(run_all(groups, tau, mode), hours))
        secs.append(time.time() - t1)
        if (k + 1) % 100 == 0:
            print("      %s 已扫 %d/%d 点（%.0f 秒）" % (tag, k + 1, len(taus), time.time() - t0), flush=True)
    return taus, rows, secs


def pick_budget(taus, rows, budget):
    """误报/小时 ≤ 预算的扫描点里，抓到的事件最多；并列取误报最少；再并列取阈值最高。"""
    best_key, best = None, (None, None)
    for tau, s in zip(taus.tolist(), rows):
        if s["false_alarms_per_hour"] <= budget + 1e-9:
            key = (s["n_detected"], -s["n_false"], float(tau))
            if best_key is None or key > best_key:
                best_key, best = key, (float(tau), s)
    return best


def build_groups(df, score_col, starts_by):
    """每台手术一组：(caseid, t, score, starts)。缺失分数记 −inf（不响、也不进扫描点）。"""
    gs = []
    for cid, g in df.groupby("caseid", sort=True):
        s = g[score_col].to_numpy(dtype=float)
        gs.append({"caseid": int(cid), "t": g["t_sec"].to_numpy(dtype=np.int64),
                   "score": np.where(np.isnan(s), -np.inf, s),
                   "starts": starts_by.get(int(cid), np.empty(0, dtype=np.int64))})
    return gs


# ================================================================ 理论上界与「按现行规则抓不到」的拆法
def oracle_fixed_case(T, S, refractory_sec=None, horizon_sec=None):
    """固定不应期、零误报、能预知事件时的最大检出数（动态规划精确解，任务包 3.5 节）。"""
    ref = SIM.REFRACTORY_SEC if refractory_sec is None else refractory_sec
    hor = SIM.HORIZON_SEC if horizon_sec is None else horizon_sec
    T = np.asarray(T, dtype=np.int64)
    S = np.sort(np.asarray(S, dtype=np.int64))
    n = len(T)
    if n == 0:
        return {"n_alarms": 0, "n_detected": 0, "n_events": int(len(S)), "alarm_times": [], "event_starts": [], "leads": []}
    lo = np.searchsorted(S, T, side="right")
    hi = np.searchsorted(S, T + hor, side="right")
    cov = (hi - lo).astype(np.int64)
    nxt = np.searchsorted(T, T + ref, side="left").astype(np.int64)
    f = np.zeros(n + 1, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        best = f[i + 1]
        if cov[i] >= 1:
            best = max(best, int(cov[i]) + int(f[nxt[i]]))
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
        "n_events": n_events, "n_detected": n_det,
        "detection_rate": float(n_det / n_events) if n_events else float("nan"),
        "n_alarms": n_al, "alarms_per_hour": float(n_al / hours) if hours else float("nan"),
        "n_unalertable": int(n_events - n_det),
        "unalertable_fraction": float(1.0 - n_det / n_events) if n_events else float("nan"),
        "median_lead_min": float(np.median(leads) / 60.0) if len(leads) else float("nan"),
        "monitoring_hours": float(hours),
    }
    return summary, pd.DataFrame(per_case), all_leads


def unalertable_reasons(T, S, caught):
    """任务包 3.5 节：把理论上界没抓到的每一次事件分到恰好一类。
    no_decision_time / start_le_600 ：事件起点不晚于第 600 秒（规则 1 让警报器还没开始工作）；
    no_decision_time / no_row_in_window：起点晚于 600 秒，但 [起点−300, 起点) 里特征表一行也没有；
    refractory_gap：有判断时刻能覆盖它，理论上界的警报计划没有选它（要抓它就得在前一声的 600 秒内再响）。"""
    T = np.asarray(T, dtype=np.int64)
    S = np.sort(np.asarray(S, dtype=np.int64))
    out = []
    for s in S.tolist():
        if s in caught:
            continue
        k = int(np.searchsorted(T, s, side="left"))
        covered = k > 0 and int(T[k - 1]) >= s - SIM.HORIZON_SEC
        if covered:
            out.append((int(s), "refractory_gap", ""))
        else:
            out.append((int(s), "no_decision_time", "start_le_600" if s <= C.CANDIDATE_FIRST_SEC else "no_row_in_window"))
    return out


# ================================================================ 置信区间：按病人重抽样（任务包 3.6 节，照抄）
def bootstrap_cis(case_subject, case_hours, combos, n_boot=C.P3_BOOT_N, seed=C.P3_BOOT_SEED):
    """case_subject：按 caseid 升序、每台手术一个病人号；case_hours：同序的监测小时。
    combos：键 (mode, model, budget) → (n_false[c], n_events[c], n_detected[c], lead_case_idx, lead_sec)。"""
    subj_list = sorted(set(int(s) for s in case_subject))
    pos = {s: i for i, s in enumerate(subj_list)}
    cs = np.array([pos[int(s)] for s in case_subject], dtype=np.int64)
    n = len(subj_list)
    keys = list(combos.keys())
    K = len(keys)
    nf = np.array([combos[k][0] for k in keys], dtype=float)
    ne = np.array([combos[k][1] for k in keys], dtype=float)
    nd = np.array([combos[k][2] for k in keys], dtype=float)
    hours_arr = np.asarray(case_hours, dtype=float)
    rate = np.full((n_boot, K), np.nan)
    faph = np.full((n_boot, K), np.nan)
    med = np.full((n_boot, K), np.nan)
    rng = np.random.RandomState(seed)
    for r in range(n_boot):
        w = np.bincount(rng.randint(0, n, size=n), minlength=n)
        wc = w[cs]
        hrs = float(wc @ hours_arr)
        rate[r] = (wc @ nd.T) / (wc @ ne.T)
        faph[r] = (wc @ nf.T) / hrs if hrs else np.nan
        for j, k in enumerate(keys):
            li, ls = combos[k][3], combos[k][4]
            wl = wc[li]
            if len(ls) and wl.sum() > 0:
                med[r, j] = np.median(np.repeat(ls, wl))
    out = {}

    def put(key, name, a):
        lo, hi = np.percentile(a, [2.5, 97.5])
        out.setdefault(key, {})[name] = (float(lo), float(hi))

    for j, k in enumerate(keys):
        put(k, "detection", rate[:, j])
        put(k, "faph", faph[:, j])
        put(k, "lead", med[:, j])
    if ("fixed", MAIN, BUDGETS[0]) in keys:
        for b in BUDGETS:
            env = np.max(np.stack([rate[:, keys.index(("fixed", m, b))] for m in BASELINES], axis=1), axis=1)
            put(("fixed", "gain_vs_envelope", b), "detection",
                rate[:, keys.index(("fixed", MAIN, b))] - env)
    return out


def boot_inputs(res, index_of):
    Cc = len(index_of)
    nf, ne, nd = np.zeros(Cc), np.zeros(Cc), np.zeros(Cc)
    lead_case, lead_sec = [], []
    for r in res:
        i = index_of[r["caseid"]]
        nf[i], ne[i], nd[i] = r["n_false"], r["n_events"], r["n_detected"]
        for d in r["detected"]:
            lead_case.append(i)
            lead_sec.append(d["lead_sec"])
    return nf, ne, nd, np.array(lead_case, dtype=np.int64), np.array(lead_sec, dtype=float)


# ================================================================ 写文件（内容没变就不动它）
def _commit(tmp: Path, path: Path) -> bool:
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


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ================================================================ 出图
STYLE = {
    "rule_map": ("#c0392b", "BP rule (score = -MAP 1-min mean)", "-"),
    "rule_slope": ("#2c7fb8", "Trend rule (score = -MAP 5-min slope)", "-"),
    "lr_map": ("#27ae60", "Logistic regression (MAP only)", "-"),
    "gbt_main": ("#6c3483", "Gradient-boosted trees (main model, all 137 features)", "-"),
}
LABEL_OFFSET = {"rule_map": (-16, 6), "rule_slope": (-16, -13), "lr_map": (6, 6), "gbt_main": (7, -13)}


def fmt_budget(b):
    return "%g" % float(b)


def plot_duo(curve, sweep_df, out_png, title, mode="fixed", oracle_rate=None,
             show_sweep=True, plateau=None):
    """双面板：上联检出率、下联被抓到事件的中位提前量，共用横轴「每小时误报次数」（0 到 6）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.8, 8.2), dpi=170, sharex=True,
                                   gridspec_kw={"height_ratios": [1.30, 1.00], "hspace": 0.10})
    fig.subplots_adjust(left=0.085, right=0.975, top=0.905, bottom=0.135)
    c_mode = curve[(curve["mode"] == mode) & (curve["budget"] > 0)]

    for m in MODELS4:
        color, label, ls = STYLE[m]
        lw = 2.0 if m == MAIN else 1.3
        if show_sweep and sweep_df is not None:
            d = sweep_df[(sweep_df["mode"] == mode) & (sweep_df["model"] == m)]
            d = d[["false_alarms_per_hour", "detection_rate", "median_lead_min"]].dropna(subset=["false_alarms_per_hour"])
            d = d.sort_values("false_alarms_per_hour")
            ax1.plot(d["false_alarms_per_hour"], d["detection_rate"], color=color, linewidth=0.55,
                     alpha=0.28, zorder=2, solid_capstyle="round")
            ax2.plot(d["false_alarms_per_hour"], d["median_lead_min"], color=color, linewidth=0.55,
                     alpha=0.28, zorder=2, solid_capstyle="round")
        c = c_mode[c_mode["model"] == m].sort_values("budget")
        x, y1, y2 = (c["false_alarms_per_hour"].to_numpy(dtype=float),
                     c["detection_rate"].to_numpy(dtype=float),
                     c["median_lead_min"].to_numpy(dtype=float))
        ax1.plot(x, y1, color=color, linewidth=lw, marker="o", markersize=6.2 if m == MAIN else 4.8,
                 markeredgecolor="white", markeredgewidth=0.9, zorder=6, label=label, ls=ls)
        ax2.plot(x, y2, color=color, linewidth=lw, marker="o", markersize=6.2 if m == MAIN else 4.8,
                 markeredgecolor="white", markeredgewidth=0.9, zorder=6, ls=ls)
        # 同一阈值被多个预算选中时（平台），标签合并成 "2/4/6"
        by_thr = {}
        for _, r in c.iterrows():
            by_thr.setdefault(round(float(r["threshold"]), 10), []).append(r)
        dx, dy = LABEL_OFFSET[m]
        for _thr, rs in by_thr.items():
            xi, yi = float(rs[0]["false_alarms_per_hour"]), float(rs[0]["detection_rate"])
            if np.isfinite(xi) and np.isfinite(yi):
                ax1.annotate("/".join(fmt_budget(r["budget"]) for r in rs), (xi, yi),
                             textcoords="offset points", xytext=(dx, dy), fontsize=6.3, color=color, zorder=8,
                             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.72))

    if plateau:
        for m, info in plateau.items():
            b = info["plateau_start_budget"]
            row = c_mode[(c_mode["model"] == m) & np.isclose(c_mode["budget"].astype(float), float(b))]
            if len(row) == 1:
                xi, yi = float(row["false_alarms_per_hour"].iloc[0]), float(row["detection_rate"].iloc[0])
                if np.isfinite(xi) and np.isfinite(yi):
                    ax1.scatter([xi], [yi], s=120, marker="D", facecolor="none",
                                edgecolor=STYLE[m][0], linewidth=1.2, zorder=7)

    if oracle_rate is not None and np.isfinite(oracle_rate):
        ax1.axhline(oracle_rate, color="#333333", linestyle=(0, (5, 3)), linewidth=1.2, zorder=3,
                    label="Theoretical upper bound (oracle, zero false alarms): %.1f%%" % (100 * oracle_rate))

    cp = curve[(curve["mode"] == mode) & (curve["model"] == CURRENT_PRACTICE_MODEL)]
    if len(cp) == 1:
        xi = float(cp["false_alarms_per_hour"].iloc[0])
        ax1.scatter([xi], [float(cp["detection_rate"].iloc[0])], s=210, marker="*", color="#111111",
                    edgecolor="white", linewidth=0.8, zorder=9, label="Current practice: alarm at MAP < 65")
        ax2.scatter([xi], [float(cp["median_lead_min"].iloc[0])], s=210, marker="*", color="#111111",
                    edgecolor="white", linewidth=0.8, zorder=9)

    for ax, ylab in ((ax1, "Detection rate of hypotensive events"), (ax2, "Median lead time of detected events (min)")):
        ax.scatter([0], [0], s=52, marker="o", facecolor="white", edgecolor="#555555", zorder=5)
        ax.grid(alpha=0.28, linewidth=0.7)
        ax.set_ylabel(ylab, fontsize=10)
        ax.set_xlim(left=-0.25, right=6.15)
    ax1.scatter([0], [0], s=52, marker="o", facecolor="white", edgecolor="#555555", zorder=5, label="No alarm")
    ax2.set_xlabel("False alarms per hour", fontsize=10.5)
    top = 0.80 if (oracle_rate is not None and np.isfinite(oracle_rate)) else max(0.62, 1.18 * float(c_mode["detection_rate"].max()))
    ax1.set_ylim(-0.025, top)
    ax2.set_ylim(bottom=-0.15)
    ax1.set_title(title, fontsize=9.6, pad=10)
    ax1.legend(fontsize=6.8, loc="lower right", framealpha=0.93)
    note = ("Alarm policy: score >= threshold; 600-s refractory period in the fixed policy, "
            "trigger-hold-release in the state policy; 300-s prediction horizon.")
    if show_sweep:
        note += ("\nThin lines: the whole threshold sweep (401 quantile points plus the all-alarm point). "
                 "Circles: the six budget points, numbered with the false-alarm budget in events per hour "
                 "(preview only: open diamonds mark where each curve reaches its plateau).")
    else:
        note += "\nThe six circles per model are the budget points; thresholds were frozen on the validation split."
    fig.text(0.5, 0.012, note, ha="center", va="bottom", fontsize=6.5, color="#666666", linespacing=1.45)
    fig.savefig(out_png, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# ================================================================ 主流程
def main():
    ap = argparse.ArgumentParser(description="第 3 期主模型：调参份定线、冻结、预演")
    ap.parse_args()

    t0 = time.time()
    timings = {}
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print("")
    print("=" * 74)
    print("  第 3 期 · 主模型（梯度提升树）与中心图 · 冻结之前（只碰练习份与调参份）")
    print("=" * 74)

    splits = load_splits()
    columns = __import__("pyarrow.parquet", fromlist=["parquet"]).read_schema(C.FEATURES_PARQUET).names
    numeric, strings = feature_spec(columns)
    print("  特征表 %d 列 → 特征 %d 列（数值 %d + 字符串 %d）" % (len(columns), len(numeric) + len(strings),
                                                          len(numeric), len(strings)))
    if len(columns) != 145 or len(numeric) != 133 or len(strings) != 4:
        raise SystemExit("特征列数与任务包 3.1 节对不上：%d / %d / %d" % (len(columns), len(numeric), len(strings)))

    ev = pd.read_parquet(C.EVENTS_PARQUET, columns=["caseid", "start_sec"])
    starts_by = {int(c): np.sort(g["start_sec"].to_numpy(dtype=np.int64)) for c, g in ev.groupby("caseid")}
    evsum = pd.read_csv(C.EVENT_SUMMARY_CSV)
    dur = evsum.set_index("caseid")["dur_h"].astype(float)

    # ---------------- 练习份：预处理 + 三个配置拟合
    t1 = time.time()
    tr = read_split("train", numeric, strings, extra=("age",))
    print("  练习份 %s 行（%d 台手术）" % (format(len(tr), ","), tr["caseid"].nunique()))
    spec = fit_preproc(tr, numeric, strings)
    print("  缺失率 ≥1%% 的数值列 %d 个：%s" % (len(spec["imputed"]), ", ".join(spec["imputed"])))
    coh_train = cohort_of(tr)
    cases_tr, hours_tr = hours_and_events(evsum, dur, tr, splits["train"])
    coh_train.update({"n_events": int(sum(len(starts_by.get(c, [])) for c in cases_tr)), "hours": round(hours_tr, 4)})
    y_tr = tr["y"].to_numpy(dtype=int)
    X_tr, col_order, unknown_tr = build_matrix(tr, spec)
    print("  训练矩阵 %s 行 × %d 列（数值 %d + 指示 %d + 独热 %d）"
          % (format(X_tr.shape[0], ","), X_tr.shape[1], len(spec["numeric"]), len(spec["imputed"]),
             X_tr.shape[1] - len(spec["numeric"]) - len(spec["imputed"])))
    del tr
    gc.collect()
    timings["preproc_train"] = round(time.time() - t1, 1)

    # ---------------- 调参份
    t1 = time.time()
    va = read_split("val", numeric, strings, extra=("age",))
    print("  调参份 %s 行（%d 台手术、%d 名病人）" % (format(len(va), ","), va["caseid"].nunique(), va["subjectid"].nunique()))
    X_va, col_va, unknown_va = build_matrix(va, spec)
    if col_va != col_order:
        raise SystemExit("练习份与调参份的列顺序不一致")
    cases_va, hours_val = hours_and_events(evsum, dur, va, splits["val"])
    n_events_val = int(sum(len(starts_by.get(c, [])) for c in set(va["caseid"].astype(int))))
    print("  调参份：%d 台手术、%s 监测小时、%s 次事件" % (len(cases_va), format(hours_val, ",.2f"), format(n_events_val, ",")))
    timings["preproc_val"] = round(time.time() - t1, 1)

    # ---------------- 三个配置各拟合一遍（只拟合三次，一次一次来，不要同时开）
    models, scores, fit_secs, peak = {}, {}, {}, {}
    for cfg in CONFIGS:
        t1 = time.time()
        clf = fit_model(X_tr, y_tr, cfg)
        p = clf.predict_proba(X_va)[:, 1]
        models[cfg] = clf
        scores[cfg] = p
        fit_secs[cfg] = round(time.time() - t1, 1)
        peak[cfg] = round(peak_mb(), 0)
        print("  配置 %s 拟合完成：%.1f 秒，调参份分数 %.5f–%.5f，进程峰值内存 %.0f MB"
              % (cfg, fit_secs[cfg], float(p.min()), float(p.max()), peak[cfg]), flush=True)
        gc.collect()
    timings["fits"] = fit_secs
    timings["peak_mb"] = peak

    sc = pd.DataFrame({"caseid": va["caseid"].to_numpy(), "subjectid": va["subjectid"].to_numpy(),
                       "t_sec": va["t_sec"].to_numpy(), "y": va["y"].to_numpy(dtype=int),
                       "dur_h": va["caseid"].map(dur).to_numpy(dtype=float)})
    for cfg in CONFIGS:
        sc["score_" + cfg] = np.asarray(scores[cfg], dtype=np.float64)
    sc = sc.sort_values(["caseid", "t_sec"]).reset_index(drop=True)
    va = va.sort_values(["caseid", "t_sec"]).reset_index(drop=True)

    # ---------------- 扫描：三个配置 × 两种逻辑
    groups_cfg = {cfg: build_groups(sc, "score_" + cfg, starts_by) for cfg in CONFIGS}
    sweep_rows, sweep_by, budgets_by, all_secs = [], {}, {}, []
    for mode in MODES:
        print("")
        print("  —— 警报逻辑：%s ——" % ("fixed（主分析，600 秒不应期）" if mode == "fixed" else "state（敏感性分析）"))
        for cfg in CONFIGS:
            taus, rows, secs = sweep(groups_cfg[cfg], hours_val, mode, tag="%s/%s" % (cfg, mode))
            all_secs.extend(secs)
            sweep_by[(cfg, mode)] = (taus, rows)
            budgets_by[(cfg, mode)] = {b: pick_budget(taus, rows, b) for b in BUDGETS}
            picked = set(round(v[0], 12) for v in budgets_by[(cfg, mode)].values() if v[0] is not None)
            for tau, s in zip(taus.tolist(), rows):
                row = {"config": cfg, "mode": mode, "threshold": float(tau)}
                for k in METRIC_COLS:
                    row[k] = s[k]
                row["is_budget_point"] = 1 if round(float(tau), 12) in picked else 0
                sweep_rows.append(row)
            print("    配置 %s：扫描点 %d 个；预算点 %s"
                  % (cfg, len(taus), "；".join("%s→%.4f(%.1f%%)" % (fmt_budget(b), budgets_by[(cfg, mode)][b][0],
                                                                  100 * budgets_by[(cfg, mode)][b][1]["detection_rate"])
                                              for b in BUDGETS)), flush=True)
    timings["sweep"] = round(sum(all_secs), 1)
    sw = pd.DataFrame(sweep_rows)[["config", "mode", "threshold"] + METRIC_COLS + ["is_budget_point"]]

    no_pick = [{"config": c, "mode": m, "budget": b} for c in CONFIGS for m in MODES for b in BUDGETS
               if budgets_by[(c, m)][b][0] is None]
    if no_pick:
        raise SystemExit("有预算点没有任何扫描点满足（%s）" % no_pick[:3])

    # ---------------- 选配置（任务包 3.4）
    def sel_score(cfg):
        got = [budgets_by[(cfg, "fixed")][b][1]["n_detected"] for b in BUDGETS]
        b2 = budgets_by[(cfg, "fixed")][2][1]
        return (int(sum(got)), int(b2["n_detected"]), int(b2["n_false"]))

    order = ["A", "B", "C"]
    ranked = sorted(CONFIGS, key=lambda c: (-sel_score(c)[0], -sel_score(c)[1], sel_score(c)[2], order.index(c)))
    elected = ranked[0]
    selection = {c: {"sum_detected": sel_score(c)[0], "detected_b2": sel_score(c)[1]} for c in CONFIGS}
    print("")
    print("  选配置：选择分数（固定型六个预算的检出数之和）A=%d B=%d C=%d → 当选 %s"
          % (sel_score("A")[0], sel_score("B")[0], sel_score("C")[0], elected))

    # ---------------- 冻结：保存模型 + 预处理参数
    t1 = time.time()
    model = models[elected]
    del X_tr
    gc.collect()
    bundle = {
        "model": model, "config": elected, "params": dict(CONFIGS[elected]),
        "numeric_columns": list(spec["numeric"]), "imputed_columns": list(spec["imputed"]),
        "medians": {k: float(v) for k, v in spec["medians"].items()},
        "indicator_columns": [c + "_isna" for c in spec["imputed"]],
        "string_columns": list(spec["strings"]),
        "categories": {k: [str(x) for x in v] for k, v in spec["categories"].items()},
        "column_order": list(col_order),
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "train_rows": int(len(y_tr)),
        "sklearn_version": __import__("sklearn").__version__,
        "note": "HistGradientBoostingClassifier；预处理=练习份中位数填补+指示列+练习份类别独热（第 3 期任务包 3.1）",
    }
    job_path = C.P3_MODEL_FILE
    job_tmp = job_path.with_name(job_path.stem + ".__tmp__.joblib")
    joblib.dump(bundle, job_tmp)
    job_tmp.replace(job_path)
    model_sha = sha256_file(job_path)
    sc["score_gbt"] = np.asarray(scores[elected], dtype=np.float64)
    print("  模型已冻结 → %s（sha256 %s…）" % (job_path.name, model_sha[:12]))
    timings["freeze"] = round(time.time() - t1, 1)

    # ---------------- 阈值：主模型来自刚才的扫描；三个对照直接从第 2 期的曲线表抄
    cv2 = pd.read_csv(C.RESULTS_DIR / "phase2_curve_val.csv")
    thresholds = {m: {} for m in MODES}
    for mode in MODES:
        thresholds[mode][MAIN] = {fmt_budget(b): float(budgets_by[(elected, mode)][b][0]) for b in BUDGETS}
        for m in BASELINES:
            row = cv2[(cv2["mode"] == mode) & (cv2["model"] == m)]
            thresholds[mode][m] = {fmt_budget(b): float(row[np.isclose(row["budget"].astype(float), float(b), atol=1e-9)]["threshold"].iloc[0])
                                   for b in BUDGETS}

    # ---------------- 分数表
    t1 = time.time()
    score_cols = ["caseid", "subjectid", "t_sec", "y", "dur_h"] + ["score_" + c for c in CONFIGS] + ["score_gbt"]
    sc_out = sc[score_cols].copy()
    for c in ["score_A", "score_B", "score_C", "score_gbt"]:
        sc_out[c] = sc_out[c].astype(np.float64)
    write_parquet_if_changed(sc_out, C.RESULTS_DIR / "phase3_scores_val.parquet")
    write_parquet_if_changed(sw, C.RESULTS_DIR / "phase3_sweep_val.parquet")
    print("  分数表、扫描表已写出")
    timings["write_scores"] = round(time.time() - t1, 1)

    # ---------------- 曲线表、逐病例、逐事件（主模型现算；三个对照原样抄）
    t1 = time.time()
    groups_main = groups_cfg[elected]
    curve_rows, pc_rows, lead_rows = [], [], []
    res_val = {}
    for mode in MODES:
        for b in BUDGETS:
            tau = float(budgets_by[(elected, mode)][b][0])
            res = run_all(groups_main, tau, mode)
            summ = budgets_by[(elected, mode)][b][1]
            curve_rows.append({"mode": mode, "model": MAIN, "budget": float(b), "threshold": tau,
                               **{k: summ[k] for k in METRIC_COLS}})
            for r in res:
                pc_rows.append({"mode": mode, "model": MAIN, "budget": float(b), "caseid": r["caseid"],
                                "n_alarms": r["n_alarms"], "n_true": r["n_true"], "n_false": r["n_false"],
                                "n_events": r["n_events"], "n_detected": r["n_detected"]})
                for d in r["detected"]:
                    lead_rows.append({"mode": mode, "model": MAIN, "budget": float(b), "caseid": r["caseid"],
                                      "event_start_sec": d["event_start_sec"], "alarm_t_sec": d["alarm_t_sec"],
                                      "lead_sec": d["lead_sec"]})
            res_val[(mode, MAIN, float(b))] = (tau, res, summ)

    # 三个对照：36 行从第 2 期原样抄（曲线表、逐病例表、提前量表各抄一遍）；
    # 同时在内存里按第 2 期的分数与阈值重算一遍，供包络、置信区间和自检使用（不写文件）。
    sb = pd.read_parquet(C.RESULTS_DIR / "phase2_scores_val.parquet").sort_values(["caseid", "t_sec"]).reset_index(drop=True)
    groups_base = {m: build_groups(sb, SCORE_COLS[m], starts_by) for m in BASELINES}
    for mode in MODES:
        for m in BASELINES:
            for b in BUDGETS:
                tau = thresholds[mode][m][fmt_budget(b)]
                res = run_all(groups_base[m], tau, mode)
                res_val[(mode, m, float(b))] = (tau, res, summarize(res, hours_val))

    base_curve = cv2[cv2["model"].isin(BASELINES)].copy()
    for _, r in base_curve.iterrows():
        curve_rows.append({"mode": r["mode"], "model": r["model"], "budget": float(r["budget"]),
                           "threshold": float(r["threshold"]), **{k: float(r[k]) for k in METRIC_COLS}})
    pc2 = pd.read_parquet(C.RESULTS_DIR / "phase2_per_case_val.parquet")
    ld2 = pd.read_parquet(C.RESULTS_DIR / "phase2_leads_val.parquet")
    pc_base = pc2[pc2["model"].isin(BASELINES)].copy()
    ld_base = ld2[ld2["model"].isin(BASELINES)].copy()
    for _, r in pc_base.iterrows():
        pc_rows.append({"mode": str(r["mode"]), "model": str(r["model"]), "budget": float(r["budget"]),
                        "caseid": int(r["caseid"]), "n_alarms": int(r["n_alarms"]), "n_true": int(r["n_true"]),
                        "n_false": int(r["n_false"]), "n_events": int(r["n_events"]),
                        "n_detected": int(r["n_detected"])})
    for _, r in ld_base.iterrows():
        lead_rows.append({k: (float(r[k]) if k == "budget" else (r[k] if k == "mode" or k == "model" else int(r[k])))
                          for k in ["mode", "model", "budget", "caseid", "event_start_sec", "alarm_t_sec", "lead_sec"]})

    # 不报警：六行（mode 记 fixed）
    for b in BUDGETS:
        curve_rows.append({"mode": "fixed", "model": "no_alarm", "budget": float(b), "threshold": np.nan,
                           "false_alarms_per_hour": 0.0, "n_alarms": 0, "n_true": 0, "n_false": 0,
                           "ppv": np.nan, "true_per_100_alarms": np.nan, "n_events": n_events_val,
                           "n_detected": 0, "detection_rate": 0.0, "median_lead_min": np.nan,
                           "mean_lead_min": np.nan, "lead_per_event_min": np.nan, "missed_fraction": 1.0})

    # 「现状」点：只算固定型（D17）。分数用血压规则那一列（−MAP_w60_mean），不是主模型的分数
    cp_res = run_all(groups_base["rule_map"], CURRENT_PRACTICE_THRESHOLD, "fixed")
    cp_summ = summarize(cp_res, hours_val)
    curve_rows.append({"mode": "fixed", "model": CURRENT_PRACTICE_MODEL, "budget": -1.0,
                       "threshold": CURRENT_PRACTICE_THRESHOLD, **{k: cp_summ[k] for k in METRIC_COLS}})
    res_val[("fixed", CURRENT_PRACTICE_MODEL, -1.0)] = (CURRENT_PRACTICE_THRESHOLD, cp_res, cp_summ)
    print("  现状点（阈值 −65，固定型）：%.2f 次误报/小时，检出 %.1f%%，中位提前 %.2f 分"
          % (cp_summ["false_alarms_per_hour"], 100 * cp_summ["detection_rate"], cp_summ["median_lead_min"]))

    cv = pd.DataFrame(curve_rows)[["mode", "model", "budget", "threshold"] + METRIC_COLS]
    om = {m: i for i, m in enumerate(MODES)}
    od = {m: i for i, m in enumerate(MODELS4 + ["no_alarm", CURRENT_PRACTICE_MODEL])}
    cv["_om"], cv["_od"] = cv["mode"].map(om), cv["model"].map(od)
    cv = cv.sort_values(["_om", "_od", "budget"]).drop(columns=["_om", "_od"]).reset_index(drop=True)
    for c in ["budget", "threshold"] + METRIC_COLS:
        cv[c] = cv[c].astype(np.float64)

    pc = pd.DataFrame(pc_rows)[["mode", "model", "budget", "caseid", "n_alarms", "n_true", "n_false", "n_events", "n_detected"]]
    pc["budget"] = pc["budget"].astype(np.float64)
    for c in ["caseid", "n_alarms", "n_true", "n_false", "n_events", "n_detected"]:
        pc[c] = pc[c].astype(np.int64)
    od2 = {m: i for i, m in enumerate(MODELS4)}
    pc["_om"], pc["_od"] = pc["mode"].map(om), pc["model"].map(od2)
    pc = pc.sort_values(["_om", "_od", "budget", "caseid"]).drop(columns=["_om", "_od"]).reset_index(drop=True)

    ld = pd.DataFrame(lead_rows)[["mode", "model", "budget", "caseid", "event_start_sec", "alarm_t_sec", "lead_sec"]]
    ld["budget"] = ld["budget"].astype(np.float64)
    for c in ["caseid", "event_start_sec", "alarm_t_sec", "lead_sec"]:
        ld[c] = ld[c].astype(np.int64)
    ld["_om"], ld["_od"] = ld["mode"].map(om), ld["model"].map(od2)
    ld = ld.sort_values(["_om", "_od", "budget", "caseid", "event_start_sec"]).drop(columns=["_om", "_od"]).reset_index(drop=True)

    write_csv_if_changed(cv, C.RESULTS_DIR / "phase3_curve_val.csv")
    write_parquet_if_changed(pc, C.RESULTS_DIR / "phase3_per_case_val.parquet")
    write_parquet_if_changed(ld, C.RESULTS_DIR / "phase3_leads_val.parquet")
    print("  曲线表 %d 行、逐病例 %d 行、提前量 %d 行已写出" % (len(cv), len(pc), len(ld)))
    timings["tables"] = round(time.time() - t1, 1)

    # ---------------- 抄过来的三个对照：逐病例、逐事件也要与现场重算一致
    t1 = time.time()
    b2bad = []
    for (mode, model, b), (_tau, res, _summ) in res_val.items():
        if model not in BASELINES:
            continue
        q = pc[(pc["mode"] == mode) & (pc["model"] == model) & np.isclose(pc["budget"], b)].set_index("caseid")
        for r in res:
            if r["caseid"] not in q.index:
                b2bad.append({"why": "缺病例", "caseid": r["caseid"]})
                continue
            row = q.loc[r["caseid"]]
            if (int(row["n_alarms"]) != r["n_alarms"] or int(row["n_true"]) != r["n_true"]
                    or int(row["n_false"]) != r["n_false"] or int(row["n_events"]) != r["n_events"]
                    or int(row["n_detected"]) != r["n_detected"]):
                b2bad.append({"why": "计数不一致", "mode": mode, "model": model, "budget": b, "caseid": r["caseid"]})
        mine = sorted((r["caseid"], d["event_start_sec"], d["alarm_t_sec"], d["lead_sec"]) for r in res for d in r["detected"])
        tl = ld[(ld["mode"] == mode) & (ld["model"] == model) & np.isclose(ld["budget"], b)]
        theirs = sorted((int(c), int(s), int(a), int(x)) for c, s, a, x in
                        zip(tl["caseid"], tl["event_start_sec"], tl["alarm_t_sec"], tl["lead_sec"])) if len(tl) else []
        if mine != theirs:
            b2bad.append({"why": "提前量表不一致", "mode": mode, "model": model, "budget": b,
                          "只在重算": len(mine), "只在表里": len(theirs)})
    check("B2", "三个对照的逐病例（36 × 538）与逐事件表与现场重算一致", not b2bad,
          {"不一致": b2bad[:6], "条数": len(b2bad)}, quiet=True)
    timings["check_baseline"] = round(time.time() - t1, 1)

    # ---------------- 理论上界与拆法（调参份）
    t1 = time.time()
    oracle, _oracle_pc, _oracle_leads = build_oracle(groups_main, hours_val)
    # 「已抓到」必须逐病例算：事件起点是「距记录开始的秒数」，不同病例之间会撞车
    urows = []
    for g in groups_main:
        caught_g = set(oracle_fixed_case(g["t"], g["starts"])["event_starts"])
        urows.extend((g["caseid"], s, r1, r2) for (s, r1, r2) in unalertable_reasons(g["t"], g["starts"], caught_g))
    unl = {
        "n_events": int(oracle["n_events"]), "n_detected_oracle": int(oracle["n_detected"]),
        "n_unalertable": int(oracle["n_events"] - oracle["n_detected"]),
        "n_no_decision_time": int(sum(1 for x in urows if x[2] == "no_decision_time")),
        "n_start_le_600": int(sum(1 for x in urows if x[3] == "start_le_600")),
        "n_no_row_in_window": int(sum(1 for x in urows if x[3] == "no_row_in_window")),
        "n_refractory_gap": int(sum(1 for x in urows if x[2] == "refractory_gap")),
        "n_alertable": int(oracle["n_events"] - sum(1 for x in urows if x[2] == "no_decision_time")),
    }
    ue = pd.DataFrame(urows, columns=["caseid", "event_start_sec", "reason", "sub_reason"])
    ue["caseid"] = ue["caseid"].astype(np.int64)
    ue["event_start_sec"] = ue["event_start_sec"].astype(np.int64)
    write_json_if_changed(unl, C.RESULTS_DIR / "phase3_unalertable_val.json")
    write_parquet_if_changed(ue, C.RESULTS_DIR / "phase3_unalertable_per_event_val.parquet")
    print("  理论上界：%s / %s（%.1f%%）；按现行规则抓不到 %s 次 = %s（600 秒前）+ %s（窗内无判断时刻）+ %s（不应期缝）"
          % (format(unl["n_detected_oracle"], ","), format(unl["n_events"], ","), 100 * oracle["detection_rate"],
             format(unl["n_unalertable"], ","), format(unl["n_start_le_600"], ","),
             format(unl["n_no_row_in_window"], ","), format(unl["n_refractory_gap"], ",")))
    timings["oracle"] = round(time.time() - t1, 1)

    # ---------------- 平台点
    plateau = {}
    for m in MODELS4:
        if m == MAIN:
            d = sweep_by[(elected, "fixed")]
            plateau_n = max(int(s["n_detected"]) for s in d[1])
            picks = [budgets_by[(elected, "fixed")][b][1]["n_detected"] for b in BUDGETS]
            all_thr = float(min(d[0]))
        else:
            d2 = pd.read_parquet(C.RESULTS_DIR / "phase2_sweep_val.parquet")
            d2 = d2[(d2["mode"] == "fixed") & (d2["model"] == m)]
            plateau_n = int(d2["n_detected"].max())
            picks = [int(cv2[(cv2["mode"] == "fixed") & (cv2["model"] == m)
                             & np.isclose(cv2["budget"].astype(float), float(b), atol=1e-9)]["n_detected"].iloc[0])
                     for b in BUDGETS]
            all_thr = float(d2["threshold"].min())
        start_b = next(b for b in BUDGETS if picks[BUDGETS.index(b)] == plateau_n)
        plateau[m] = {"plateau_n_detected": int(plateau_n), "plateau_start_budget": float(start_b),
                      "all_trigger_threshold": all_thr}
    print("  平台点：%s" % "；".join("%s 从预算 %s 起（%d 次）" % (m, fmt_budget(plateau[m]["plateau_start_budget"]),
                                                        plateau[m]["plateau_n_detected"]) for m in MODELS4))

    # ---------------- 置信区间（调参份）
    t1 = time.time()
    order_val = sorted(int(c) for c in set(va["caseid"].tolist()))
    idx_val = {c: i for i, c in enumerate(order_val)}
    case_subj = va.drop_duplicates("caseid").set_index("caseid")["subjectid"].astype(int)
    combos = {}
    for (mode, model, b), (_tau, res, _summ) in res_val.items():
        combos[(mode, model, float(b))] = boot_inputs(res, idx_val)
    cis = bootstrap_cis([int(case_subj[c]) for c in order_val], [float(dur[c]) for c in order_val], combos)
    point = {k: (v[2]["detection_rate"], v[2]["false_alarms_per_hour"], v[2]["median_lead_min"])
             for k, v in res_val.items()}
    env_val = {b: max(res_val[("fixed", m, float(b))][2]["detection_rate"] for m in BASELINES) for b in BUDGETS}
    main_val = {b: res_val[("fixed", MAIN, float(b))][2]["detection_rate"] for b in BUDGETS}
    boot_rows = []
    for (mode, model, b), _v in res_val.items():
        ci = cis[(mode, model, b)]
        dr, fa, ml = point[(mode, model, b)]
        boot_rows.append({"split": "val", "mode": mode, "model": model, "budget": float(b),
                          "n_boot": C.P3_BOOT_N, "seed": C.P3_BOOT_SEED,
                          "detection_rate": dr, "detection_lo": ci["detection"][0], "detection_hi": ci["detection"][1],
                          "false_alarms_per_hour": fa, "faph_lo": ci["faph"][0], "faph_hi": ci["faph"][1],
                          "median_lead_min": ml, "lead_lo": ci["lead"][0], "lead_hi": ci["lead"][1]})
    for b in BUDGETS:
        ci = cis[("fixed", "gain_vs_envelope", float(b))]
        boot_rows.append({"split": "val", "mode": "fixed", "model": "gain_vs_envelope", "budget": float(b),
                          "n_boot": C.P3_BOOT_N, "seed": C.P3_BOOT_SEED,
                          "detection_rate": main_val[b] - env_val[b], "detection_lo": ci["detection"][0],
                          "detection_hi": ci["detection"][1], "false_alarms_per_hour": np.nan,
                          "faph_lo": np.nan, "faph_hi": np.nan, "median_lead_min": np.nan,
                          "lead_lo": np.nan, "lead_hi": np.nan})
    boot = pd.DataFrame(boot_rows)[["split", "mode", "model", "budget", "n_boot", "seed",
                                    "detection_rate", "detection_lo", "detection_hi",
                                    "false_alarms_per_hour", "faph_lo", "faph_hi",
                                    "median_lead_min", "lead_lo", "lead_hi"]]
    boot["budget"] = boot["budget"].astype(np.float64)
    write_csv_if_changed(boot, C.RESULTS_DIR / "phase3_bootstrap_val.csv")
    print("  置信区间：%d 行（1000 次按病人重抽样）" % len(boot))
    timings["bootstrap"] = round(time.time() - t1, 1)

    # ---------------- 预演图（三个对照用第 2 期的完整扫描轨迹，主模型用当选配置的轨迹）
    t1 = time.time()
    sw2 = pd.read_parquet(C.RESULTS_DIR / "phase2_sweep_val.parquet")
    sw_plot = pd.concat([
        sw2[sw2["model"].isin(BASELINES)][["mode", "model", "threshold", "false_alarms_per_hour",
                                           "detection_rate", "median_lead_min"]],
        sw[(sw["config"] == elected) & (sw["mode"] == "fixed")].assign(model=MAIN)[
            ["mode", "model", "threshold", "false_alarms_per_hour", "detection_rate", "median_lead_min"]],
        sw[(sw["config"] == elected) & (sw["mode"] == "state")].assign(model=MAIN)[
            ["mode", "model", "threshold", "false_alarms_per_hour", "detection_rate", "median_lead_min"]],
    ], ignore_index=True)
    plot_duo(cv, sw_plot, C.RESULTS_DIR / "fig_phase3_val_preview.png",
             "Validation split (preview): cost curve of the main model against the three baselines",
             mode="fixed", oracle_rate=oracle["detection_rate"], show_sweep=True, plateau=plateau)
    timings["figure"] = round(time.time() - t1, 1)

    # ---------------- 冻结清单（写完即冻结）
    frozen = {
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model_sha256": model_sha,
        "selected_config": elected,
        "selection": selection,
        "thresholds": thresholds,
        "plateau": plateau,
        "val": {"hours": round(hours_val, 4), "n_cases": int(va["caseid"].nunique()), "n_events": int(n_events_val),
                "detection_rate_b2": float(main_val[2.0]), "envelope_b2": float(env_val[2.0])},
        "cohort": {"train": coh_train, "val": dict(cohort_of(va), n_events=int(n_events_val), hours=round(hours_val, 4))},
    }
    write_json_if_changed(frozen, C.P3_FROZEN_JSON)
    print("  冻结清单已写出 → results/phase3_frozen.json（frozen_at %s）" % frozen["frozen_at"])

    # ---------------- 自检
    print("")
    print("  自检：")
    for c in [x for x in CHECKS if x.get("quiet")]:
        print("  [%s] %-5s %s" % ("PASS" if c["passed"] else "FAIL", c["check"], c["name"]))
        print("         " + json.dumps(c["detail"], ensure_ascii=False, default=str)[:900])
    test_subj = set(int(s) for s in splits["test"])
    check("T1", "考试份没被碰：调参份的病人一个都不属于考试份",
          not (set(va["subjectid"].astype(int)) & test_subj),
          {"调参份病人数": int(va["subjectid"].nunique()), "与考试份病人重合": len(set(va["subjectid"].astype(int)) & test_subj)})
    check("S3", "缺失率 ≥1% 的数值列正好是体温 16 列加 asa（17 列）",
          spec["imputed"] == ["asa"] + ["BT_w%d_%s" % (w, s) for w in (60, 180, 300, 600) for s in ("mean", "min", "std", "slope")],
          {"填补列": spec["imputed"], "缺失率": {k: round(v, 4) for k, v in spec["missing_rate"].items()}})
    check("M0", "矩阵列数 = 133 数值 + 17 指示 + 20 独热 = 170", X_va.shape[1] == 170,
          {"列数": int(X_va.shape[1]), "数值": len(spec["numeric"]), "指示": len(spec["imputed"]),
           "独热": int(X_va.shape[1] - len(spec["numeric"]) - len(spec["imputed"])),
           "练习份没见过的类别（行）": int(unknown_tr), "调参份": int(unknown_va)})
    reloaded = joblib.load(job_path)
    p_reload, _unk = apply_bundle(reloaded, va)
    gap_l1 = float(np.max(np.abs(p_reload - sc["score_gbt"].to_numpy(dtype=float))))
    check("L1", "从磁盘读回冻结的模型、按存下的预处理参数给调参份重新打分，与分数表逐位一致",
          gap_l1 <= 1e-12, {"最大绝对差": gap_l1, "模型文件": job_path.name, "sha256": model_sha,
                            "列顺序一致": list(reloaded["column_order"]) == list(col_order)})
    # 三个对照：抄过来的表与现场重算的结果必须一致（不一致说明第 2 期的表被改过）
    base_gap = []
    for (mode, model, b), (tau, _res, summ) in res_val.items():
        if model not in BASELINES:
            continue
        row = cv[(cv["mode"] == mode) & (cv["model"] == model) & np.isclose(cv["budget"], b)]
        if len(row) != 1:
            base_gap.append({"mode": mode, "model": model, "budget": b, "why": "行数不对"})
            continue
        d = {k: (float(row.iloc[0][k]), float(summ[k])) for k in METRIC_COLS
             if not (np.isnan(row.iloc[0][k]) and np.isnan(summ[k])) and abs(float(row.iloc[0][k]) - float(summ[k])) > 1e-6 * max(1.0, abs(float(summ[k])))}
        if d:
            base_gap.append({"mode": mode, "model": model, "budget": b, "不一致": d})
    check("B1", "三个对照的 36 行与第 2 期原样一致（现场按第 2 期分数与阈值重算）", not base_gap,
          {"不一致": base_gap[:5], "行数": 36})
    mono = {}
    for cfg in CONFIGS:
        seq = [budgets_by[(cfg, "fixed")][b][1]["n_detected"] for b in BUDGETS]
        mono[cfg] = seq
    check("C0b", "固定型下六个预算的检出数随预算放宽单调不降",
          all(all(mono[c][i + 1] >= mono[c][i] for i in range(len(BUDGETS) - 1)) for c in CONFIGS), {"检出数": mono})
    over = []
    for mode in MODES:
        for cfg in CONFIGS:
            for b in BUDGETS:
                if budgets_by[(cfg, mode)][b][1]["false_alarms_per_hour"] > b + 1e-9:
                    over.append([mode, cfg, fmt_budget(b)])
    check("C0", "每个（逻辑, 配置, 预算）的实际误报/小时都不超过预算", not over, {"超预算": over})
    ident = (unl["n_unalertable"] == unl["n_no_decision_time"] + unl["n_refractory_gap"] == unl["n_events"] - unl["n_detected_oracle"]
             and unl["n_no_decision_time"] == unl["n_start_le_600"] + unl["n_no_row_in_window"]
             and unl["n_alertable"] == unl["n_events"] - unl["n_no_decision_time"])
    check("O2", "拆法的恒等式成立", bool(ident), unl)
    check("O3", "主模型在预算 2 抓到的事件数不超过理论上界", res_val[("fixed", MAIN, 2.0)][2]["n_detected"] <= oracle["n_detected"],
          {"主模型": int(res_val[("fixed", MAIN, 2.0)][2]["n_detected"]), "理论上界": int(oracle["n_detected"])})
    gaps = {}
    for mode in MODES:
        for cfg in CONFIGS:
            t = np.sort(sweep_by[(cfg, mode)][0])
            gaps["%s|%s" % (mode, cfg)] = float(np.min(np.diff(t))) if len(t) > 1 else float("nan")
    check("Q1", "六条扫描轨迹的扫描点齐全且升序（401 个分位点 ∪ 全部触发）",
          all(len(sweep_by[(c, m)][0]) >= 300 and gaps["%s|%s" % (m, c)] > 1e-12 for m in MODES for c in CONFIGS),
          {"每点": {k: int(len(sweep_by[(k.split('|')[1], k.split('|')[0])][0])) for k in gaps},
           "最小间隔": {k: v for k, v in gaps.items()}})
    png = (C.RESULTS_DIR / "fig_phase3_val_preview.png")
    png_ok = png.exists() and png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    check("G6", "预演图存在且是有效的 PNG", png_ok, {"文件": png.name, "字节数": int(png.stat().st_size) if png.exists() else 0})

    elapsed = time.time() - t0
    payload = {
        "version": "V1.0 (2026-11-27)",
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "selected_config": elected, "selection": selection,
        "val": {"hours": round(hours_val, 4), "n_cases": int(va["caseid"].nunique()), "n_events": int(n_events_val),
                "n_rows": int(len(va))},
        "matrix": {"n_columns": int(X_va.shape[1]), "numeric": len(spec["numeric"]),
                   "indicators": len(spec["imputed"]), "one_hot": int(X_va.shape[1] - len(spec["numeric"]) - len(spec["imputed"])),
                   "unknown_rows_val": int(unknown_va), "unknown_rows_train": int(unknown_tr)},
        "imputed": spec["imputed"], "medians": spec["medians"],
        "budget_points": [{"config": c, "mode": m, "budget": float(b),
                           "threshold": float(budgets_by[(c, m)][b][0]),
                           "detection_rate": float(budgets_by[(c, m)][b][1]["detection_rate"]),
                           "false_alarms_per_hour": float(budgets_by[(c, m)][b][1]["false_alarms_per_hour"])}
                          for c in CONFIGS for m in MODES for b in BUDGETS],
        "oracle": oracle, "unalertable": unl,
        "seconds_per_sweep_point": {"mean": float(np.mean(all_secs)), "max": float(np.max(all_secs)),
                                    "n_points": int(len(all_secs))},
        "timings": timings, "gates": [{k: v for k, v in c.items() if k != "quiet"} for c in CHECKS],
        "all_passed": all(c["passed"] for c in CHECKS),
        "elapsed_seconds": round(elapsed, 1), "cwd": str(Path.cwd()),
    }
    write_json_if_changed(payload, C.REPORTS_DIR / "phase3_checks.json")

    # ---------------- 打印两张表
    for mode in MODES:
        print("")
        print("  —— %s ——" % ("固定型（主分析）" if mode == "fixed" else "状态型（敏感性分析）"))
        print("  %-11s %6s %12s %10s %9s %10s %12s %10s"
              % ("选手", "预算", "阈值", "误报/时", "检出率", "中位提前", "每事件平均", "每百声真"))
        d = cv[(cv["mode"] == mode) & (cv["model"].isin(MODELS4))]
        for _, r in d.iterrows():
            print("  %-11s %6s %12.4f %10.3f %9.3f %10.2f %12.3f %10.1f"
                  % (r["model"], fmt_budget(r["budget"]), r["threshold"], r["false_alarms_per_hour"],
                     r["detection_rate"], r["median_lead_min"], r["lead_per_event_min"], r["true_per_100_alarms"]))
    print("")
    print("  没过的自检：%s" % ([c["check"] for c in CHECKS if not c["passed"]] or "无"))
    print("  用时 %.0f 秒；拟合 %s" % (elapsed, timings["fits"]))
    return 0 if all(c["passed"] for c in CHECKS) else 1


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            if not s.isatty() and (s.encoding or "").lower().replace("-", "") != "utf8":
                s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    sys.exit(main())
