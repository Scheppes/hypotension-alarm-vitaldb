# -*- coding: utf-8 -*-
"""03 · 第 1 期自检：六道门逐条查，写 reports/phase1_checks.json。

G1 切分：一个病人只在一份里；特征表每行都在 splits.json 对应的那一份里
G2 密度：三份的事件密度都在 1.0–1.4 次每小时（整病例口径）
G3 行数：不少于 100 万行
G4 独立重算：抽样把数据截到判断时刻重算特征、用整例重算标签与审计列，逐项比对
G5 缺失：除白名单列（asa、minutes_since_anestart）外，每列缺失率低于 30%
G6 结构：标签只有 0/1、无重复 (caseid,t_sec)、时刻在 600 秒起每 30 秒的格点上、
        正例率 1%–30%、判断时刻血压不低于 65、输入窗 MAP 有效 ≥300 秒、之后还剩 ≥300 秒

另外查 E1（事件总数必须等于 config 里的 EXPECTED_TOTAL_EVENTS，全量时才判）、
E2（每例行数与时长是否合理）。

v2（第 2 期步骤 A）：G4 的独立重算改用新基线（最早 300 个有效 MAP 的中位数）并加查
MAP_valid_upto_t；G5 的白名单去掉 MAP_baseline、MAP_minus_baseline_w300。

跑法（在仓库根目录）：python src\\03_check_phase1.py
退出码 0 = 六道门全过。

注意：这里重算用的是另写的一套「朴素」代码（直接切窗口、逐行 numpy），
故意不复用 02 的向量化函数——同一份代码的两个入口不算独立。
真正独立的裁判是任务包里的 验收_第1期.py。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

RESULTS = []

# G4 比对哪些列（与验收脚本重合，另加几列扩大覆盖）
RECALC = ["MAP_w60_mean", "MAP_w300_min", "MAP_w600_std", "MAP_w600_slope",
          "HR_w600_slope", "SBP_w300_slope", "MAP_below70_sec_w600",
          "MAP_missing_frac_w600", "PP_w300_mean", "MAP_baseline",
          "MAP_minus_baseline_w300", "MAP_valid_upto_t", "MAP_w60_std", "HR_w60_mean",
          "ETCO2_w300_slope", "SPO2_w180_min", "BT_w600_mean"]


def gate(code, name, ok, detail):
    RESULTS.append({"gate": code, "name": name, "passed": bool(ok), "detail": detail})
    print("  [%s] %-4s %s%s" % ("PASS" if ok else "FAIL", code, name, "" if ok else "   <-- 没过"))
    print("         " + json.dumps(detail, ensure_ascii=False, default=str)[:1500])
    return bool(ok)


# ---------------------------------------------------------------- 朴素实现（与 02 无关）
def naive_event_starts(sec, mbp):
    low = (~np.isnan(mbp)) & (mbp < C.HYPOTENSION_THRESHOLD_MMHG)
    out, i, n = [], 0, len(low)
    while i < n:
        if low[i]:
            j = i
            while j < n and low[j]:
                j += 1
            if j - i >= C.EVENT_MIN_DURATION_SEC:
                out.append(int(sec[i]))
            i = j
        else:
            i += 1
    return np.array(out, dtype=np.int64)


def naive_window(df, t, w):
    return df[(df["sec"] >= t - w + 1) & (df["sec"] <= t)]


def naive_stat(df, t, w, col, kind, min_points=None):
    min_points = C.MIN_POINTS_IN_WINDOW if min_points is None else min_points
    sub = naive_window(df, t, w)
    x = sub[col].to_numpy(dtype=float)
    ok = ~np.isnan(x)
    if ok.sum() < min_points:
        return np.nan
    if kind == "mean":
        return float(x[ok].mean())
    if kind == "min":
        return float(x[ok].min())
    if kind == "max":
        return float(x[ok].max())
    if kind == "std":
        return float(x[ok].std(ddof=1))
    if kind == "slope":
        return float(np.polyfit(sub["sec"].to_numpy(dtype=float)[ok], x[ok], 1)[0] * C.SLOPE_TO_PER_MINUTE)
    raise ValueError(kind)


def naive_pp(df, t, w, kind):
    sub = naive_window(df, t, w)
    sbp = sub["ART_SBP"].to_numpy(dtype=float)
    dbp = sub["ART_DBP"].to_numpy(dtype=float)
    ok = ~np.isnan(sbp) & ~np.isnan(dbp)
    if ok.sum() < C.MIN_POINTS_IN_WINDOW:
        return np.nan
    pp = sbp[ok] - dbp[ok]
    return float(pp.mean()) if kind == "mean" else float(pp.std(ddof=1))


def naive_valid_upto(df):
    """截至该行时刻（含），这个病例一共有多少个有效 MAP（第 2 期新增的 MAP_valid_upto_t）。"""
    return int(df["ART_MBP"].notna().sum())


def naive_baseline(df):
    """新定义（第 2 期步骤 A）：最早的 300 个有效 MAP 的中位数；不够 300 个则缺失。

    df 已经截到判断时刻，所以这里天然只用得到 t 之前的数据。
    """
    x = df["ART_MBP"].to_numpy(dtype=float)
    x = x[~np.isnan(x)][:C.BASELINE_EARLY_N]
    return float(np.median(x)) if len(x) >= C.BASELINE_EARLY_N else np.nan


def naive_row(df_full, t):
    starts = naive_event_starts(df_full["sec"].to_numpy(), df_full["ART_MBP"].to_numpy())
    after = starts[starts > t]
    y = int(len(after) > 0 and after[0] <= t + C.HORIZON_SEC)
    nxt = float(after[0] - t) if len(after) else np.nan
    in_event = int(np.any((starts > t - C.INPUT_WINDOW_SEC) & (starts <= t)))

    df = df_full[df_full["sec"] <= t]          # 特征只看 t 及之前
    n_upto = naive_valid_upto(df)
    base = naive_baseline(df) if n_upto >= C.BASELINE_EARLY_N else np.nan
    m300 = naive_stat(df, t, 300, "ART_MBP", "mean")
    rec = {
        "y": y, "in_event_input": in_event, "next_event_offset_sec": nxt,
        "MAP_w60_mean": naive_stat(df, t, 60, "ART_MBP", "mean"),
        "MAP_w300_min": naive_stat(df, t, 300, "ART_MBP", "min"),
        "MAP_w600_std": naive_stat(df, t, 600, "ART_MBP", "std"),
        "MAP_w600_slope": naive_stat(df, t, 600, "ART_MBP", "slope"),
        "HR_w600_slope": naive_stat(df, t, 600, "HR", "slope"),
        "SBP_w300_slope": naive_stat(df, t, 300, "ART_SBP", "slope"),
        "MAP_below70_sec_w600": float(np.sum(naive_window(df, t, 600)["ART_MBP"].to_numpy(dtype=float) < 70)),
        "MAP_missing_frac_w600": float(naive_window(df, t, 600)["ART_MBP"].isna().mean()),
        "PP_w300_mean": naive_pp(df, t, 300, "mean"),
        "MAP_baseline": base,
        "MAP_minus_baseline_w300": (m300 - base) if not (np.isnan(m300) or np.isnan(base)) else np.nan,
        "MAP_valid_upto_t": n_upto,
        "MAP_w60_std": naive_stat(df, t, 60, "ART_MBP", "std"),
        "HR_w60_mean": naive_stat(df, t, 60, "HR", "mean"),
        "ETCO2_w300_slope": naive_stat(df, t, 300, "ETCO2", "slope"),
        "SPO2_w180_min": naive_stat(df, t, 180, "PLETH_SPO2", "min"),
        "BT_w600_mean": naive_stat(df, t, 600, "BT", "mean"),
        "_map_at_t": float(df.loc[df["sec"] == t, "ART_MBP"].iloc[0]) if (df["sec"] == t).any() else np.nan,
        "_valid_in_input": int(naive_window(df, t, C.INPUT_WINDOW_SEC)["ART_MBP"].notna().sum()),
        "_seconds_left": float(df_full.loc[df_full["ART_MBP"].notna(), "sec"].max() - t),
    }
    return rec


def close(a, b, atol):
    a, b = float(a), float(b)
    if np.isnan(a) and np.isnan(b):
        return True
    if np.isnan(a) or np.isnan(b):
        return False
    return abs(a - b) <= atol + 1e-5 * abs(b)


def load_case(cid, cache):
    if cid in cache:
        return cache[cid]
    df = pd.read_csv(C.CASES_DIR / ("%d.csv" % cid))
    for col in ("ART_MBP", "ART_SBP", "ART_DBP", "HR", "PLETH_SPO2", "ETCO2", "BT"):
        if col not in df.columns:
            df[col] = np.nan
    if len(cache) > 25:
        cache.clear()
    cache[cid] = df
    return df


# ---------------------------------------------------------------- 主流程
def main():
    t0 = time.time()
    print("")
    print("=" * 70)
    print("  第 1 期自检   src/03_check_phase1.py")
    print("=" * 70)

    feat = pd.read_parquet(C.FEATURES_PARQUET)
    splits = json.loads(C.SPLITS_JSON.read_text(encoding="utf-8"))
    ev = pd.read_csv(C.EVENT_SUMMARY_CSV)
    table = pd.read_csv(C.CASES_TABLE_CSV, usecols=["caseid", "subjectid"])
    n_rows, n_cols = feat.shape
    is_full = int(feat["caseid"].nunique()) == int(len(ev))
    print("  特征表：%s 行 × %d 列（%s）" % (format(n_rows, ","), n_cols,
                                        "全量" if is_full else "小样本模式，G2/G3 不判"))

    # ---- G1
    per_subject = feat.groupby("subjectid")["split"].nunique()
    sets = {k: set(int(s) for s in splits[k]) for k in C.SPLIT_NAMES}
    overlap = {"train∩val": len(sets["train"] & sets["val"]),
               "train∩test": len(sets["train"] & sets["test"]),
               "val∩test": len(sets["val"] & sets["test"])}
    feat_sets = {k: set(feat.loc[feat["split"] == k, "subjectid"].astype(int)) for k in C.SPLIT_NAMES}
    subset_ok = all(feat_sets[k] <= sets[k] for k in C.SPLIT_NAMES)
    nowhere = len(set(feat["subjectid"].astype(int)) - (sets["train"] | sets["val"] | sets["test"]))
    gate("G1", "切分",
         int((per_subject > 1).sum()) == 0 and max(overlap.values()) == 0 and subset_ok and nowhere == 0,
         {"跨集的病人数": int((per_subject > 1).sum()), "三份两两交集": overlap,
          "每份都是 splits.json 的子集": subset_ok, "不在任何一份里的病人数": nowhere,
          "splits.json 病人数": splits["n_subjects"], "seed_used": splits["seed_used"]})

    # ---- G2 两个口径都算：(i) 全部 3,508 例；(ii) 只有行的病例（验收脚本的口径）
    def density(d):
        out = {}
        for k in C.SPLIT_NAMES:
            s = d[d["split"] == k]
            hours = float(s["dur_h"].sum())
            out[k] = {"cases": int(len(s)), "events": int(s["n_events"].sum()),
                      "hours": round(hours, 1),
                      "events_per_hour": round(float(s["n_events"].sum()) / hours, 4) if hours else None}
        return out

    subj_split = {int(s): k for k in C.SPLIT_NAMES for s in splits[k]}
    tbl = ev.merge(table, on="caseid")
    tbl["split"] = tbl["subjectid"].map(subj_split)
    dens_full = density(tbl)
    with_rows = set(feat["caseid"].astype(int).unique())
    tbl_rows = tbl[tbl["caseid"].astype(int).isin(with_rows)]
    dens_rows = density(tbl_rows)
    ok_full = all(C.EVENT_DENSITY_MIN <= v["events_per_hour"] <= C.EVENT_DENSITY_MAX
                  for v in dens_full.values())
    ok_rows = all(C.EVENT_DENSITY_MIN <= v["events_per_hour"] <= C.EVENT_DENSITY_MAX
                  for v in dens_rows.values())
    gate("G2", "密度", ok_full and (ok_rows if is_full else True),
         {"全部 3,508 例口径": {k: v["events_per_hour"] for k, v in dens_full.items()},
          "只算有行的病例口径": {k: v["events_per_hour"] for k, v in dens_rows.items()},
          "明细（全部口径）": dens_full,
          "有行的病例数": len(with_rows),
          "小样本模式：只判第一个口径": not is_full,
          "要求区间": [C.EVENT_DENSITY_MIN, C.EVENT_DENSITY_MAX]})

    # ---- G3
    gate("G3", "行数", (n_rows >= C.MIN_ROWS) if is_full else True,
         {"行数": int(n_rows), "门槛": C.MIN_ROWS, "列数": int(n_cols),
          "小样本模式不判": not is_full})

    # ---- G6 结构（全表）
    y_vals = feat["y"].to_numpy()
    y_ok = bool(np.isin(y_vals, [0, 1]).all() and not pd.isna(y_vals).any())
    dup = int(feat.duplicated(["caseid", "t_sec"]).sum())
    t = feat["t_sec"].to_numpy()
    on_grid = bool((((t - C.CANDIDATE_FIRST_SEC) % C.CANDIDATE_STEP_SEC) == 0).all()
                   and (t >= C.CANDIDATE_FIRST_SEC).all())
    pos_rate = float(feat["y"].mean())
    split_vals = sorted(feat["split"].dropna().unique().tolist())
    structural = y_ok and dup == 0 and on_grid and split_vals == sorted(C.SPLIT_NAMES)
    print("  （结构）正例率 %.4f，每份行数 %s" % (pos_rate, feat["split"].value_counts().to_dict()))

    # ---- G4 + G6 的抽样重算
    rng = np.random.RandomState(C.CHECK_SAMPLE_SEED)
    pick = set(rng.choice(n_rows, size=min(C.CHECK_SAMPLE_ROWS, n_rows), replace=False).tolist())
    for col, want, k in (("y", 1, 12), ("in_event_input", 1, 8)):
        idx = np.flatnonzero(feat[col].to_numpy() == want)
        if len(idx) > k:
            idx = rng.choice(idx, size=k, replace=False)
        pick.update(int(i) for i in idx)
    pick = sorted(pick)
    print("  （重算）抽样 %d 行" % len(pick))

    cache = {}
    bad, n_cmp, vs, ls = [], 0, [], []
    rows = feat.iloc[pick]
    for i, row in zip(pick, rows.itertuples(index=False)):
        d = row._asdict()
        cid, tt = int(d["caseid"]), int(d["t_sec"])
        df_full = load_case(cid, cache)
        ref = naive_row(df_full, tt)
        vs.append(ref["_valid_in_input"])
        ls.append(ref["_seconds_left"])
        problems = []
        for col in RECALC:
            atol = 0.02 if col.endswith("_slope") else 2e-3
            if not close(d[col], ref[col], atol):
                problems.append({"列": col, "表里": None if pd.isna(d[col]) else float(d[col]),
                                 "重算": None if np.isnan(ref[col]) else float(ref[col])})
        if int(d["y"]) != ref["y"]:
            problems.append({"列": "y", "表里": int(d["y"]), "重算": ref["y"]})
        if int(d["in_event_input"]) != ref["in_event_input"]:
            problems.append({"列": "in_event_input", "表里": int(d["in_event_input"]),
                             "重算": ref["in_event_input"]})
        if not close(d["next_event_offset_sec"], ref["next_event_offset_sec"], 0.51):
            problems.append({"列": "next_event_offset_sec",
                             "表里": d["next_event_offset_sec"], "重算": ref["next_event_offset_sec"]})
        if not np.isnan(ref["_map_at_t"]) and ref["_map_at_t"] < C.MIN_MAP_AT_T:
            problems.append({"列": "t 时刻 MAP", "值": ref["_map_at_t"], "要求": "≥65 或缺失"})
        if problems:
            bad.append({"caseid": cid, "t_sec": tt, "问题": problems})
        else:
            n_cmp += 1

    gate("G4", "独立重算", len(bad) == 0 and n_cmp > 0,
         {"抽样行数": len(pick), "全部一致的列数/行": len(RECALC), "逐项一致的行数": n_cmp,
          "有不一致的行数": len(bad), "不一致明细": bad[:10],
          "比对列": RECALC})

    # ---- G6 后半：排除规则（抽样）
    gate("G6b", "排除规则与结构", structural and all(v >= C.INPUT_MIN_VALID_SEC for v in vs)
         and all(l >= C.MIN_REMAINING_SEC for l in ls)
         and C.POSITIVE_RATE_RANGE[0] <= pos_rate <= C.POSITIVE_RATE_RANGE[1],
         {"标签只有 0/1": y_ok, "重复的 (caseid,t_sec)": dup,
          "时刻在 600 秒起每 30 秒格点": on_grid, "正例率": round(pos_rate, 4),
          "要求正例率区间": list(C.POSITIVE_RATE_RANGE),
          "split 取值": split_vals,
          "抽样行输入窗 MAP 有效秒数最小值": int(min(vs)),
          "抽样行之后剩余 MAP 有效秒数最小值": int(min(ls)),
          "每份行数": {k: int(v) for k, v in feat["split"].value_counts().items()}})

    # ---- G5 缺失率
    string_cols = set(C.STRING_BACKGROUND_COLS) | {"split"}
    check_cols = [c for c in feat.columns if c not in set(C.ID_COLS) | string_cols]
    miss = feat[check_cols].isna().mean().sort_values(ascending=False)
    over = {c: round(float(v), 4) for c, v in miss.items()
            if v > C.MAX_MISSING_RATE and c not in C.MISSING_RATE_WHITELIST}
    gate("G5", "缺失", not over,
         {"超过 30% 的列（白名单外）": over,
          "缺失最多的 10 列": {c: round(float(v), 4) for c, v in miss.head(10).items()},
          "白名单列的缺失率": {c: round(float(miss[c]), 4) for c in C.MISSING_RATE_WHITELIST
                        if c in miss.index},
          "检查的列数": len(check_cols)})

    # ---- E1 事件总数（全量时判）
    print("  （事件）逐例重算 3,508 例的低血压事件起点 …")
    case_ids = sorted(int(x) for x in ev["caseid"])
    tot_ev, mismatch = 0, []
    for cid in case_ids:
        df = pd.read_csv(C.CASES_DIR / ("%d.csv" % cid), usecols=["sec", "ART_MBP"])
        n_ev = len(naive_event_starts(df["sec"].to_numpy(), df["ART_MBP"].to_numpy(dtype=float)))
        tot_ev += n_ev
        exp = int(ev.loc[ev["caseid"] == cid, "n_events"].iloc[0])
        if n_ev != exp:
            mismatch.append({"caseid": cid, "重算": n_ev, "event_summary": exp})
    ok_e1 = (tot_ev == C.EXPECTED_TOTAL_EVENTS) if is_full else True
    gate("E1", "事件总数", ok_e1 and not mismatch,
         {"重算事件总数": int(tot_ev), "任务包给的数": C.EXPECTED_TOTAL_EVENTS,
          "是否全量": bool(is_full), "小样本模式不判": not is_full,
          "与 event_summary 不一致的病例数": len(mismatch), "前 5 例": mismatch[:5]})

    # ---- 汇总
    failed = [r["gate"] for r in RESULTS if not r["passed"]]
    summary = {
        "version": "1.0",
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rows": int(n_rows), "columns": int(n_cols),
        "cases": int(feat["caseid"].nunique()), "subjects": int(feat["subjectid"].nunique()),
        "positive_rate": round(pos_rate, 4),
        "rows_by_split": {k: int(v) for k, v in feat["split"].value_counts().items()},
        "positive_rate_by_split": {k: round(float(v), 4) for k, v in feat.groupby("split")["y"].mean().items()},
        "density_full": dens_full, "density_rows": dens_rows,
        "failed_gates": failed, "all_passed": not failed,
        "seconds": round(time.time() - t0, 1),
    }
    C.CHECKS_JSON.parent.mkdir(parents=True, exist_ok=True)
    C.CHECKS_JSON.write_text(json.dumps({"summary": summary, "gates": RESULTS},
                                        ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("")
    print("  没过的门：%s" % (failed if failed else "无"))
    print("  用时 %.0f 秒；结果写到 %s" % (time.time() - t0, C.CHECKS_JSON))
    print("")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
