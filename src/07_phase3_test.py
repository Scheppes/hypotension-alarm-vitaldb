# -*- coding: utf-8 -*-
"""07 · 第 3 期 · 考试份的唯一一次评估（全仓库唯一允许读考试份的脚本）

任务包第 4 节 B、3.8 节：
  1. 核对 models\\gbt_main.joblib 的 sha256 与冻结清单一致，不一致就停；
  2. 四个选手都只在「调参份上选好的那条线」上评估，考试份上**不做扫描**；
     两个规则选手照旧是那两列的相反数；lr_map 用冻结的 models\\lr_map.joblib（不重新拟合）；
     主模型用冻结的 models\\gbt_main.joblib；两种警报逻辑都评；
  3. 「现状」点（血压规则阈值 −65）只算固定型（D17）；
  4. 理论上界、3.5 节的拆法、3.6 节的置信区间各做一遍；
  5. 写考试份的九张表、两张图、评估记录 results\\phase3_test_record.json。

跑法（在仓库根目录）：python src\\07_phase3_test.py
**只许跑一次。** 跑完发现任何问题：停下来，原样写进报告，不许删记录、不许改模型重跑。
（--rehearse 只给执行者自己演练代码用：拿调参份走同一条路径、写临时目录，不碰考试份、不写评估记录。）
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

RECORD = C.RESULTS_DIR / "phase3_test_record.json"
if RECORD.exists():
    raise SystemExit("考试份已经评估过一次（results/phase3_test_record.json 已存在）。不许再跑；有问题写进报告，等总指挥。")


def load_train_module():
    """按文件路径加载 07_phase3_train.py（文件名以数字开头，不能直接 import）。"""
    p = Path(__file__).with_name("07_phase3_train.py")
    spec = importlib.util.spec_from_file_location("phase3_train", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = load_train_module()
BUDGETS = T.BUDGETS
MODES = T.MODES
BASELINES = T.BASELINES
MAIN = T.MAIN
MODELS4 = T.MODELS4
SCORE_COLS = T.SCORE_COLS
METRIC_COLS = T.METRIC_COLS
LR_COLS = ["MAP_w60_mean", "MAP_w60_min", "MAP_w60_std", "MAP_w60_slope",
           "MAP_w180_mean", "MAP_w180_min", "MAP_w180_std", "MAP_w180_slope",
           "MAP_w300_mean", "MAP_w300_min", "MAP_w300_std", "MAP_w300_slope",
           "MAP_w600_mean", "MAP_w600_min", "MAP_w600_std", "MAP_w600_slope",
           "MAP_w600_max", "MAP_cv_w600", "MAP_drop_from_w600",
           "MAP_below70_sec_w600", "MAP_below75_sec_w600"]


def score_split(name, bundle, lr_bundle):
    """给一份数据打四个选手的分数（考试份与演练共用同一条路径）。"""
    df = T.read_split(name, bundle["numeric_columns"], bundle["string_columns"],
                      extra=("age", "MAP_w60_mean", "MAP_w300_slope") + tuple(LR_COLS))
    df["score_rule_map"] = -df["MAP_w60_mean"].to_numpy(dtype=np.float64)
    df["score_rule_slope"] = -df["MAP_w300_slope"].to_numpy(dtype=np.float64)
    x = df[LR_COLS].to_numpy(dtype=np.float64)
    med = np.asarray(lr_bundle["median"], dtype=np.float64)
    x = np.where(np.isnan(x), med[None, :], x)
    z = (x - np.asarray(lr_bundle["mean"], dtype=np.float64)) / np.asarray(lr_bundle["std"], dtype=np.float64)
    df["score_lr_map"] = lr_bundle["model"].predict_proba(z)[:, 1]
    p, unknown = T.apply_bundle(bundle, df)
    df["score_gbt"] = p
    return df, unknown


def evaluate(split_name, suffix, out_dir, record_path=None, quiet=False):
    """一份数据的完整评估：四个选手 × 两种逻辑 × 六个冻结的预算点 + 理论上界 + 拆法 + 置信区间 + 两张图。"""
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    say = (lambda *a: None) if quiet else print

    splits = T.load_splits()
    with open(C.P3_FROZEN_JSON, encoding="utf-8") as fh:
        frozen = json.load(fh)
    frozen_sha = T.sha256_file(C.P3_FROZEN_JSON)
    model_sha = T.sha256_file(C.P3_MODEL_FILE)
    if model_sha != frozen["model_sha256"]:
        raise SystemExit("模型文件的 sha256 与冻结清单不一致（%s vs %s），停下来等总指挥。" % (model_sha[:12], frozen["model_sha256"][:12]))
    bundle = joblib.load(C.P3_MODEL_FILE)
    lr_bundle = joblib.load(C.MODELS_DIR / "lr_map.joblib")

    ev = pd.read_parquet(C.EVENTS_PARQUET, columns=["caseid", "start_sec"])
    starts_by = {int(c): np.sort(g["start_sec"].to_numpy(dtype=np.int64)) for c, g in ev.groupby("caseid")}
    evsum = pd.read_csv(C.EVENT_SUMMARY_CSV)
    dur = evsum.set_index("caseid")["dur_h"].astype(float)

    df, unknown = score_split(split_name, bundle, lr_bundle)
    cases, hours = T.hours_and_events(evsum, dur, df, splits[split_name])
    n_events = int(sum(len(starts_by.get(c, [])) for c in cases))
    dur_rows = df["caseid"].map(dur).to_numpy(dtype=float)
    say("  %s：%s 行、%d 台手术、%d 名病人、%s 次事件、%s 监测小时"
        % (split_name, format(len(df), ","), df["caseid"].nunique(), df["subjectid"].nunique(),
           format(n_events, ","), format(hours, ",.2f")))

    sc = pd.DataFrame({"caseid": df["caseid"].to_numpy(), "subjectid": df["subjectid"].to_numpy(),
                       "t_sec": df["t_sec"].to_numpy(), "y": df["y"].to_numpy(dtype=int), "dur_h": dur_rows})
    for m in MODELS4:
        sc[SCORE_COLS[m]] = df[SCORE_COLS[m]].to_numpy(dtype=np.float64)
    sc = sc.sort_values(["caseid", "t_sec"]).reset_index(drop=True)
    df = df.sort_values(["caseid", "t_sec"]).reset_index(drop=True)

    groups = {m: T.build_groups(sc, SCORE_COLS[m], starts_by) for m in MODELS4}
    cv_rows, pc_rows, ld_rows, res = [], [], [], {}
    for mode in MODES:
        for model in MODELS4:
            for b in BUDGETS:
                tau = float(frozen["thresholds"][mode][model]["%g" % float(b)])
                r = T.run_all(groups[model], tau, mode)
                summ = T.summarize(r, hours)
                cv_rows.append({"mode": mode, "model": model, "budget": float(b), "threshold": tau,
                                **{k: summ[k] for k in METRIC_COLS}})
                for x in r:
                    pc_rows.append({"mode": mode, "model": model, "budget": float(b), "caseid": x["caseid"],
                                    "n_alarms": x["n_alarms"], "n_true": x["n_true"], "n_false": x["n_false"],
                                    "n_events": x["n_events"], "n_detected": x["n_detected"]})
                    for d in x["detected"]:
                        ld_rows.append({"mode": mode, "model": model, "budget": float(b), "caseid": x["caseid"],
                                        "event_start_sec": d["event_start_sec"], "alarm_t_sec": d["alarm_t_sec"],
                                        "lead_sec": d["lead_sec"]})
                res[(mode, model, float(b))] = (tau, r, summ)

    # 「现状」：只算固定型（D17）
    cp_res = T.run_all(groups["rule_map"], T.CURRENT_PRACTICE_THRESHOLD, "fixed")
    cp_summ = T.summarize(cp_res, hours)
    cv_rows.append({"mode": "fixed", "model": T.CURRENT_PRACTICE_MODEL, "budget": -1.0,
                    "threshold": T.CURRENT_PRACTICE_THRESHOLD, **{k: cp_summ[k] for k in METRIC_COLS}})
    res[("fixed", T.CURRENT_PRACTICE_MODEL, -1.0)] = (T.CURRENT_PRACTICE_THRESHOLD, cp_res, cp_summ)
    for b in BUDGETS:
        cv_rows.append({"mode": "fixed", "model": "no_alarm", "budget": float(b), "threshold": np.nan,
                        "false_alarms_per_hour": 0.0, "n_alarms": 0, "n_true": 0, "n_false": 0,
                        "ppv": np.nan, "true_per_100_alarms": np.nan, "n_events": n_events, "n_detected": 0,
                        "detection_rate": 0.0, "median_lead_min": np.nan, "mean_lead_min": np.nan,
                        "lead_per_event_min": np.nan, "missed_fraction": 1.0})

    cv = pd.DataFrame(cv_rows)[["mode", "model", "budget", "threshold"] + METRIC_COLS]
    om = {m: i for i, m in enumerate(MODES)}
    od = {m: i for i, m in enumerate(MODELS4 + ["no_alarm", T.CURRENT_PRACTICE_MODEL])}
    cv["_om"], cv["_od"] = cv["mode"].map(om), cv["model"].map(od)
    cv = cv.sort_values(["_om", "_od", "budget"]).drop(columns=["_om", "_od"]).reset_index(drop=True)
    for c in ["budget", "threshold"] + METRIC_COLS:
        cv[c] = cv[c].astype(np.float64)

    pc = pd.DataFrame(pc_rows)[["mode", "model", "budget", "caseid", "n_alarms", "n_true", "n_false", "n_events", "n_detected"]]
    pc["budget"] = pc["budget"].astype(np.float64)
    for c in ["caseid", "n_alarms", "n_true", "n_false", "n_events", "n_detected"]:
        pc[c] = pc[c].astype(np.int64)
    pc["_om"], pc["_od"] = pc["mode"].map(om), pc["model"].map({m: i for i, m in enumerate(MODELS4)})
    pc = pc.sort_values(["_om", "_od", "budget", "caseid"]).drop(columns=["_om", "_od"]).reset_index(drop=True)

    ld = pd.DataFrame(ld_rows)[["mode", "model", "budget", "caseid", "event_start_sec", "alarm_t_sec", "lead_sec"]]
    ld["budget"] = ld["budget"].astype(np.float64)
    for c in ["caseid", "event_start_sec", "alarm_t_sec", "lead_sec"]:
        ld[c] = ld[c].astype(np.int64)
    ld["_om"], ld["_od"] = ld["mode"].map(om), ld["model"].map({m: i for i, m in enumerate(MODELS4)})
    ld = ld.sort_values(["_om", "_od", "budget", "caseid", "event_start_sec"]).drop(columns=["_om", "_od"]).reset_index(drop=True)

    # 理论上界与「按现行规则抓不到」的拆法
    oracle, oracle_pc, _leads = T.build_oracle(groups["rule_map"], hours)
    # 「已抓到」逐病例算（事件起点在不同病例之间会撞车）
    urows = []
    for g in groups["rule_map"]:
        caught_g = set(T.oracle_fixed_case(g["t"], g["starts"])["event_starts"])
        urows.extend((g["caseid"], s, r1, r2) for (s, r1, r2) in T.unalertable_reasons(g["t"], g["starts"], caught_g))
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

    # 置信区间：按病人重抽样 1000 次（种子 2026）
    order = sorted(int(c) for c in set(df["caseid"].tolist()))
    idx = {c: i for i, c in enumerate(order)}
    case_subj = df.drop_duplicates("caseid").set_index("caseid")["subjectid"].astype(int)
    combos = {k: T.boot_inputs(v[1], idx) for k, v in res.items()}
    cis = T.bootstrap_cis([int(case_subj[c]) for c in order], [float(dur[c]) for c in order], combos)
    env = {b: max(res[("fixed", m, float(b))][2]["detection_rate"] for m in BASELINES) for b in BUDGETS}
    main = {b: res[("fixed", MAIN, float(b))][2]["detection_rate"] for b in BUDGETS}
    boot_rows = []
    for (mode, model, b), _v in res.items():
        ci = cis[(mode, model, b)]
        boot_rows.append({"split": split_name, "mode": mode, "model": model, "budget": float(b),
                          "n_boot": C.P3_BOOT_N, "seed": C.P3_BOOT_SEED,
                          "detection_rate": _v[2]["detection_rate"], "detection_lo": ci["detection"][0],
                          "detection_hi": ci["detection"][1], "false_alarms_per_hour": _v[2]["false_alarms_per_hour"],
                          "faph_lo": ci["faph"][0], "faph_hi": ci["faph"][1],
                          "median_lead_min": _v[2]["median_lead_min"], "lead_lo": ci["lead"][0], "lead_hi": ci["lead"][1]})
    for b in BUDGETS:
        ci = cis[("fixed", "gain_vs_envelope", float(b))]
        boot_rows.append({"split": split_name, "mode": "fixed", "model": "gain_vs_envelope", "budget": float(b),
                          "n_boot": C.P3_BOOT_N, "seed": C.P3_BOOT_SEED,
                          "detection_rate": main[b] - env[b], "detection_lo": ci["detection"][0],
                          "detection_hi": ci["detection"][1], "false_alarms_per_hour": np.nan,
                          "faph_lo": np.nan, "faph_hi": np.nan, "median_lead_min": np.nan,
                          "lead_lo": np.nan, "lead_hi": np.nan})
    boot = pd.DataFrame(boot_rows)[["split", "mode", "model", "budget", "n_boot", "seed",
                                    "detection_rate", "detection_lo", "detection_hi",
                                    "false_alarms_per_hour", "faph_lo", "faph_hi",
                                    "median_lead_min", "lead_lo", "lead_hi"]]
    boot["budget"] = boot["budget"].astype(np.float64)
    boot = boot.sort_values(["mode", "model", "budget"]).reset_index(drop=True)

    # 写表
    T.write_parquet_if_changed(sc, out_dir / ("phase3_scores_%s.parquet" % suffix))
    T.write_csv_if_changed(cv, out_dir / ("phase3_curve_%s.csv" % suffix))
    T.write_parquet_if_changed(pc, out_dir / ("phase3_per_case_%s.parquet" % suffix))
    T.write_parquet_if_changed(ld, out_dir / ("phase3_leads_%s.parquet" % suffix))
    T.write_json_if_changed(oracle, out_dir / ("phase3_oracle_fixed_%s.json" % suffix))
    T.write_parquet_if_changed(oracle_pc, out_dir / ("phase3_oracle_fixed_per_case_%s.parquet" % suffix))
    T.write_json_if_changed(unl, out_dir / ("phase3_unalertable_%s.json" % suffix))
    T.write_parquet_if_changed(ue, out_dir / ("phase3_unalertable_per_event_%s.parquet" % suffix))
    T.write_csv_if_changed(boot, out_dir / ("phase3_bootstrap_%s.csv" % suffix))

    # 两张图：中心图（固定型）与敏感性分析图（状态型）
    title_main = ("Test split (evaluated once; thresholds frozen on the validation split)"
                  if split_name == "test" else "Validation split (rehearsal of the test-split code path)")
    T.plot_duo(cv, None, out_dir / ("fig_phase3_%s_main.png" % suffix), title_main,
               mode="fixed", oracle_rate=oracle["detection_rate"], show_sweep=False)
    T.plot_duo(cv, None, out_dir / ("fig_phase3_%s_state_alarm.png" % suffix),
               title_main + " - state-based alarm policy (sensitivity analysis)",
               mode="state", oracle_rate=None, show_sweep=False)

    # 评估记录（只给真的考试份写）
    if record_path is not None:
        coh = T.cohort_of(df)
        coh.update({"n_events": int(n_events), "hours": round(hours, 4)})
        record = {
            "run_time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "script": "src/07_phase3_test.py",
            "model_sha256": model_sha,
            "frozen_sha256": frozen_sha,
            "n_rows": int(len(df)),
            "n_cases": int(len(cases)),
            "n_subjects": int(len(splits[split_name])),
            "n_events": int(n_events),
            "hours": float(hours),
            "detection_rate_b2": float(main[2.0]),
            "false_alarms_per_hour_b2": float(res[("fixed", MAIN, 2.0)][2]["false_alarms_per_hour"]),
            "envelope_b2": float(env[2.0]),
            "n_bootstrap": int(C.P3_BOOT_N),
            "bootstrap_seed": int(C.P3_BOOT_SEED),
            "sklearn_version": __import__("sklearn").__version__,
            "cohort": coh,
        }
        Path(record_path).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        say("  评估记录已写出 → %s" % Path(record_path).name)

    say("  用时 %.0f 秒；矩阵里练习份没见过的类别：%d 行" % (time.time() - t0, unknown))
    return {"cv": cv, "pc": pc, "ld": ld, "oracle": oracle, "unalertable": unl, "boot": boot,
            "res": res, "hours": hours, "n_events": n_events, "n_cases": len(cases),
            "n_subjects": len(splits[split_name]), "n_rows": len(df), "unknown": unknown}


def main():
    ap = argparse.ArgumentParser(description="第 3 期考试份评估（只许跑一次）")
    ap.add_argument("--rehearse", action="store_true",
                    help="执行者自用：拿调参份走同一条代码路径、写系统临时目录，不碰考试份、不写评估记录")
    a = ap.parse_args()
    print("")
    print("=" * 74)
    print("  第 3 期 · 考试份评估（唯一一次）" if not a.rehearse else "  第 3 期 · 演练（调参份，写临时目录）")
    print("=" * 74)
    if a.rehearse:
        import tempfile
        out = Path(tempfile.gettempdir()) / "p3_rehearse"
        r = evaluate("val", "val", out, record_path=None)
        print("  演练产出在 %s；曲线表 %d 行、逐病例 %d 行" % (out, len(r["cv"]), len(r["pc"])))
        return 0
    evaluate("test", "test", C.RESULTS_DIR, record_path=RECORD)
    return 0


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            if not s.isatty() and (s.encoding or "").lower().replace("-", "") != "utf8":
                s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    sys.exit(main())
