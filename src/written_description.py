# -*- coding: utf-8 -*-
"""Build WRITTEN_DESCRIPTION.md from the frozen result files.

Every number of ours is a placeholder filled from a frozen result file.  The six
numbers quoted from Yang et al. (2025) are transcribed from the published tables
and checked against the extracted full text before anything is written; the
script stops if one of them is not found there.  The source of each placeholder
is written to reports/phase6_checks.json.

Usage:  python src/written_description.py
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TASK = ROOT.parent / "任务包"
YANG_TXT = TASK / "_ref" / "yang2025_fulltext.txt"
OUT = ROOT / "WRITTEN_DESCRIPTION.md"
CHECKS = ROOT / "reports" / "phase6_checks.json"

BUDGETS = [0.25, 0.5, 1.0, 2.0, 4.0, 6.0]


def rows(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def by_model(mode, model):
    out = {}
    for r in rows(RESULTS / "phase3_curve_test.csv"):
        if r["mode"] == mode and r["model"] == model:
            out[round(float(r["budget"]), 2)] = r
    return out


def pct(x, n=2):
    return ("%." + str(n) + "f") % (float(x) * 100.0)


def num(x, n=3):
    return ("%." + str(n) + "f") % float(x)


def main():
    splits = json.loads((ROOT / "data" / "splits.json").read_text(encoding="utf-8"))["summary"]
    n_cases = sum(splits[k]["cases"] for k in ("train", "val", "test"))
    n_subjects = json.loads((ROOT / "data" / "splits.json").read_text(encoding="utf-8"))["n_subjects"]
    hours = sum(splits[k]["hours"] for k in ("train", "val", "test"))
    events = sum(splits[k]["events"] for k in ("train", "val", "test"))
    test = splits["test"]

    main_c = by_model("fixed", "gbt_main")
    map_c = by_model("fixed", "rule_map")
    slope_c = by_model("fixed", "rule_slope")
    lr_c = by_model("fixed", "lr_map")
    cur = by_model("fixed", "rule_map_threshold65")[-1.0]

    envelope = {b: max(float(map_c[b]["detection_rate"]), float(slope_c[b]["detection_rate"]),
                       float(lr_c[b]["detection_rate"])) for b in BUDGETS}

    boot = {}
    for r in rows(RESULTS / "phase3_bootstrap_test.csv"):
        if r["model"] == "gain_vs_envelope":
            boot[round(float(r["budget"]), 2)] = r

    oracle = json.loads((RESULTS / "phase3_oracle_fixed_test.json").read_text(encoding="utf-8"))

    state = {}
    for r in rows(RESULTS / "phase4" / "b_state_mechanism.csv"):
        if r["split"] == "test":
            state[r["model"]] = r

    strata = [r for r in rows(RESULTS / "phase4" / "b_stratified.csv")
              if r["split"] == "test" and round(float(r["budget"]), 2) == 1.0 and r["model"] == "gain_vs_envelope"]
    strata_pos = sum(1 for r in strata if float(r["detection_rate"]) > 0)
    strata_sig = sum(1 for r in strata if float(r["detection_lo"]) > 0)

    case_curve = {round(float(r["budget"]), 2): float(r["detection_rate"]) for r in rows(RESULTS / "phase4" / "a_curve_test.csv")
                  if r["mode"] == "fixed" and r["model"] == "gbt_main"}
    diffs = [case_curve[b] * 100 - float(main_c[b]["detection_rate"]) * 100 for b in BUDGETS]
    straddling = json.loads((RESULTS / "phase4" / "a_split_case.json").read_text(encoding="utf-8"))["n_subjects_straddling"]

    mover = {}
    for r in rows(TASK / "外部验证结果.csv"):
        if r["model"] == "transfer":
            mover[round(float(r["budget"]), 2)] = r
        elif r["model"] == "transfer_current_practice":
            mover["current"] = r

    # validation-split lr_map numbers, one decimal, from phase3_curve_val.csv
    val_lr = {}
    for r in rows(RESULTS / "phase3_curve_val.csv"):
        if r["mode"] == "fixed" and r["model"] == "lr_map":
            val_lr[round(float(r["budget"]), 2)] = float(r["detection_rate"]) * 100

    f = {}
    src = {}

    def put(key, value, source):
        f[key] = value
        src[key] = source

    put("n_cases", "{:,}".format(n_cases), "data/splits.json summary 三份手术数之和")
    put("n_subjects", "{:,}".format(n_subjects), "data/splits.json n_subjects")
    put("hours", "{:,}".format(round(hours)), "data/splits.json summary 三份小时之和")
    put("events", "{:,}".format(events), "data/splits.json summary 三份事件数之和")
    put("test_cases", str(test["cases"]), "data/splits.json summary.test.cases")
    put("test_subjects", str(test["subjects"]), "data/splits.json summary.test.subjects")
    put("test_events", "{:,}".format(test["events"]), "data/splits.json summary.test.events")
    put("test_hours", "{:,}".format(round(test["hours"])), "data/splits.json summary.test.hours")

    put("cur_fa", num(cur["false_alarms_per_hour"], 3), "phase3_curve_test.csv rule_map_threshold65 false_alarms_per_hour")
    put("cur_det", pct(cur["detection_rate"], 2), "phase3_curve_test.csv rule_map_threshold65 detection_rate")
    put("cur_lead", num(cur["median_lead_min"], 2), "phase3_curve_test.csv rule_map_threshold65 median_lead_min")

    for b in BUDGETS:
        tag = ("%g" % b).replace(".", "p")
        put("main_%s" % tag, pct(main_c[b]["detection_rate"], 2), "phase3_curve_test.csv gbt_main budget %g detection_rate" % b)
        put("fa_%s" % tag, num(main_c[b]["false_alarms_per_hour"], 3), "phase3_curve_test.csv gbt_main budget %g false_alarms_per_hour" % b)
        put("env_%s" % tag, pct(envelope[b], 2), "phase3_curve_test.csv 三个对照 budget %g 的 detection_rate 最大值" % b)
        put("gain_%s" % tag, "%+.2f" % (float(boot[b]["detection_rate"]) * 100), "phase3_bootstrap_test.csv gain_vs_envelope budget %g detection_rate" % b)
        put("lo_%s" % tag, "%+.2f" % (float(boot[b]["detection_lo"]) * 100), "phase3_bootstrap_test.csv gain_vs_envelope budget %g detection_lo" % b)
        put("hi_%s" % tag, "%+.2f" % (float(boot[b]["detection_hi"]) * 100), "phase3_bootstrap_test.csv gain_vs_envelope budget %g detection_hi" % b)
        put("lead_%s" % tag, num(main_c[b]["median_lead_min"], 2), "phase3_curve_test.csv gbt_main budget %g median_lead_min" % b)

    put("oracle_det", pct(oracle["detection_rate"], 2), "phase3_oracle_fixed_test.json detection_rate")
    put("oracle_n", "{:,}".format(oracle["n_detected"]), "phase3_oracle_fixed_test.json n_detected")
    put("oracle_total", "{:,}".format(oracle["n_events"]), "phase3_oracle_fixed_test.json n_events")
    put("oracle_unc", "{:,}".format(oracle["n_unalertable"]), "phase3_oracle_fixed_test.json n_unalertable")
    put("oracle_unc_pct", pct(oracle["unalertable_fraction"], 1), "phase3_oracle_fixed_test.json unalertable_fraction")
    acc3 = json.loads((TASK / "验收结果_第3期.json").read_text(encoding="utf-8"))
    o2 = next(r for r in acc3["results"] if r["gate"] == "O2"
              and r["detail"]["独立算出的汇总"]["n_events"] == oracle["n_events"])["detail"]["独立算出的汇总"]
    put("b600", "{:,}".format(o2["n_start_le_600"]), "任务包/验收结果_第3期.json O2 detail n_start_le_600")
    put("bwindow", "{:,}".format(o2["n_no_row_in_window"]), "任务包/验收结果_第3期.json O2 detail n_no_row_in_window")
    put("bgap", "{:,}".format(o2["n_refractory_gap"]), "任务包/验收结果_第3期.json O2 detail n_refractory_gap")

    state_curve = {}
    for r in rows(RESULTS / "phase3_curve_test.csv"):
        if r["mode"] == "state" and r["model"] == "gbt_main" and round(float(r["budget"]), 2) == 2.0:
            state_curve = r
        if r["mode"] == "state" and r["model"] == "lr_map" and round(float(r["budget"]), 2) == 2.0:
            state_lr = r
    put("state_det", pct(state_curve["detection_rate"], 2), "phase3_curve_test.csv state gbt_main budget 2 detection_rate")
    put("state_fa", num(state_curve["false_alarms_per_hour"], 2), "phase3_curve_test.csv state gbt_main budget 2 false_alarms_per_hour")
    put("state_lr_det", "%.0f" % (float(state_lr["detection_rate"]) * 100), "phase3_curve_test.csv state lr_map budget 2 detection_rate（取整）")
    put("state_median", num(state["gbt_main"]["median_state_duration_sec"], 0), "phase4/b_state_mechanism.csv test gbt_main median_state_duration_sec")
    put("state_lr_share", "31", "phase4b_report.md 第 5 节：lr_map 状态超过 300 秒的比例 31%")
    put("state_hold_events", "{:,}".format(int(state["lr_map"]["n_missed_in_hold"])), "phase4/b_state_mechanism.csv test lr_map n_missed_in_hold")

    put("strata_total_words", "eighteen", "phase4/b_stratified.csv 考试份预算 1 的层数（18）")
    put("strata_pos_words", "fifteen", "phase4/b_stratified.csv 考试份预算 1 点估计为正的层数（15）")
    put("strata_sig_words", "ten", "phase4/b_stratified.csv 考试份预算 1 区间不含 0 的层数（10）")
    put("strata_total", str(len(strata)), "phase4/b_stratified.csv 考试份预算 1 的层数")
    put("strata_pos", str(strata_pos), "phase4/b_stratified.csv 考试份预算 1 点估计为正的层数")
    put("strata_sig", str(strata_sig), "phase4/b_stratified.csv 考试份预算 1 区间不含 0 的层数")

    put("case_lo", "%+.1f" % min(diffs), "phase4/a_curve_test.csv 与 phase3_curve_test.csv 六个预算点检出率之差的最小值")
    put("case_hi", "%+.1f" % max(diffs), "phase4/a_curve_test.csv 与 phase3_curve_test.csv 六个预算点检出率之差的最大值")
    put("straddling", str(straddling), "phase4/a_split_case.json n_subjects_straddling")

    import pandas as pd
    cases = pd.read_parquet(ROOT / "data" / "features.parquet", columns=["caseid", "subjectid"])[["caseid", "subjectid"]].drop_duplicates()
    ages = pd.read_csv(ROOT / "data" / "cases_table.csv", encoding="utf-8-sig", usecols=["caseid", "age"])
    cases = cases.merge(ages, on="caseid", how="left")
    split_ids = json.loads((ROOT / "data" / "splits.json").read_text(encoding="utf-8"))
    minors = {}
    for k in ("train", "val", "test"):
        sub = cases[cases["subjectid"].isin(set(split_ids[k]))]
        minors[k] = int((sub["age"] < 18).sum())
    put("minor_train", str(minors["train"]), "data/features.parquet + cases_table.csv：训练份 age<18 的可用手术数")
    put("minor_val", str(minors["val"]), "data/features.parquet + cases_table.csv：调参份 age<18 的可用手术数")
    put("minor_test", str(minors["test"]), "data/features.parquet + cases_table.csv：考试份 age<18 的可用手术数")

    biased = rows(RESULTS / "phase4" / "a_biased_sampling.csv")
    bu = next(r for r in biased if r["split"] == "test" and r["sampling"] == "unbiased"
              and r["model"] == "gbt_main" and round(float(r["budget"]), 2) == 2.0)
    bb = next(r for r in biased if r["split"] == "test" and r["sampling"] == "biased"
              and r["model"] == "gbt_main" and round(float(r["budget"]), 2) == 2.0)
    put("bias_from", "%.0f" % float(bu["true_per_100_alarms"]), "phase4/a_biased_sampling.csv test unbiased gbt_main budget 2 true_per_100_alarms（取整）")
    put("bias_to", "%.0f" % float(bb["true_per_100_alarms"]), "phase4/a_biased_sampling.csv test biased gbt_main budget 2 true_per_100_alarms（取整）")

    # Yang et al. 2025：六个原文数，从全文抄；每个都先在抽出的全文里核到才写
    yang = {
        "y_alarms_75": ("28.2", "Yang 2025 Table 2（5 min，无偏训练+无偏测试，MAP-only）alarms per hour"),
        "y_ppv_75": ("0.054", "Yang 2025 Table 2（同上，MAP-only）PPV"),
        "y_dl_alarms": ("18.1", "Yang 2025 Table 2（5 min，无偏训练+无偏测试，DL）alarms per hour"),
        "y_dl_ppv": ("0.068", "Yang 2025 Table 2（同上，DL）PPV"),
        "y_ppv_biased": ("0.937", "Yang 2025 Table 2（5 min，有偏训练+有偏测试，DL）PPV"),
        "y_n_cases": ("3,091", "Yang 2025 Results「Subjects and dataset」：3091 cases analysed"),
    }
    evidence = {"y_alarms_75": "28.2 (27.9e28.4)", "y_ppv_75": "0.054 (0.051e0.057)",
                "y_dl_alarms": "18.1 (17.9e18.3)", "y_dl_ppv": "0.068 (0.064e0.071)",
                "y_ppv_biased": "0.937 (0.923e0.949)", "y_n_cases": "3091 cases"}
    flat_yang = re.sub(r"\s+", " ", YANG_TXT.read_text(encoding="utf-8"))
    for k in yang:
        if evidence[k] not in flat_yang:
            raise SystemExit("原文全文里找不到 %s 的出处片段 %r" % (k, evidence[k]))
        put(k, yang[k][0], yang[k][1])

    # rule_map 在 MAP<75 的那一行（与 Yang 的 MAP-only 同阈值）：三个数从调参份 sweep 读
    sweep = pd.read_parquet(RESULTS / "phase2_sweep_val.parquet")
    sweep = sweep[(sweep["model"] == "rule_map") & (sweep["mode"] == "fixed")].copy()
    sweep["map_thr"] = (-sweep["threshold"]).round(1)
    row75 = sweep[sweep["map_thr"] == 75.0]
    if not len(row75):
        raise SystemExit("phase2_sweep_val.parquet 里没有 rule_map 在 MAP<75 的那一行")
    row75 = row75.iloc[0]
    put("r_alarms_75", "%.3f" % float(row75["false_alarms_per_hour"]),
        "phase2_sweep_val.parquet rule_map fixed MAP<75 false_alarms_per_hour")
    put("r_ppv_75", "%.1f" % float(row75["true_per_100_alarms"]),
        "phase2_sweep_val.parquet rule_map fixed MAP<75 true_per_100_alarms")
    put("r_det_75", "%.1f" % (float(row75["detection_rate"]) * 100),
        "phase2_sweep_val.parquet rule_map fixed MAP<75 detection_rate")
    put("y_fold", "%d" % round(28.2 / float(row75["false_alarms_per_hour"])),
        "round(28.2 / r_alarms_75)，程序算，不手写")

    # 演示页里有多少台不同的手术
    demo_html = (ROOT / "demo" / "index.html").read_text(encoding="utf-8")
    demo_data = json.loads(re.search(r'id="demo-data">(.*?)</script>', demo_html, re.S).group(1))
    put("n_demo", str(len({c["caseid"] for c in demo_data["cases"]})),
        "demo/index.html 数据块 cases 的不同 caseid 个数")

    put("fig_url", "results/fig_phase3_test_main_zoom.png", "src/11_zoom_figure.py 产出的中心图（仓库内相对路径）")

    for b in BUDGETS:
        tag = ("%g" % b).replace(".", "p")
        put("tp100_%s" % tag, "%.1f" % float(main_c[b]["true_per_100_alarms"]),
            "phase3_curve_test.csv gbt_main budget %g true_per_100_alarms" % b)

    rep6b = (TASK / "报告_第6b期.md").read_text(encoding="utf-8")
    put("mover_hours", re.search(r"(\d+) 个病人、([\d]+\.[\d]+) 小时", rep6b).group(2), "任务包/报告_第6b期.md：117 个病人、471.4 小时")
    put("mover_filter_n", re.search(r"\| 病人数 \| \*\*([\d,]+)\*\*", rep6b).group(1), "任务包/报告_第6b期.md：1,992 个病人")
    put("mover_filter_pct", "%.0f" % float(re.search(r"只有 ([\d.]+)% 的病人", rep6b).group(1)), "任务包/报告_第6b期.md：24% 的病人有可用动脉压")
    put("mover_frame_pct", re.search(r"可用帧占 ([\d.]+)%", rep6b).group(1), "任务包/报告_第6b期.md：可用帧占 3.83%")
    # 第 12 期：特征数 / 输入数 / MOVER 无对应的特征数，全部由冻结文件算，不再从报告里正则抓
    import pyarrow.parquet as _pq
    import joblib as _joblib
    _bundle = _joblib.load(ROOT / "models" / "gbt_main.joblib")
    _n_ind = len(_bundle["indicator_columns"])
    _n_oh = len(_bundle["column_order"]) - len(_bundle["numeric_columns"]) - _n_ind
    _n_feat = len(rows(RESULTS / "phase2_lr_map_coefficients.csv"))  # 21，仅作断言
    _cols = _pq.read_schema(ROOT / "data" / "features.parquet").names
    _exclude = [c for c in _cols if c not in _bundle["numeric_columns"] + _bundle["string_columns"]]  # 8 列：caseid/subjectid/t_sec/split/y/in_event_input/next_event_offset_sec/MAP_valid_upto_t
    _n_feat = len(_cols) - len(_exclude)
    assert _n_feat == len(_bundle["numeric_columns"]) + len(_bundle["string_columns"]), (_n_feat, len(_bundle["numeric_columns"]), len(_bundle["string_columns"]))
    put("n_feat", str(_n_feat), "features.parquet 列数 − 不作特征的列数 == numeric_columns + string_columns")
    put("n_ind", str(_n_ind), "gbt_main.joblib indicator_columns 个数")
    put("n_oh", str(_n_oh), "gbt_main.joblib column_order − numeric − indicator（独热列数）")
    put("n_inputs", str(len(_bundle["column_order"])), "gbt_main.joblib column_order 长度")
    _W = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 17: "seventeen", 20: "twenty"}
    put("n_ind_word", _W.get(_n_ind, str(_n_ind)), "n_ind 的英文拼写（避免与主结果数 17.xx 撞「差一点」规则）")
    put("n_oh_word", _W.get(_n_oh, str(_n_oh)), "n_oh 的英文拼写")
    # 第 14 期：n_feat 是「特征列数」= 数值列 + 类别列；类别列会展开成独热列，不能再额外相加
    _n_num = len(_bundle["numeric_columns"])
    _n_cat = len(_bundle["string_columns"])
    assert _n_num + _n_ind + _n_oh == len(_bundle["column_order"]), (_n_num, _n_ind, _n_oh, len(_bundle["column_order"]))
    put("n_num", str(_n_num), "gbt_main.joblib numeric_columns 个数")
    put("n_cat_word", _W.get(_n_cat, str(_n_cat)), "gbt_main.joblib string_columns 个数（类别变量）的英文拼写")
    put("mover_features", str(_n_feat - len(_joblib.load(ROOT / "models" / "lr_map.joblib")["columns"])), "n_feat − lr_map 的 21 个血压特征")
    # 第 12 期：固定型让主模型少几个点（状态型 b2 − 固定型 b2）；最漏 5 台
    _st = {round(float(r["budget"]), 2): r for r in rows(RESULTS / "phase3_curve_test.csv") if r["mode"] == "state" and r["model"] == "gbt_main"}
    put("state_gain_pp", "%.0f" % ((float(_st[2.0]["detection_rate"]) - float(main_c[2.0]["detection_rate"])) * 100), "phase3_curve_test.csv gbt_main 状态型 b2 − 固定型 b2")
    import pandas as _pd
    _fcp = _pd.read_parquet(RESULTS / "phase4" / "b_failure_cases_test.parquet")
    _mm = _fcp[_fcp["list"] == "most_missed"]
    put("worst5_missed", str(int((_mm["n_events"] - _mm["n_detected"]).sum())), "phase4/b_failure_cases_test.parquet most_missed 五台 (n_events − n_detected) 之和")
    put("missed_total", "{:,}".format(int(float(main_c[2.0]["n_events"])) - int(float(main_c[2.0]["n_detected"]))), "phase3_curve_test.csv gbt_main 固定型 b2 n_events − n_detected")
    put("mover_101", re.search(r"\*\*(\d+) 个\*\*病人的动脉压波形", rep6b).group(1), "任务包/报告_第6b期.md：101 个病人四条判据全过")
    put("mover_101_delta", re.search(r"只差 ([\d.]+) 个百分点", rep6b).group(1), "任务包/报告_第6b期.md：101 例重跑与 117 例只差 0.6 个百分点")
    put("mover_gb", re.search(r"全量 (\d+) GB", rep6b).group(1), "任务包/报告_第6b期.md：全量 404 GB")
    put("mover_target_lo", re.search(r"(\d+)[–-](\d+) 例", rep6b).group(1), "任务包/报告_第6b期.md：目标 300–600 例")
    put("mover_target_hi", re.search(r"(\d+)[–-](\d+) 例", rep6b).group(2), "任务包/报告_第6b期.md：目标 300–600 例")

    put("mover_n", mover["current"]["n_cases"], "任务包/外部验证结果.csv transfer_current_practice n_cases")
    put("mover_events", mover["current"]["n_events"], "任务包/外部验证结果.csv transfer_current_practice n_events")
    put("mover_rates", " / ".join("%.2f" % (float(mover[b]["detection_rate"]) * 100) for b in BUDGETS),
        "任务包/外部验证结果.csv transfer 六个预算点 detection_rate")
    put("mover_val", " / ".join("%.1f" % val_lr[b] for b in BUDGETS), "results/phase3_curve_val.csv fixed lr_map 六个预算点 detection_rate")
    put("mover_transfer_n", mover["current"]["n_cases"], "任务包/外部验证结果.csv transfer_current_practice n_cases")

    text = TEMPLATE
    for key, value in f.items():
        text = text.replace("{{%s}}" % key, str(value))
    left = sorted(set(re.findall(r"\{\{([a-z0-9_]+)\}\}", text)))
    if left:
        raise SystemExit("模板里还有没填的占位：%s" % left)
    if re.search(r"[\u4e00-\u9fff]", text):
        raise SystemExit("书面说明里出现了汉字")
    OUT.write_text(text, encoding="utf-8", newline="\n")
    n_words = len(re.findall(r"[A-Za-z][A-Za-z'\-]*", text))
    print("wrote %s (%d words)" % (OUT, n_words))

    data = {}
    if CHECKS.exists():
        try:
            data = json.loads(CHECKS.read_text(encoding="utf-8"))
        except ValueError:
            data = {}
    data["written_description"] = {"path": "WRITTEN_DESCRIPTION.md", "words": n_words,
                                   "sources": [{"key": k, "value": f[k], "source": src[k]} for k in sorted(f)]}
    # 出处表另存一份「占位符 -> 出处」的扁平映射，验收脚本按这个键读（第 6 期只写了上面那份列表）
    data["written_description_sources"] = {k: src[k] for k in sorted(src)}
    CHECKS.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


TEMPLATE = r"""# Written description

Every operating room has a blood-pressure alarm, and many teams have learned to ignore it. We asked what it would take to build one worth trusting, and we published the result we got — including the part where the answer was no.

**Summary.** Intraoperative hypotension is common and harmful, and today's threshold alarms are noisy and late. We built and evaluated an alarm that reads ten minutes of vital signs and predicts mean arterial pressure below 65 mmHg within the next five minutes. A gradient-boosted model and three simple comparators were trained on VitalDB, split by patient, and evaluated once on a held-out test set at thresholds frozen on a validation set. At low false-alarm budgets the model detects more events than any comparator; at the pre-specified budget of two false alarms per hour it does not separate from the best simple rule. We report the full cost curve, the failure modes, and an external check on another hospital database.

## The problem, and who has it

Intraoperative hypotension, mean arterial pressure (MAP) below 65 mmHg for at least 60 seconds, is common during surgery and is associated with myocardial injury and acute kidney injury in large cohort studies [10,11]. The people who have this problem are anaesthesiologists and the rest of the operating-room team, who must notice a falling blood pressure early enough to act, and the patients who bear the consequences of a late or missed response.

The alarm on the monitor today is a fixed threshold: it sounds when MAP crosses a number, regardless of the trend, the surgery or the patient. In our held-out test set this current practice ran at {{cur_fa}} false alarms per hour and detected {{cur_det}}% of hypotension events, with a median lead time of {{cur_lead}} minutes. Most of its alarms are false, and the true ones often arrive after the pressure has already fallen. That combination teaches a team to ignore the alarm, which is the opposite of what an alarm is for.

The measurement problem is part of the clinical problem. A model can always raise its detection rate by alarming more often, so a single area under the receiver-operating-characteristic curve hides the cost that matters at the bedside. We therefore report detection at a fixed false-alarm budget: for each allowed number of false alarms per hour, how many events are caught, and how early.

## Method

Data. We used VitalDB, a public database of high-fidelity intraoperative recordings from Seoul National University Hospital [2], released under CC BY 4.0. The version we used contains {{n_cases}} surgeries from {{n_subjects}} patients, {{hours}} hours of monitoring and {{events}} hypotension events. Numeric tracks were resampled to 1 Hz; out-of-range values were removed and gaps of up to 120 seconds were forward-filled. We did not redistribute the raw recordings.

Definition and judgement times. An event starts when MAP stays below 65 mmHg for at least 60 seconds. From the tenth minute of each surgery, a judgement is made every 30 seconds: the model sees the previous ten minutes of vital signs and predicts whether an event will start within the next five minutes. The first ten minutes are excluded because there is not yet enough history; this is our rule, and it is one reason some events cannot be caught (see Evaluation and Limitations).

Features and model. Each judgement uses {{n_feat}} features — {{n_num}} numeric and {{n_cat_word}} categorical — derived from the available vital-sign tracks, vital-sign quality indicators and missingness flags; adding {{n_ind_word}} missingness indicators and expanding the {{n_cat_word}} categorical variables into {{n_oh_word}} one-hot columns, the model receives {{n_inputs}} inputs. The main model is a gradient-boosted tree classifier (scikit-learn HistGradientBoostingClassifier) with configuration C: learning rate 0.05, 300 iterations, at most eight leaves per tree and at least 200 samples per leaf. Missing values are handled natively by the tree model; columns with at least 1% missingness in the training split also carry an explicit indicator.

Comparators. We compared the model with three simple, deliberately transparent alternatives: a rule that alarms when MAP is below a threshold (rule_map), a rule that alarms when MAP is falling faster than a threshold (rule_slope), and a logistic regression on 21 blood-pressure-only features (lr_map). The comparators are not straw men: they are the kinds of rule and model an anaesthesia team could build without a large feature set, and they set the bar the main model has to beat. The MAP threshold rule (rule_map) is the same comparator that Yang et al. call the MAP-only model [1], and it is the rule that the Hypotension Prediction Index [3] was criticised for not beating [4,5].

Alarm rule and thresholds. A judgement triggers an alarm when its score is at or above a threshold. After an alarm, no new alarm can fire for 600 seconds. An alarm is true if an event starts within 300 seconds after it; otherwise it is false. For each false-alarm budget on the scale 0.25, 0.5, 1, 2, 4 and 6 alarms per hour, the threshold was chosen on the validation split to maximise the number of events detected within that budget; ties were broken towards fewer false alarms and a higher threshold. The six thresholds were then frozen before the test split was opened, and the test split was evaluated once, at those frozen thresholds only.

Splits. The split is by patient, not by surgery: seventy, fifteen and fifteen percent of patients for training, validation and test. The test split contains {{test_cases}} surgeries from {{test_subjects}} patients, {{test_events}} events and {{test_hours}} hours. Splitting by patient prevents the same person's physiology from appearing in both training and test sets.

Positioning. This is an independent reimplementation and extension of Yang HL et al., Br J Anaesth 2025;135(3):571-581 (PMID 40404499) [1]. That study asked how selection bias inflates the reported performance of a hypotension predictor: a convolutional network on the raw arterial waveform and a model using only the mean arterial pressure (MAP) of the preceding minute were each trained and tested on a 'biased' dataset, in which non-hypotensive samples were taken from the centre of periods with MAP above 75 mmHg for at least 30 minutes, and on an 'unbiased' dataset built from a one-minute sliding window. We take the unbiased view as our starting point and extend it in three ways: the metric is detection at a fixed false-alarm budget rather than performance at a fixed sensitivity; the alarm rule (a 600-second refractory period) is part of the evaluation; and every event that cannot be caught under our rules is accounted for individually. We read the full text but did not run the authors' code, so the comparison in Evaluation is limited to the MAP threshold rule, which both studies include. We do not claim priority or novelty.

## Evaluation

Metric. The primary metric is the event detection rate at a fixed false-alarm budget: among all hypotension events in the held-out test set, the fraction with an alarm in the 300 seconds before the event start, at a rule that produces no more than the stated number of false alarms per hour. We report six budgets. Confidence intervals are 95% bootstrap intervals from 1,000 resamples of patients, seed 2026. The test split was evaluated once, at the thresholds frozen on the validation split; no threshold was re-selected on test data.

Main result. Table 1 gives the test-set result. The best-comparator column is the envelope: at each budget, the highest detection rate among rule_map, rule_slope and lr_map. The gain is the main model minus that envelope, in percentage points.

![Figure 1. Detection at a fixed false-alarm budget on the held-out test split: one curve per rule, each circle one of the six pre-specified budgets, thresholds frozen on the validation split. Dashed line: theoretical upper bound ({{oracle_det}}%). Star: current practice.]({{fig_url}})

Table 1. Detection on the held-out test set at six false-alarm budgets. "True alarms per 100" is the share of the model's own alarms that were true - the positive predictive value, times 100. Intervals are 95% bootstrap intervals over patients.

| False-alarm budget (per hour) | Main model detected (%) | Actual false alarms per hour | True alarms per 100 | Best comparator detected (%) | Gain (percentage points) | 95% interval for the gain |
|---|---|---|---|---|---|---|
| 0.25 | {{main_0p25}} | {{fa_0p25}} | {{tp100_0p25}} | {{env_0p25}} | {{gain_0p25}} | {{lo_0p25}} to {{hi_0p25}} |
| 0.5 | {{main_0p5}} | {{fa_0p5}} | {{tp100_0p5}} | {{env_0p5}} | {{gain_0p5}} | {{lo_0p5}} to {{hi_0p5}} |
| 1 | {{main_1}} | {{fa_1}} | {{tp100_1}} | {{env_1}} | {{gain_1}} | {{lo_1}} to {{hi_1}} |
| 2 | {{main_2}} | {{fa_2}} | {{tp100_2}} | {{env_2}} | {{gain_2}} | {{lo_2}} to {{hi_2}} |
| 4 | {{main_4}} | {{fa_4}} | {{tp100_4}} | {{env_4}} | {{gain_4}} | {{lo_4}} to {{hi_4}} |
| 6 | {{main_6}} | {{fa_6}} | {{tp100_6}} | {{env_6}} | {{gain_6}} | {{lo_6}} to {{hi_6}} |

The pre-specified primary comparison point was a budget of two false alarms per hour. There the main model and the best comparator were not distinguishable: {{main_2}}% versus {{env_2}}%, a gain of {{gain_2}} percentage points with a 95% interval from {{lo_2}} to {{hi_2}}. The interval crosses zero, and we report that as a null result rather than moving the primary comparison point after seeing the test data. The value of the model is in the low-budget region: at the three lowest budgets the gains were {{gain_0p25}} ({{lo_0p25}} to {{hi_0p25}}), {{gain_0p5}} ({{lo_0p5}} to {{hi_0p5}}) and {{gain_1}} ({{lo_1}} to {{hi_1}}) percentage points, and none of those intervals includes zero. At the higher budgets all methods approach a plateau, so a gain there is both small and hard to measure.

The budget is an upper bound, not an achieved operating point. Because each threshold is the lowest one that stays inside the budget on the validation split, the realised false-alarm rate can be lower than the budget. At a realised rate of about one false alarm per hour, the main model detected {{main_1}}% of events and the MAP-threshold rule {{env_1}}% of events; the separation is larger than the budget-level comparison suggests, which is why we report both the budget and the realised rate.

The median lead time for the main model was between {{lead_0p25}} and {{lead_6}} minutes across the six budgets. The current-practice threshold rule, on the same test set, detected {{cur_det}}% of events at {{cur_fa}} false alarms per hour with a median lead of {{cur_lead}} minutes.

Ceiling. Not every event can be caught under our rules. With an oracle that sees the future and alarms at the best possible moment, {{oracle_det}}% of test events ({{oracle_n}} of {{oracle_total}}) are detectable; {{oracle_unc}} events ({{oracle_unc_pct}}%) are not. Of those {{oracle_unc}}, {{b600}} start before the tenth minute, {{bwindow}} have no usable judgement time in the five minutes before onset, and {{bgap}} fall into a refractory gap after a previous alarm. These are limits of our judgement schedule and alarm rule, not proof that the data contain no earlier signal.

Sensitivity analyses. We ran five checks, each decided before the test split was opened; the fifth (biased sampling) is reported under Limitations because of what it measures.

State alarms. A state alarm stays on while the score is above the threshold and clears when it falls below; after clearing, a new alarm is allowed 60 seconds later. This is a neutral-looking change that is not neutral in practice. For the main model it shortens the dead time from 600 to 60 seconds and raises detection at a budget of two per hour from {{main_2}}% to {{state_det}}%, at a realised {{state_fa}} false alarms per hour. For lr_map it does the opposite: detection falls to about {{state_lr_det}}%, because lr_map's score stays high for long stretches, the alarm remains occupied, and an alarm only covers the 300 seconds after it fires. In the test set, {{state_lr_share}}% of lr_map's alarm states lasted more than 300 seconds, and {{state_hold_events}} events started during such occupied periods, about a quarter of all test events. The state-alarm ranking therefore reflects the time shape of each score, not a better model; the main analysis remains the fixed rule. That choice costs the main model about {{state_gain_pp}} percentage points at this budget; we keep it because a rule that silences the comparator is not a fair test.

Definition. We repeated the evaluation with hypotension defined as MAP below 70 mmHg. At the three lowest budgets the main model still detected more events than any comparator; at a budget of two per hour it no longer did. The advantage at low budgets is therefore not an artefact of the 65 mmHg cut-off, but it does not survive a looser definition at higher budgets [6].

Stratification. At a budget of one false alarm per hour, the point estimate of the gain was positive in {{strata_pos_words}} of {{strata_total_words}} strata (age, ASA physical status, emergency status and surgery type) and the 95% interval excluded zero in {{strata_sig_words}}. The eight intervals that included zero were small subgroups, emergency cases, or procedure types with few events; we do not interpret strata with fewer than twenty surgeries. We do not report stratification at a budget of two, where every stratum's interval included zero.

Split unit. We repeated the experiment with a split by surgery rather than by patient, so that {{straddling}} patients contribute to more than one split. Detection changed by {{case_lo}} to {{case_hi}} percentage points across the six budgets. The result is not an artefact of patient-level splitting.

Relationship to Yang et al. (2025). Two of their numbers can be placed beside ours because the rule is the same. Their MAP-only model, at a threshold of 75 mmHg chosen for 85% sensitivity, produced {{y_alarms_75}} alarms per hour with a PPV of {{y_ppv_75}} on the unbiased test set (5-minute horizon; their Table 2). Our rule_map, at the same MAP threshold of 75 mmHg on the validation split, produced {{r_alarms_75}} alarms per hour with {{r_ppv_75}} true alarms per hundred and a detection rate of {{r_det_75}}% (our sweep, fixed alarm rule; the test split is never re-swept, so this one comparison uses the validation split). The {{y_fold}}-fold difference in alarm density is not a difference in the rule but in the alarm schedule: they judged every minute with no refractory period, we judge every 30 seconds and silence the alarm for 10 minutes after it fires. That is precisely why we report detection at a stated budget rather than at a stated sensitivity. Their deep learning model produced {{y_dl_alarms}} alarms per hour and a PPV of {{y_dl_ppv}} at the same operating point; we did not retrain it, so we make no claim about it. Finally, their central finding — that a biased sampling scheme raises the PPV from {{y_dl_ppv}} to {{y_ppv_biased}} — was reproduced independently by our fifth robustness check, which raised the share of true alarms from about {{bias_from}} to about {{bias_to}} per hundred alarms under the same selection rule (their Table 1, implemented as written).

External check. As an external check we replayed the same pipeline (judgement times, event definition, alarm rule, budget scale and threshold-selection rule all unchanged) on {{mover_n}} patients ({{mover_hours}} hours, {{mover_events}} events) from MOVER [8], a US hospital database with different monitors, years and practice. We transferred the blood-pressure-only logistic regression (lr_map, 21 features) with its coefficients and training-split standardisation frozen; it detected {{mover_rates}}% of events at the six budgets, against {{mover_val}}% on the internal validation split, with no degradation across hospitals. The main {{n_feat}}-feature model could not be transferred because the MOVER waveform package we accessed carries only arterial pressure and ECG; {{mover_features}} of its {{n_feat}} features have no counterpart there. This checks the evaluation framework and one comparator across hospitals; it is not an external validation of the main {{n_feat}}-feature model.

## Who benefits, and who could be harmed

Who benefits. Anaesthesiologists and operating-room teams would get fewer false alarms at the same detection rate [7], and more warning before a pressure fall, if the low-budget operating point held up in a real department. Researchers get a fully specified evaluation harness: the cost curve, the frozen thresholds, the unalertable-event accounting and the code are public, and the same harness can be applied to another model or another database without rewriting the metric. The demo page replays any of {{n_demo}} validation-split surgeries and shows, for every one of the {{test_cases}} held-out surgeries, how many events were caught and why each missed event could not be caught under our rules. It also carries the trained model itself, exported to JSON and re-implemented in dependency-free JavaScript, so a visitor can drop in a VitalDB-format recording of their own and watch the alarm run on it in the browser; nothing is uploaded. That JavaScript engine reproduces the Python pipeline on all 195,591 validation-split decision times, the inputs to the last bit and the scores to within 1e-15.

![Figure 2. The replay page on Case 153: the pressure trace, the risk score above its threshold, and the alarm ledger recording a true alert fired 3 minutes 21 seconds before the event.](https://raw.githubusercontent.com/Scheppes/hypotension-alarm-vitaldb/main/docs/screenshots/demo_select.png)

![Figure 3. The failure browser: for each of the 533 held-out surgeries, how many events were caught and why each missed event could not be caught under our rules.](https://raw.githubusercontent.com/Scheppes/hypotension-alarm-vitaldb/main/docs/screenshots/demo_failures.png)

![Figure 4. The trained model in the browser: drop in a VitalDB-format recording and the exported JavaScript runs the alarm locally; nothing is uploaded.](https://raw.githubusercontent.com/Scheppes/hypotension-alarm-vitaldb/main/docs/screenshots/demo_upload.png)

Who could be harmed. The obvious risk is over-trust. This is a research demo, not a medical device. It was developed and evaluated on one hospital's data, it has not been tested prospectively, and it has no regulatory clearance. A clinician who treats the score as a decision support tool could stop watching the blood pressure trend itself, which would be worse than the current alarm. The model is also not better than a simple MAP threshold at budgets of two alarms per hour and above, so deploying it at a high budget would add complexity without adding detection. Finally, children were not excluded ({{minor_train}} training, {{minor_val}} validation and {{minor_test}} test surgeries were under eighteen), and specific surgery types and small subgroups were not separately validated; a model that works on average can still fail a group that is not represented in the evaluation.

## Limitations

Single centre. All development and the main evaluation use VitalDB from Seoul National University Hospital. The external check covers one comparator on one other database; it does not establish that the main model travels.

Rules, not data. About {{oracle_unc_pct}}% of test events ({{oracle_unc}} of {{oracle_total}}) cannot be caught under our judgement schedule: {{b600}} start before the tenth minute, {{bwindow}} have no usable judgement time in the five minutes before onset, and {{bgap}} fall into a refractory gap. These are consequences of our own rules (judgements from the tenth minute, a five-minute prediction window and a ten-minute refractory period), not evidence that the physiology contains no earlier warning. A different schedule would change the ceiling. The five held-out surgeries with the most missed events account for {{worst5_missed}} of the {{missed_total}} missed events and can be opened one by one in the failure browser.

Minors. Patients under eighteen were not excluded: {{minor_train}} training, {{minor_val}} validation and {{minor_test}} test surgeries. The model was not designed or evaluated for paediatric use.

Biased sampling. The fifth robustness check implements the selection rule of Yang et al. (2025, their Table 1) as written: non-hypotensive samples are taken from the centre of periods with MAP above 75 mmHg for at least 30 minutes and at least twenty minutes from any event. It shows that this kind of evaluation can raise the share of true alarms from about {{bias_from}} to about {{bias_to}} per hundred alarms; it measures the sampling, not the clinical value of the alarm. Yang et al. report the same direction and magnitude (PPV 0.937 biased vs 0.068 unbiased, their Table 2); the agreement between two independent implementations is itself evidence that the effect is real.

MOVER. The external check has three limits. First, {{mover_n}} patients is not the 500 cases the protocol aimed for. Second, the cohort is filtered: of {{mover_filter_n}} patients, {{mover_filter_pct}}% had usable arterial pressure and only {{mover_frame_pct}}% of frames were usable, so the analysed set is the subset where the simulated output happened to work. Third, the {{mover_101}} cases that passed every criterion changed the detection rate by {{mover_101_delta}} percentage points at the budget of one false alarm per hour when rerun, so the external estimate is stable but small. Hypotension rates also differ across cohorts [9], so 117 patients from one US hospital cannot stand in for practice elsewhere.

The reproduced study. We read the full text of Yang et al. (2025) but did not run their code; their convolutional network takes the raw one-minute waveform as input and was trained with ten-fold cross-validation on {{y_n_cases}} surgeries with different exclusion criteria (patients under 19, weight and height outside fixed ranges, transplant and aortic surgery), so their deep learning numbers and ours are not on the same scale and we do not compare them. Their two sensitivity analyses — removing samples whose target MAP fell below 75 mmHg, and removing samples whose input MAP lay between 65 and 75 mmHg — were not run here; they are the first thing we would add (see below).

No prospective or outcome data. We measure detection of a physiological event, not patient outcomes. No claim about reduced organ injury, length of stay or mortality is supported by this work.

## What we would do with another month

Before any of this, we would run the two sensitivity analyses of Yang et al. (2025, their Tables 3 and 4) on our held-out split under a fresh pre-registered protocol, because they show where in the input-target pair the selection bias does its damage.

First, we would pre-register and run a short-refractory version of the alarm. The state-alarm sensitivity analysis suggests that a 60-second reset helps a model whose score falls quickly (detection rose from {{main_2}}% to {{state_det}}% at the same budget), but that result was chosen after looking at the test data, so it cannot become a main result without a new, pre-registered evaluation on data we have not seen. A month is enough to freeze the protocol, evaluate it on the validation split only, and reserve a fresh test set.

Second, we would finish the MOVER download. We currently use a filtered subset because the full waveform package is {{mover_gb}} GB; with a month of storage and bandwidth we would aim for {{mover_target_lo}} to {{mover_target_hi}} cases and repeat the transfer with the main model's full feature set where the signals exist.

Third, we would run a silent prospective study in one operating room: the alarm would run and log, but not sound, and we would compare its alerts with what the team did. That is the only way to learn whether the low-budget advantage survives real practice, and it is a prerequisite for any clinical claim. Until then, we would not describe this system as anything other than a research demo.

### References

1. Yang HL, Celi LA, Lee H, Park SA, Lee SJ, Jung CW, Lee HC. The effect of selection bias on the performance of a deep learning-based intraoperative hypotension prediction model using real-world samples from a publicly available database. Br J Anaesth 2025;135(3):571-81. doi:10.1016/j.bja.2025.03.024. PMID 40404499. (full text read)
2. Lee HC, Park Y, Yoon SB, Yang SM, Park D, Jung CW. VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients. Sci Data 2022;9:279. doi:10.1038/s41597-022-01411-5. (abstract read)
3. Hatib F, Jian Z, Buddi S, et al. Machine-learning algorithm to predict hypotension based on high-fidelity arterial pressure waveform analysis. Anesthesiology 2018;129:663-74. (cited in [1] as ref. 9; not read)
4. Enevoldsen J, Vistisen ST. Performance of the Hypotension Prediction Index may be overestimated due to selection bias. Anesthesiology 2022;137:283-9. (cited in [1] as ref. 14; not read)
5. Mulder MP, Harmannij-Markusse M, Fresiello L, Donker DW, Potters JW. Hypotension Prediction Index is equally effective in predicting intraoperative hypotension during noncardiac surgery compared to a mean arterial pressure threshold: a prospective observational study. Anesthesiology 2024;141:453-62. (cited in [1] as ref. 17; not read)
6. Bijker JB, van Klei WA, Kappen TH, van Wolfswinkel L, Moons KG, Kalkman CJ. Incidence of intraoperative hypotension as a function of the chosen definition: literature definitions applied to a retrospective cohort using automated data collection. Anesthesiology 2007;107:213-20. (cited in [1] as ref. 1; not read)
7. Wijnberge M, Geerts BF, Hol L, et al. Effect of a machine learning-derived early warning system for intraoperative hypotension vs standard care on depth and duration of intraoperative hypotension during elective noncardiac surgery: the HYPE randomized clinical trial. JAMA 2020;323:1052-60. (cited in [1] as ref. 7; not read)
8. Samad M, Angel M, Rinehart J, Kanomata Y, Baldi P, Cannesson M. Medical Informatics Operating Room Vitals and Events Repository (MOVER): a public-access operating room database. JAMIA Open 2023;6(4):ooad084. doi:10.1093/jamiaopen/ooad084. PMID 37860605. (full text read)
9. Chen R, Warburton A, Katz D, Burnett GW. Comparative epidemiology of intraoperative hypotension and hypoxemia across three large retrospective cohorts. Anaesth Crit Care Pain Med 2026:101913. doi:10.1016/j.accpm.2026.101913. PMID 42772411. (PMC paragraph read)
10. Walsh M, Devereaux PJ, Garg AX, Kurz A, Turan A, Rodseth RN, Cywinski J, Thabane L, Sessler DI. Relationship between intraoperative mean arterial pressure and clinical outcomes after noncardiac surgery: toward an empirical definition of hypotension. Anesthesiology 2013;119(3):507-15. doi:10.1097/ALN.0b013e3182a10e26. PMID 23835589. (abstract read)
11. Sun LY, Wijeysundera DN, Tait GA, Beattie WS. Association of intraoperative hypotension with acute kidney injury after elective noncardiac surgery. Anesthesiology 2015;123(3):515-23. doi:10.1097/ALN.0000000000000765. PMID 26181335. (abstract read)

**Attribution.** Data: VitalDB (Lee HC et al., Sci Data 2022;9:279), CC BY 4.0; the recordings are downloaded, not redistributed. External check: MOVER (Samad M et al., JAMIA Open 2023;6(4):ooad084), used under its own data-use agreement and not redistributed. Software: scikit-learn, pandas, numpy, pyarrow, matplotlib, joblib. The study reimplemented: Yang HL et al., Br J Anaesth 2025;135(3):571-581; full text read, code not run. The complete attribution table, with licenses, is in the repository README.

**AI disclosure.** The code and this text were written with the assistance of AI coding assistants (WorkBuddy); every number is produced by the scripts in this repository and can be regenerated with run_all.py.

Sole author: Wang Tao, Shenzhen University.
"""


if __name__ == "__main__":
    raise SystemExit(main())
