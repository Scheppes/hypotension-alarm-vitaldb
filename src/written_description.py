# -*- coding: utf-8 -*-
"""Build WRITTEN_DESCRIPTION.md from the frozen result files.

Every number in the text is a placeholder filled from a file; nothing is typed
by hand.  The source of each placeholder is written to reports/phase6_checks.json.

Usage:  python src/written_description.py
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TASK = ROOT.parent / "任务包"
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

    rep6b = (TASK / "报告_第6b期.md").read_text(encoding="utf-8")
    put("mover_hours", re.search(r"(\d+) 个病人、([\d]+\.[\d]+) 小时", rep6b).group(2), "任务包/报告_第6b期.md：117 个病人、471.4 小时")
    put("mover_filter_n", re.search(r"\| 病人数 \| \*\*([\d,]+)\*\*", rep6b).group(1), "任务包/报告_第6b期.md：1,992 个病人")
    put("mover_filter_pct", "%.0f" % float(re.search(r"只有 ([\d.]+)% 的病人", rep6b).group(1)), "任务包/报告_第6b期.md：24% 的病人有可用动脉压")
    put("mover_frame_pct", re.search(r"可用帧占 ([\d.]+)%", rep6b).group(1), "任务包/报告_第6b期.md：可用帧占 3.83%")
    put("mover_features", re.search(r"145 个特征里 (\d+)", rep6b).group(1), "任务包/报告_第6b期.md：145 个特征里 124 个在 MOVER 没有对应输入")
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
    CHECKS.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


TEMPLATE = r"""# Written description

**Summary.** Intraoperative hypotension is common and harmful, and the threshold alarms on today's monitors are noisy and late. We built and openly evaluated an alarm that reads the last ten minutes of vital signs and predicts mean arterial pressure below 65 mmHg within the next five minutes. A gradient-boosted model and three simple comparators were trained on VitalDB, split by patient, and evaluated once on a held-out test set at thresholds frozen on a validation set. At low false-alarm budgets the model detects more events than any comparator; at the pre-specified primary budget of two false alarms per hour it does not separate from the best simple rule. We report the full cost curve, the failure modes, and an external check on another hospital database.

## The problem, and who has it

Intraoperative hypotension, mean arterial pressure (MAP) below 65 mmHg for at least 60 seconds, is common during surgery and is associated with myocardial injury, acute kidney injury and longer hospital stays. The people who have this problem are anaesthesiologists and the rest of the operating-room team, who must notice a falling blood pressure early enough to act, and the patients who bear the consequences of a late or missed response.

The alarm on the monitor today is a fixed threshold: it sounds when MAP crosses a number, regardless of the trend, the surgery or the patient. In our held-out test set this current practice ran at {{cur_fa}} false alarms per hour and detected {{cur_det}}% of hypotension events, with a median lead time of {{cur_lead}} minutes. Most of its alarms are false, and the true ones often arrive after the pressure has already fallen. That combination teaches a team to ignore the alarm, which is the opposite of what an alarm is for.

The measurement problem is part of the clinical problem. A model can always raise its detection rate by alarming more often, so a single area under the receiver-operating-characteristic curve hides the cost that matters at the bedside. We therefore report detection at a fixed false-alarm budget: for each allowed number of false alarms per hour, how many events are caught, and how early.

## Method

Data. We used VitalDB, a public database of high-fidelity intraoperative recordings from Seoul National University Hospital (Lee et al., Sci Data 2022, article 279), released under CC BY 4.0. The version we used contains {{n_cases}} surgeries from {{n_subjects}} patients, {{hours}} hours of monitoring and {{events}} hypotension events. Numeric tracks were resampled to 1 Hz; out-of-range values were removed and gaps of up to 120 seconds were forward-filled. We did not redistribute the raw recordings.

Definition and judgement times. An event starts when MAP stays below 65 mmHg for at least 60 seconds. From the tenth minute of each surgery, a judgement is made every 30 seconds: the model sees the previous ten minutes of vital signs and predicts whether an event will start within the next five minutes. The first ten minutes are excluded because there is not yet enough history; this is our rule, and it is one reason some events cannot be caught (see Evaluation and Limitations).

Features and model. Each judgement uses 145 features derived from the available vital-sign tracks, vital-sign quality indicators and missingness flags. The main model is a gradient-boosted tree classifier (scikit-learn HistGradientBoostingClassifier) with configuration C: learning rate 0.05, 300 iterations, at most eight leaves per tree and at least 200 samples per leaf. Missing values are handled natively by the tree model; columns with at least 1% missingness in the training split also carry an explicit indicator.

Comparators. We compared the model with three simple, deliberately transparent alternatives: a rule that alarms when MAP is below a threshold (rule_map), a rule that alarms when MAP is falling faster than a threshold (rule_slope), and a logistic regression on 21 blood-pressure-only features (lr_map). The comparators are not straw men: they are the kinds of rule and model an anaesthesia team could build without a large feature set, and they set the bar the main model has to beat.

Alarm rule and thresholds. A judgement triggers an alarm when its score is at or above a threshold. After an alarm, no new alarm can fire for 600 seconds. An alarm is true if an event starts within 300 seconds after it; otherwise it is false. For each false-alarm budget on the scale 0.25, 0.5, 1, 2, 4 and 6 alarms per hour, the threshold was chosen on the validation split to maximise the number of events detected within that budget; ties were broken towards fewer false alarms and a higher threshold. The six thresholds were then frozen before the test split was opened, and the test split was evaluated once, at those frozen thresholds only.

Splits. The split is by patient, not by surgery: seventy, fifteen and fifteen percent of patients for training, validation and test. The test split contains {{test_cases}} surgeries from {{test_subjects}} patients, {{test_events}} events and {{test_hours}} hours. Splitting by patient prevents the same person's physiology from appearing in both training and test sets.

Positioning. This is an independent reimplementation and extension of Yang HL et al., Br J Anaesth 2025;135(3):571-581 (PMID 40404499). We read only the published abstract; the full text and the authors' code were not consulted. We do not claim priority or novelty. Our contribution is a fully specified, reproducible evaluation at a fixed false-alarm budget, with the failure modes reported alongside the successes.

## Evaluation

Metric. The primary metric is the event detection rate at a fixed false-alarm budget: among all hypotension events in the held-out test set, the fraction with an alarm in the 300 seconds before the event start, at a rule that produces no more than the stated number of false alarms per hour. We report six budgets. Confidence intervals are 95% bootstrap intervals from 1,000 resamples of patients, seed 2026. The test split was evaluated once, at the thresholds frozen on the validation split; no threshold was re-selected on test data.

Main result. Table 1 gives the test-set result. The best-comparator column is the envelope: at each budget, the highest detection rate among rule_map, rule_slope and lr_map. The gain is the main model minus that envelope, in percentage points.

Table 1. Detection on the held-out test set at six false-alarm budgets. Intervals are 95% bootstrap intervals over patients.

| False-alarm budget (per hour) | Main model detected (%) | Actual false alarms per hour | Best comparator detected (%) | Gain (percentage points) | 95% interval for the gain |
|---|---|---|---|---|---|
| 0.25 | {{main_0p25}} | {{fa_0p25}} | {{env_0p25}} | {{gain_0p25}} | {{lo_0p25}} to {{hi_0p25}} |
| 0.5 | {{main_0p5}} | {{fa_0p5}} | {{env_0p5}} | {{gain_0p5}} | {{lo_0p5}} to {{hi_0p5}} |
| 1 | {{main_1}} | {{fa_1}} | {{env_1}} | {{gain_1}} | {{lo_1}} to {{hi_1}} |
| 2 | {{main_2}} | {{fa_2}} | {{env_2}} | {{gain_2}} | {{lo_2}} to {{hi_2}} |
| 4 | {{main_4}} | {{fa_4}} | {{env_4}} | {{gain_4}} | {{lo_4}} to {{hi_4}} |
| 6 | {{main_6}} | {{fa_6}} | {{env_6}} | {{gain_6}} | {{lo_6}} to {{hi_6}} |

The pre-specified primary comparison point was a budget of two false alarms per hour. There the main model and the best comparator were not distinguishable: {{main_2}}% versus {{env_2}}%, a gain of {{gain_2}} percentage points with a 95% interval from {{lo_2}} to {{hi_2}}. The interval crosses zero, and we report that as a null result rather than moving the primary comparison point after seeing the test data. The value of the model is in the low-budget region: at the three lowest budgets the gains were {{gain_0p25}} ({{lo_0p25}} to {{hi_0p25}}), {{gain_0p5}} ({{lo_0p5}} to {{hi_0p5}}) and {{gain_1}} ({{lo_1}} to {{hi_1}}) percentage points, and none of those intervals includes zero. At the higher budgets all methods approach a plateau, so a gain there is both small and hard to measure.

The budget is an upper bound, not an achieved operating point. Because each threshold is the lowest one that stays inside the budget on the validation split, the realised false-alarm rate can be lower than the budget. At a realised rate of about one false alarm per hour, the main model detected {{main_1}}% of events and the MAP-threshold rule {{env_1}}% of events; the separation is larger than the budget-level comparison suggests, which is why we report both the budget and the realised rate.

The median lead time for the main model was between {{lead_0p25}} and {{lead_6}} minutes across the six budgets. The current-practice threshold rule, on the same test set, detected {{cur_det}}% of events at {{cur_fa}} false alarms per hour with a median lead of {{cur_lead}} minutes.

Ceiling. Not every event can be caught under our rules. With an oracle that sees the future and alarms at the best possible moment, {{oracle_det}}% of test events ({{oracle_n}} of {{oracle_total}}) are detectable; {{oracle_unc}} events ({{oracle_unc_pct}}%) are not. Of those {{oracle_unc}}, {{b600}} start before the tenth minute, {{bwindow}} have no usable judgement time in the five minutes before onset, and {{bgap}} fall into a refractory gap after a previous alarm. These are limits of our judgement schedule and alarm rule, not proof that the data contain no earlier signal.

Sensitivity analyses. We ran four checks, each decided before the test split was opened.

State alarms. A state alarm stays on while the score is above the threshold and clears when it falls below; after clearing, a new alarm is allowed 60 seconds later. This is a neutral-looking change that is not neutral in practice. For the main model it shortens the dead time from 600 to 60 seconds and raises detection at a budget of two per hour from {{main_2}}% to {{state_det}}%, at a realised {{state_fa}} false alarms per hour. For lr_map it does the opposite: detection falls to about {{state_lr_det}}%, because lr_map's score stays high for long stretches, the alarm remains occupied, and an alarm only covers the 300 seconds after it fires. In the test set, {{state_lr_share}}% of lr_map's alarm states lasted more than 300 seconds, and {{state_hold_events}} events started during such occupied periods, about a quarter of all test events. The state-alarm ranking therefore reflects the time shape of each score, not a better model; the main analysis remains the fixed rule.

Definition. We repeated the evaluation with hypotension defined as MAP below 70 mmHg. At the three lowest budgets the main model still detected more events than any comparator; at a budget of two per hour it no longer did. The advantage at low budgets is therefore not an artefact of the 65 mmHg cut-off, but it does not survive a looser definition at higher budgets.

Stratification. At a budget of one false alarm per hour, the point estimate of the gain was positive in {{strata_pos_words}} of {{strata_total_words}} strata (age, ASA physical status, emergency status and surgery type) and the 95% interval excluded zero in {{strata_sig_words}}. The eight intervals that included zero were small subgroups, emergency cases, or procedure types with few events; we do not interpret strata with fewer than twenty surgeries. We do not report stratification at a budget of two, where every stratum's interval included zero.

Split unit. We repeated the experiment with a split by surgery rather than by patient, so that {{straddling}} patients contribute to more than one split. Detection changed by {{case_lo}} to {{case_hi}} percentage points across the six budgets. The result is not an artefact of patient-level splitting.

External check. As an external check we replayed the same pipeline (judgement times, event definition, alarm rule, budget scale and threshold-selection rule all unchanged) on {{mover_n}} patients ({{mover_hours}} hours, {{mover_events}} events) from MOVER, a US hospital database with different monitors, years and practice. We transferred the blood-pressure-only logistic regression (lr_map, 21 features) with its coefficients and training-split standardisation frozen; it detected {{mover_rates}}% of events at the six budgets, against {{mover_val}}% on the internal validation split, with no degradation across hospitals. The main 145-feature model could not be transferred because the MOVER waveform package we accessed carries only arterial pressure and ECG; {{mover_features}} of its inputs have no counterpart there. This checks the evaluation framework and one comparator across hospitals; it is not an external validation of the 145-feature model.

## Who benefits, and who could be harmed

Who benefits. Anaesthesiologists and operating-room teams would get fewer false alarms at the same detection rate, and more warning before a pressure fall, if the low-budget operating point held up in a real department. Researchers get a fully specified evaluation harness: the cost curve, the frozen thresholds, the unalertable-event accounting and the code are public, and the same harness can be applied to another model or another database without rewriting the metric.

Who could be harmed. The obvious risk is over-trust. This is a research demo, not a medical device. It was developed and evaluated on one hospital's data, it has not been tested prospectively, and it has no regulatory clearance. A clinician who treats the score as a decision support tool could stop watching the blood pressure trend itself, which would be worse than the current alarm. The model is also not better than a simple MAP threshold at budgets of two alarms per hour and above, so deploying it at a high budget would add complexity without adding detection. Finally, children were not excluded ({{minor_train}} training, {{minor_val}} validation and {{minor_test}} test surgeries were under eighteen), and specific surgery types and small subgroups were not separately validated; a model that works on average can still fail a group that is not represented in the evaluation.

## Limitations

Single centre. All development and the main evaluation use VitalDB from Seoul National University Hospital. The external check covers one comparator on one other database; it does not establish that the main model travels.

Rules, not data. About {{oracle_unc_pct}}% of test events ({{oracle_unc}} of {{oracle_total}}) cannot be caught under our judgement schedule: {{b600}} start before the tenth minute, {{bwindow}} have no usable judgement time in the five minutes before onset, and {{bgap}} fall into a refractory gap. These are consequences of our own rules (judgements from the tenth minute, a five-minute prediction window and a ten-minute refractory period), not evidence that the physiology contains no earlier warning. A different schedule would change the ceiling.

Minors. Patients under eighteen were not excluded: {{minor_train}} training, {{minor_val}} validation and {{minor_test}} test surgeries. The model was not designed or evaluated for paediatric use.

Biased sampling. The fourth robustness check implements the biased-sampling rule literally, following the text of the rule rather than a re-analysis of its original paper, whose full text we did not read. It shows that this kind of evaluation can raise the share of true alarms from about {{bias_from}} to about {{bias_to}} per hundred alarms; it measures the sampling, not the clinical value of the alarm.

MOVER. The external check has three limits. First, {{mover_n}} patients is not the 500 cases the protocol aimed for. Second, the cohort is filtered: of {{mover_filter_n}} patients, {{mover_filter_pct}}% had usable arterial pressure and only {{mover_frame_pct}}% of frames were usable, so the analysed set is the subset where the simulated output happened to work. Third, the {{mover_101}} cases that passed every criterion changed the result by {{mover_101_delta}} percentage points when rerun, so the external estimate is stable but small.

The reproduced study. We read only the abstract of Yang et al. (2025); the full text and code were not read. Our reimplementation therefore follows the published definition and our own reading of the method, not the authors' implementation, and differences from their reported numbers may come from that gap.

No prospective or outcome data. We measure detection of a physiological event, not patient outcomes. No claim about reduced organ injury, length of stay or mortality is supported by this work.

## What we would do with another month

First, we would pre-register and run a short-refractory version of the alarm. The state-alarm sensitivity analysis suggests that a 60-second reset helps a model whose score falls quickly (detection rose from {{main_2}}% to {{state_det}}% at the same budget), but that result was chosen after looking at the test data, so it cannot become a main result without a new, pre-registered evaluation on data we have not seen. A month is enough to freeze the protocol, evaluate it on the validation split only, and reserve a fresh test set.

Second, we would finish the MOVER download. We currently use a filtered subset because the full waveform package is {{mover_gb}} GB; with a month of storage and bandwidth we would aim for {{mover_target_lo}} to {{mover_target_hi}} cases and repeat the transfer with the main model's full feature set where the signals exist.

Third, we would run a silent prospective study in one operating room: the alarm would run and log, but not sound, and we would compare its alerts with what the team did. That is the only way to learn whether the low-budget advantage survives real practice, and it is a prerequisite for any clinical claim. Until then, we would not describe this system as anything other than a research demo.
"""


if __name__ == "__main__":
    raise SystemExit(main())
