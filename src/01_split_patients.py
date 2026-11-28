# -*- coding: utf-8 -*-
"""01 · 按病人切分 train / val / test，写 data/splits.json。

规则（任务包 3.5）：
  - 有效病例 = event_summary.csv 里的 caseid（3,508 个）；按 caseid 关联 subjectid，不许缺。
  - 病人去重排序 → RandomState(seed) 打乱 → 前 70% train，接着 15% val，剩余 test（按病人数，边界四舍五入）。
  - 同一个病人的所有手术必须落在同一份（按 subjectid 切，天然满足）。
  - 三份的事件密度（整病例口径：事件数之和 ÷ 监测小时之和）必须都在 1.0–1.4 次每小时，
    否则换种子 2026+1 … 2026+20；都不行就用 2026 并在报告里写明。

跑法（在仓库根目录）：python src\\01_split_patients.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


def round_half_up(x):
    """四舍五入（不用 Python 的银行家舍入）。"""
    return int(np.floor(x + 0.5))


def density_by_split(cases, split_of_subject):
    """cases: DataFrame[caseid, subjectid, n_events, dur_h]；返回每份的汇总与密度。"""
    d = cases.copy()
    d["split"] = d["subjectid"].map(split_of_subject)
    assert d["split"].notna().all(), "有病例没落到任何一份里"
    out = {}
    for name in C.SPLIT_NAMES:
        sub = d[d["split"] == name]
        events = float(sub["n_events"].sum())
        hours = float(sub["dur_h"].sum())
        out[name] = {
            "cases": int(len(sub)),
            "subjects": int(sub["subjectid"].nunique()),
            "events": int(sub["n_events"].sum()),
            "hours": round(hours, 2),
            "events_per_hour": round(events / hours, 4) if hours > 0 else float("nan"),
        }
    return out


def density_in_range(summary):
    return all(C.EVENT_DENSITY_MIN <= s["events_per_hour"] <= C.EVENT_DENSITY_MAX
               for s in summary.values())


def main():
    ev = pd.read_csv(C.EVENT_SUMMARY_CSV)
    table = pd.read_csv(C.CASES_TABLE_CSV, usecols=["caseid", "subjectid"])
    cases = ev[["caseid", "n_events", "dur_h"]].merge(table, on="caseid", how="left")
    if cases["subjectid"].isna().any():
        raise SystemExit("有 %d 个病例在背景表里找不到 subjectid" % int(cases["subjectid"].isna().sum()))
    cases["subjectid"] = cases["subjectid"].astype(np.int64)

    subjects = np.sort(cases["subjectid"].unique())
    n = len(subjects)
    b1 = round_half_up(C.SPLIT_RATIOS[0] * n)
    b2 = round_half_up((C.SPLIT_RATIOS[0] + C.SPLIT_RATIOS[1]) * n)
    print("有效病例 %d 例，病人 %d 人；切点 %d / %d" % (len(cases), n, b1, b2))

    chosen_seed, chosen_summary, chosen = None, None, None
    tried = []
    for offset in range(C.SEED_MAX_OFFSET + 1):
        seed = C.SPLIT_SEED + offset
        shuffled = np.random.RandomState(seed).permutation(subjects)
        split_of_subject = {}
        for name, part in zip(C.SPLIT_NAMES, (shuffled[:b1], shuffled[b1:b2], shuffled[b2:])):
            for s in part:
                split_of_subject[int(s)] = name
        summary = density_by_split(cases, split_of_subject)
        ok = density_in_range(summary)
        tried.append({"seed": seed, "density": {k: v["events_per_hour"] for k, v in summary.items()}, "ok": ok})
        print("  种子 %d：密度 %s  %s" % (seed, {k: v["events_per_hour"] for k, v in summary.items()},
                                        "通过" if ok else "不在 1.0–1.4"))
        if ok:
            chosen_seed, chosen_summary, chosen = seed, summary, {k: [int(x) for x in part] for k, part in
                                                                  zip(C.SPLIT_NAMES, (shuffled[:b1], shuffled[b1:b2], shuffled[b2:]))}
            break

    if chosen is None:
        seed = C.SPLIT_SEED
        shuffled = np.random.RandomState(seed).permutation(subjects)
        chosen_seed = seed
        chosen = {k: [int(x) for x in part] for k, part in
                  zip(C.SPLIT_NAMES, (shuffled[:b1], shuffled[b1:b2], shuffled[b2:]))}
        split_of_subject = {int(s): name for name, part in zip(C.SPLIT_NAMES, (shuffled[:b1], shuffled[b1:b2], shuffled[b2:])) for s in part}
        chosen_summary = density_by_split(cases, split_of_subject)
        print("  ！2026…%d 都没通过，按规则退回种子 %d" % (C.SPLIT_SEED + C.SEED_MAX_OFFSET, seed))

    payload = {
        "seed_used": int(chosen_seed),
        "n_subjects": int(n),
        "n_cases": int(len(cases)),
        "train": chosen["train"],
        "val": chosen["val"],
        "test": chosen["test"],
        "summary": chosen_summary,
        "seeds_tried": tried,
        "boundaries_subjects": [int(b1), int(b2)],
    }
    C.SPLITS_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(C.SPLITS_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    print("")
    print("种子 %d 通过；写入 %s" % (chosen_seed, C.SPLITS_JSON))
    for name in C.SPLIT_NAMES:
        s = chosen_summary[name]
        print("  %-5s 病例 %4d  病人 %4d  事件 %5d  监测 %7.1f 小时  密度 %.3f 次/小时"
              % (name, s["cases"], s["subjects"], s["events"], s["hours"], s["events_per_hour"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
