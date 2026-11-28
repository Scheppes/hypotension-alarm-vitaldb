# -*- coding: utf-8 -*-
"""04 · 修好 4 号、7 号两个没洗干净的病例文件（第 2 期步骤 A · 任务包 4.1）

为什么有这一步：这两个文件是第 1 期下载里最早的一批，没走 fetch.py 的越界过滤，
ART_MBP 里出现过 −61 mmHg 这种不可能的值，评委一眼就能看出没做基本清洗。

做四件事：
  1. 把原件复制到 vitaldb/cases/_backup_before_fix/（原件留着，以防万一）；
  2. 删掉原文件，调用 vitaldb/fetch.py 里的 fetch_one 重新下载并清洗
     （越界值置空、短暂断档用前值填补最多 120 秒）；
  3. 核对：每一列都在 LIMITS 的生理范围内；行数与修复前相同（清洗不增删行）；
  4. 打印修复前后的越界值个数与低血压事件数，并把记录写到 reports/fix_two_cases.json。

跑法（在仓库根目录）：
    python src\\04_fix_two_cases.py

重复跑是安全的：备份已存在时不再重下，只做核对（所以不会把修好的文件再删一次）。
退出码 0 = 两个文件都干净、行数没变；1 = 有问题，看输出。
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("fetch_vitaldb", Path(__file__).with_name("00_fetch_vitaldb.py"))
fetch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch)

BACKUP_DIR = C.CASES_DIR / "_backup_before_fix"
RECORD_JSON = C.REPORTS_DIR / "fix_two_cases.json"
DIRTY_CASES = (4, 7)


def count_events(sec, mbp):
    """低血压事件：MAP < 阈值且连续不少于 60 秒。返回（事件数、事件总秒数）。

    与 vitaldb/events.py、02_build_features.py 同一个规则：NaN 比较为 False，自然打断连续段。
    """
    low = (~np.isnan(mbp)) & (mbp < C.HYPOTENSION_THRESHOLD_MMHG)
    if not low.any():
        return 0, 0
    d = np.diff(low.astype(np.int8))
    starts = np.flatnonzero(d == 1) + 1
    ends = np.flatnonzero(d == -1) + 1
    if low[0]:
        starts = np.concatenate(([0], starts))
    if low[-1]:
        ends = np.concatenate((ends, [len(low)]))
    lengths = ends - starts
    keep = lengths >= C.EVENT_MIN_DURATION_SEC
    return int(keep.sum()), int(lengths[keep].sum())


def scan(path):
    """一个病例文件体检：行数、sec 范围、各列越界值、事件数、有效 MAP 个数。"""
    d = pd.read_csv(path)
    oob = {}
    for col, (lo, hi) in fetch.LIMITS.items():
        if col in d.columns:
            x = d[col].to_numpy(dtype=float)
            x = x[~np.isnan(x)]
            n = int(((x < lo) | (x > hi)).sum())
            if n:
                oob[col] = {"n": n, "min": round(float(x.min()), 3), "max": round(float(x.max()), 3)}
    mbp = d["ART_MBP"].to_numpy(dtype=float)
    n_ev, ev_secs = count_events(d["sec"].to_numpy(dtype=np.int64), mbp)
    ok = ~np.isnan(mbp)
    return {
        "rows": int(len(d)),
        "sec_min": int(d["sec"].min()),
        "sec_max": int(d["sec"].max()),
        "columns": [str(c) for c in d.columns],
        "oob": oob,
        "oob_total": int(sum(v["n"] for v in oob.values())),
        "n_events": n_ev,
        "event_secs": ev_secs,
        "n_valid_map": int(ok.sum()),
        "map_min": round(float(mbp[ok].min()), 3) if ok.any() else None,
        "map_max": round(float(mbp[ok].max()), 3) if ok.any() else None,
    }


def refetch(cid, expected_rows, attempts=4):
    """调 fetch.fetch_one 重新下载，最多试 attempts 次。

    为什么要重试：VitalDB 的服务器偶尔会在传输中途断开（SSL: UNEXPECTED_EOF_WHILE_READING）。
    fetch_one 对「已存在且大于 200 字节」的文件会跳过，所以写坏的半截文件必须先删掉，
    否则下一次会误以为已经下好了。验收用的三条标准：文件在、行数等于修复前、越界值 0。
    """
    path = C.CASES_DIR / ("%d.csv" % cid)
    msgs = []
    for k in range(attempts):
        msg = fetch.fetch_one(cid)
        msgs.append(msg)
        print("  第 %d 次 fetch_one 返回：%s" % (k + 1, msg), flush=True)
        if path.exists():
            st = scan(path)
            if st["rows"] == expected_rows and st["oob_total"] == 0:
                return st, msgs
            print("  ！这一次下下来不对（%d 行、越界值 %d 个），删掉重试" % (st["rows"], st["oob_total"]),
                  flush=True)
            path.unlink()
        time.sleep(3)
    return None, msgs


def main():
    if not RECORD_JSON.parent.exists():
        RECORD_JSON.parent.mkdir(parents=True, exist_ok=True)

    record = {"cases": {}, "backup_dir": str(BACKUP_DIR)}
    ok_all = True

    for cid in DIRTY_CASES:
        path = C.CASES_DIR / ("%d.csv" % cid)
        bak = BACKUP_DIR / ("%d.csv" % cid)
        print("")
        print("=" * 70, flush=True)
        print("  病例 %d" % cid, flush=True)
        print("=" * 70, flush=True)

        # 「修复前」的那一份：优先用原件；原件已经删掉（上一次中断）就用备份
        if path.exists():
            before = scan(path)
            before_src = "原件"
        elif bak.exists():
            before = scan(bak)
            before_src = "备份（上次运行在原文件删除后中断，未留下修好的文件）"
        else:
            raise SystemExit("病例 %d 的原文件和备份都不在，停下来" % cid)
        print("  修复前的样本来自：%s" % before_src, flush=True)

        if before["oob_total"] == 0:
            print("  已经是干净的（越界值 0 个），只做核对，不重下", flush=True)
            after = scan(path)
        else:
            if not bak.exists():
                BACKUP_DIR.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, bak)
                print("  已备份 → %s" % bak, flush=True)
            else:
                print("  备份已存在 → %s" % bak, flush=True)
            print("  修复前：%d 行，ART_MBP %s…%s，越界值 %d 个，事件 %d 次"
                  % (before["rows"], before["map_min"], before["map_max"],
                     before["oob_total"], before["n_events"]), flush=True)
            if path.exists():
                path.unlink()
                print("  已删除原文件", flush=True)
            print("  开始重新下载并清洗 …", flush=True)
            after, msgs = refetch(cid, before["rows"])
            if after is None:
                print("  ！重新下载多次都没成功，从备份恢复原文件（它仍是脏的）", flush=True)
                shutil.copy2(bak, path)
                ok_all = False
                record["cases"][str(cid)] = {"error": "fetch_one 多次失败：%s" % msgs, "before": before}
                continue

        print("  修复前：%d 行，sec %d–%d，越界值 %d 个 %s，事件 %d 次，有效 MAP %d 个"
              % (before["rows"], before["sec_min"], before["sec_max"], before["oob_total"],
                 before["oob"], before["n_events"], before["n_valid_map"]), flush=True)
        print("  修复后：%d 行，sec %d–%d，越界值 %d 个 %s，事件 %d 次，有效 MAP %d 个"
              % (after["rows"], after["sec_min"], after["sec_max"], after["oob_total"],
                 after["oob"], after["n_events"], after["n_valid_map"]), flush=True)

        rows_ok = after["rows"] == before["rows"]
        clean_ok = after["oob_total"] == 0
        print("  行数相同：%s；每一列都在生理范围内：%s"
              % ("是" if rows_ok else "否", "是" if clean_ok else "否"), flush=True)
        if not rows_ok:
            print("  ！行数变了（%d → %d），任务包要求清洗不增删行，这一条写在报告的偏离里"
                  % (before["rows"], after["rows"]), flush=True)
        if not clean_ok:
            print("  ！仍有越界值：%s" % after["oob"], flush=True)
        ok_all = ok_all and clean_ok

        record["cases"][str(cid)] = {"before": before, "after": after, "before_source": before_src,
                                     "before_from_backup": scan(bak) if bak.exists() else None,
                                     "rows_unchanged": bool(rows_ok), "clean": bool(clean_ok)}

    RECORD_JSON.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print("", flush=True)
    print("修复前后对照已写到：%s" % RECORD_JSON, flush=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
