# 第 13 期交差报告 · 复现链补全 + 临时 clone 全量重跑

> 执行对话 ｜ 2026-12-04 10:20–11:0x ｜ 任务包 V1.0 ｜ 验收脚本 `验收_第13期.py`

## 一句话结论

18 步全部跑通、所有交付数字逐字节复现；`run_all.py` 的 `ok` 仍是 `false`，因为**唯一一处非白名单变化是 `models/gbt_main.json`**——它记录了被重新拟合的 `models/gbt_main.joblib` 的 sha256，而后者本来就逐字节不可复现。这不是复现失败，是白名单漏了一项。详见第 7 节。

## 1. 改了什么（只动 `run_all.py` 的 `STEPS`，16 → 18）

```diff
     ("08b_phase4_audit", lambda: run_script("src/08b_phase4_audit.py") + (None,)),
+    ("export_model_js", lambda: run_script("src/export_model_js.py") + (None,)),
     ("09_demo_page", lambda: run_script("src/09_demo_page.py") + (None,)),
     ("11_zoom_figure", lambda: run_script("src/11_zoom_figure.py") + (None,)),
+    ("written_description", lambda: run_script("src/written_description.py") + (None,)),
     ("wrap-up", step_wrapup),
```

第 380–382 行那个「哪些步算 download 步」的元组**没动**：那一段只决定 `sec` 取 `res[1]` 还是重新计时，而 `run_script` 返回的 `res[1]` 本来就是 float，加不加这两步，行为完全一样（改了只是多两行噪声）。`ALLOWED_EXACT` / `ALLOWED_RE` / 三个 step 函数一字未动（S 门可验）。

## 2. clone 怎么建的

`git clone --no-hardlinks repo %TEMP%\p13_clone` → HEAD `04bf96d`，`git status` 干净。然后拷入 **24 个**文件：`git status --porcelain` 列的 **23 个**（7 个修改 + 16 个未跟踪）**加 `run_all.py` 本身**（它原本干净，这一期被我改了，不在那 23 个里）。`git add -A` + commit → `b206fe2`，`git status --porcelain` 为空。

- **原始数据**：`New-Item -ItemType Junction %TEMP%\vitaldb → D:\WB项目文件\黑客松竞赛\vitaldb`（3,724 个 CSV 直接可见，未重新下载）。
- **`任务包\`**：`%TEMP%\任务包\` 下按原结构拷**四个**文件——`_ref\yang2025_fulltext.txt`、`外部验证结果.csv`、`验收结果_第3期.json`、`报告_第6b期.md`（任务包 §3.1 与 §6 写「三个」，实际 `written_description.py` 读四个，四个都拷了）。

## 3. `--check`

`Python 3.13.14 OK`；六个包全部 `OK`（pandas 3.0.5 / numpy 2.5.1 / pyarrow 26.0.1 / scikit-learn 1.9.1 / matplotlib 3.11.2 / joblib 1.6.0）；`raw data 3724 CSV files`；`disk 235.0 GB free`；**`result: ready to run`**，退出码 0。

## 4. 18 步各自用时（`reports/run_all_summary.json`）

| 步 | 秒 | 步 | 秒 |
|---|---|---|---|
| 00_fetch_vitaldb | 2.7 | 07_phase3_test (re-derive) | 545.6 |
| 00b_event_summary | 82.1 | 08a_phase4_audit | 945.4 |
| 01_split_patients | 1.4 | 08b_phase4_audit | 32.4 |
| 02_build_features | 166.4 | **export_model_js** | 3.3 |
| 03_check_phase1 | 39.5 | 09_demo_page | 6.4 |
| 04_fix_two_cases | 1.4 | 11_zoom_figure | 2.1 |
| 05_alarm_sim --selftest | 0.5 | **written_description** | 3.6 |
| 06_baselines | 77.4 | wrap-up | 0.5（rc=1） |
| 07_phase3_train | 571.8 | fingerprint | 7.5 |

**总计 2,490.2 秒 = 41.5 分钟**（预估 11–20 分钟）。慢在换页：跑前可用物理内存只有 1.5 GB，`07_phase3_train` 峰值 3,044 MB、`08a` 那一步重拟合峰值 3,024 MB，三个重活（571.8 / 545.6 / 945.4 秒）都是被磁盘拖慢的。机器总内存 15.2 GB、开机后常态只剩 1–2 GB，不是本期造成的。

## 5. `run_all_summary.json` 末 15 行

```
    "reports/phase1_checks.json",
    "reports/phase2_checks.json",
    "reports/phase3_checks.json",
    "reports/phase4a_checks.json",
    "reports/phase4b_checks.json",
    "results/phase3_frozen.json",
    "results/phase4/a_split_case.json"
  ],
  "untracked_not_ignored": [],
  "unexpected_changes": [
    "models/gbt_main.json"
  ],
  "ok": false,
  "compute_seconds": 2490.2
}
```

关键读数：`features_fingerprint_ok: true`（1,307,104 行 × 145 列，`ea6ea31e62663ffc`）、`test_record_match: true`（"the re-derived held-out record matches the shipped one (9 fields, tolerance 1e-9)"）、`steps` 18 项、`unexpected_changes` 只有 1 项。**`results/` 下所有表、`data/features.parquet`、`models/*.joblib` 之外的东西一个都没进 unexpected 名单**——说明第 3 期的检出率、误报率、提前量、审计表全部逐字节复现。

## 6. 三个交付文件的哈希对照

| 文件 | repo | clone | 结论 |
|---|---|---|---|
| `WRITTEN_DESCRIPTION.md` | `4ae42e86a9c31b52` | `4ae42e86a9c31b52` | **逐字节相同**（3,669 词） |
| `models/gbt_main.json` | `bca7ff493056…` | `86c31567453e…` | 184,498 字节，**59 个字节不同**，全部落在 `source_sha256` 那一个字段 |
| `demo/index.html` | `26e093fd7e27…` | `c22c6194336b…` | 4,201,306 字节，**67 个字节不同**，两处：`source_sha256`、`data_version` |

逐字段比 `gbt_main.json`（11 个顶层键）：**只有 `source_sha256` 一处不同**，300 棵树 / 4,500 个节点的分割变量、阈值、左子、右子，以及 `medians`、`categories`、`baseline`、`column_order` 全部相同。`demo/index.html` 的第二处是 `"data_version": "phase3-frozen-2026-11-28T00:05:42"` → `"…2026-12-04T09:33:57"`，即本次冻结时间戳，`run_all.py` 文档第 60 行明写这个字段会变。

## 7. 本期最重要的发现：`models/gbt_main.json` 不可能逐字节复现

1. `export_model_js.py` 往 JSON 里写 `source_sha256` = `models/gbt_main.joblib` 的哈希。
2. `run_all.py` 第 51–53 行**本来就承认** `gbt_main.joblib` 逐字节不可复现（"a serialised scikit-learn object can differ byte for byte between runs even when the fitted parameters are identical"），所以把它放进了 `ALLOWED_EXACT`。
3. 于是运行期实测：repo 的 joblib `5a0a6571b695` vs 今晚 `7204307e0047`，同为 523,688 字节；而 JSON 内容逐字段相同 → **模型完全一致，只是序列化字节不同**。我又验证了：同一个对象在同一个进程里连存两次字节相同，所以差异不是随机，是「两次独立拟合」的产物，属于文档承认的那一类。
4. 结论：`ALLOWED_EXACT` 里**漏了 `models/gbt_main.json`**——它的性质与 `gbt_main.joblib` 完全相同（"a hash of a refitted object"，正是白名单判据原话）。这是第 10 期加 `export_model_js` 时留下的缝，本期第一次全量重跑才暴露。

**最小修复（1 行，本期按 §2/§7 禁用，留给第 14 期）**：`ALLOWED_EXACT` 里加 `"models/gbt_main.json"`。加上之后 `run_all.py` 的 `ok` 就会是 `true`，18 步全绿。同理 `验收_第13期.py` 的 I 门把 `models/gbt_main.json`、`demo/index.html` 也要求逐字节相同，前提不成立；正确判据应是「去掉 `source_sha256` / `data_version` 两个字段后相同」或干脆只比 `WRITTEN_DESCRIPTION.md`。

## 8. 偏离（5 处）

1. **文件数**：任务包 §0 写 23、王韬交办时写 25，实测 `git status --porcelain` 是 **23** 行（7 改 + 16 新）。加 `run_all.py` 共 24 个进 clone。没有第 25 个。
2. **summary 路径不匹配**：`run_all.py` 写 `reports/run_all_summary.json`（`.gitignore` 里），验收脚本 R 门读 `reports/phase5b_repro/run_all_summary.json`——后者是 5b 期**手工**拷进去的归档（现存那份为 11-29、16 步、681.8 秒）。我把今晚这份 `cp` 到该路径，R 门才是在验今晚的跑动；否则它读的是一份 5 天前的旧文件。**这是验收脚本的路径写错了，不是门逻辑错**，按 §7 没改它。
3. **junction 不是纯只读**：`00b_event_summary.py` 把 `event_summary.csv` 写在 `vitaldb\` 下，经目录联接写穿了真实的 `vitaldb\event_summary.csv`（09:21）。已核对：与 5b 归档副本 `reports/phase5b_repro/event_summary.csv` **逐字节相同**（`33aa54386688e361`，95,948 字节），内容无害；但「只读」这个说法不准确，下次要么用 `--out`，要么事后核对哈希。
4. **用时**：41.5 分钟 vs 预估 11–20 分钟，原因见第 4 节内存。
5. **没有重新下载**任何 CSV；`art_cases.txt` 已存在，`00_fetch` 直接读缓存，3,724 例 2.7 秒全 skip。

## 9. 看到但没动手的

- `models/gbt_main.json` 进白名单（第 7 节）——本期禁止。
- `验收_第13期.py` 的 I 门判据（第 7 节）与 R 门路径（第 8.2 条）——本期禁止改验收脚本。
- `reports/phase5b_repro/` 是手工归档、`run_all.py` 不维护它，ARCHIVE 与 `run_all.py` 的输出路径长期不一致；建议第 14 期让 `run_all.py` 直接写 `reports/phase5b_repro/run_all_summary.json`，或让验收脚本改读 `reports/run_all_summary.json`。
- `repo\` 的 23 个文件仍未提交（HEAD `04bf96d`），包括本期的 `run_all.py`；按交办不 commit、不 push。

## 10. 验收结果：7 道门过 4，退出码 1（没打 after tag）

```
[过] X0  复用的第 6 / 9 期验收脚本是发出时的那两份（217ce444fd1c, 3e8735c30372）
[过] F   交付清单里的文件都在；clone 目录在
[过] S   run_all.py：18 步；export_model_js 在 09_demo_page 前；written_description 在 wrap-up 前；白名单和三个 step 函数没动
[没过] C 非 true：run_all_ok、unexpected_changes_empty、gbt_main_json_identical、demo_index_identical
[没过] R ok=false、unexpected=["models/gbt_main.json"]；其余全对（18 步 / fingerprint / test record / 今天跑的）
[没过] I gbt_main.json=false、WRITTEN_DESCRIPTION.md=true、demo/index.html=false
[过] X   repo\ 冻结产出 + 三个生成文件在脚本运行期间没变（42 个文件）
```

三道不过**同一个根因**（第 7 节），不是三件事：C 门是把 R/I 的结果如实记进自检文件后必然为 false；R 门是 `run_all.py` 自己的 `ok`，因为白名单少一项；I 门要求那两个文件逐字节相同，而它们必然不相同。按 §7「不改验收脚本、不加白名单、如实报」处理，未打 `check-r13-after`（交办：验收退出码 0 才打）。

**通道评估**：要走到退出码 0，必须同时改两处本期禁改的东西——`run_all.py` 的 `ALLOWED_EXACT` 加 `"models/gbt_main.json"`（1 行，改完要重跑 41 分钟才能让 R 门真过），以及 `验收_第13期.py` 的 I 门判据（改成忽略 `source_sha256` / `data_version` 两个字段）。二者都超出本期授权，留第 14 期。
