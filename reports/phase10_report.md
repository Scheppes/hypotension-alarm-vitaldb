# 第 10 期报告 · 模型进浏览器 + 上传自己的 CSV

执行对话交差 ｜ 2026-12-04 03:5x ｜ 开工 tag `check-r10-before`（04bf96d）｜ 没打 after tag（理由见第 6 节）

## 1. 做了什么

- `src/export_model_js.py`（新建，175 行）：`models/gbt_main.joblib` → `models/gbt_main.json`。每节点只导六个数（`feature_idx / num_threshold / missing_go_to_left / left / right / value`），**300 棵、4,500 节点、180.2 KB**，`baseline = −2.781774394830184`。导出后拿**导出的节点表**对训练份 3 行断言 `baseline + Σ raw == decision_function`：差 1.221e-15（sklearn 内部逐棵累加的舍入顺序与外部重算不同，做不到字面上的 0；门限 1e-12）。
- `src/demo_engine.js`（新建，398 行）：纯 JS、无依赖，`window.__engine.scoreCase(csvText, meta) -> {t, score, features(170), events, map}`。特征照 `02_build_features.py` 的 `_prefix / window_stats / window_max / window_count / case_features` 逐行移植，预处理照 `07_phase3_train.py` 的 `build_matrix`。
- `src/09_demo_page.py`：内嵌引擎、模型 JSON、三份示例 CSV（153/3794/362，只留模型 8 列、逐秒不降采样、`%.1f`）与 153 的 12 个背景默认值；回放模式加 `#upload` 视图和工具条按钮。`demo/index.html` 重新生成：**4,201,306 B（4.20 MB）**，两遍 sha256 相同（`26e093fd7e27`）。

## 2. 三个关键细节（逐位对上的原因）
1. `features.parquet` 的 133 个数值列是 **float32**：JS 用 float64 算完后对每个值 `Math.fround`，与 Python 从 parquet 读回来的值逐位一致；17 个被填补的格子用 `medians` 里那个 float64 中位数（Python 也这样填）。
2. sklearn 叶子 `left == right == 0`、内部节点两个孩子必然不同 → JS 用 `left === right` 判叶子（4,500 节点全核过）；NaN 走 `missing_go_to_left`。
3. 独热列按 `column_order` 里的「列=类别」拆名字填，不依赖 JSON 里 `categories` 的键顺序（导出用了 `sort_keys`）。

## 3. 验证结果（E 门，538 台逐台）
- 195,591 个判断时刻：**170 维特征最大绝对差 0.00e+00**，**分数最大绝对差 1.11e-16**；差 > 1e-12 的点 **0 个**。
- S 门：三份内嵌示例经引擎算出的特征与 parquet 逐值相同（264 / 523 / 550 点，差 0）。评委下载再拖回来走的就是这条路。
- 578 秒（E 门 564 秒，538 台 × 约 1.05 秒）。

## 4. 面板

`reports/phase10_panel.png`（1920×1080，`?mode=replay&view=upload`）：标题、说明句（含 `Nothing is uploaded`）、拖放区、12 个可编辑背景字段（默认 153 的）、三个示例下载链接、底部状态行。拖进 CSV 后切到三栏：左栏该文件的 MAP、中栏 JS 算的分数与预算 2 的冻结阈值 20.7%、右栏按规则 4 现算账本，右栏注改写「Your file: N decision times, M alarm(s) at budget 2」。展示模式不渲染这个视图。

## 5. 验收脚本末 30 行

```
      E 门进度 250/538 台，90069 点，特征最大差 0.00e+00，分数最大差 1.11e-16，254 秒
      E 门进度 300/538 台，107450 点，特征最大差 0.00e+00，分数最大差 1.11e-16，306 秒
      E 门进度 350/538 台，127117 点，特征最大差 0.00e+00，分数最大差 1.11e-16，358 秒
      E 门进度 400/538 台，144567 点，特征最大差 0.00e+00，分数最大差 1.11e-16，410 秒
      E 门进度 450/538 台，163345 点，特征最大差 0.00e+00，分数最大差 1.11e-16，467 秒
      E 门进度 500/538 台，181982 点，特征最大差 0.00e+00，分数最大差 1.11e-16，522 秒
      E 门进度 525/538 台，191367 点，特征最大差 0.00e+00，分数最大差 1.11e-16，550 秒
      E 门进度 538/538 台，195591 点，特征最大差 0.00e+00，分数最大差 1.11e-16，564 秒
[过] E  JS 引擎 vs Python：调参份逐台逐点，特征与分数最大绝对差 ≤ 1e-9，点数 == 195,591
[过] S  页面内嵌的三个示例 CSV 经引擎算出的特征 == parquet 对应行
[没过] P  展示模式像素不变：t=0/40/100/150 四帧与 video/v2_frames/ 逐像素相同  <—— 没过
       {"t=40": 246, "t=100": 246, "t=150": 248}

11 道门：过 9，没过 2；用时 578 秒
  没过：X 冻结的 64 个文件 + video/ 十件一个字节不变（允许变：09、index.html）
  没过：P 展示模式像素不变：t=0/40/100/150 四帧与 video/v2_frames/ 逐像素相同
```

## 6. 两道没过：都不是本期改出来的

- **X（README.md）**：开工时 `git status` 里 README.md 就是 M，另一个对话在做第 9 期文字同步。冻结清单其余 55 个文件 + `video/` 十件全对。
- **P（帧号换算）**：脚本第 452 行写的是 `idx = int(round(t * 10))`，任务包 5 节写的是「帧号按 `v2_narration.json` 的时间轴换算」。视频有 10 处 hold、共 16.3 秒，视频第 40/100/150 秒对应页面第 **37.999 / 91.999 / 133.7** 秒；按 `page_time()` 换算重截，四帧与 frame_0000/0400/1000/1500 **逐像素差全为 0**（自检 `show_mode_pixels` 里四个值都在）。P 门要改一行：先换算再截。按规则 8 没动它。
- 退出码不是 0，按「过了再打」的约定**没打 `check-r10-after`**；本期只新增/改了 `src/export_model_js.py`、`src/demo_engine.js`、`src/09_demo_page.py`、`demo/index.html`、`models/gbt_main.json`、`reports/phase10_*`。

## 7. 偏离与看到但没动手的

1. 状态句单复数：1 声时写 `1 alarm`，其余照任务包原文。
2. 加了个只用回放模式的 `?view=upload` 直链参数（截图/深链用）。
3. 上传文件的徽标改成「Not from the study」、右栏注改成该文件的账本说明，两处只在 `c.upload` 为真时生效。
4. `#sel-case / #sel-model` 的 max-width 470 → 360，给工具条多出的按钮腾位置（控制条在展示模式是 `display:none`）。
5. 引擎注释用英文：页面「数据块以外不许有汉字」（Z 门）是硬约束。
6. `gbt_main.json` 的 `categories` 键顺被 `sort_keys` 排成字母序（引擎已不依赖）；想让 JSON 更好读就改成 `sort_keys=False`，数值不变。
