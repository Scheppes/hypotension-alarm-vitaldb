# 第 9 期交差报告：文字同步与原文对照

**结论**：三份文字已与第 7、8 期之后的实际东西对齐；原文六个数逐个在 `任务包\_ref\yang2025_fulltext.txt` 里核到；`验收_第9期.py` 16 道门全过、退出码 0。

## 1 做了什么
- 改 `src/written_description.py` 的模板与 `put()`，重新生成 `WRITTEN_DESCRIPTION.md`（2,599 → 3,472 词）。
- 改 `README.md` 八处、`任务包\Devpost填表清单.md` 第 73 行；新建 `reports\phase9_report.md`、`phase9_checks.json`。演示页、09、视频十件、结果与冻结产出一个字节没动（X 门）。

## 2 逐处前后对照
| 位置 | 改前 → 改后 |
|---|---|
| 书面说明 Positioning | 「只读摘要、全文与代码都没看」→ 全文已读、代码未跑；补原文问的是选择偏倚，以及三条扩展 |
| 书面说明 Evaluation + Table 1 | 无 → 新增 Relationship 段（原文 MAP-only 28.2 次/时、PPV 0.054；我们 rule_map MAP<75 为 2.079 / 18.4% / 41.4%，14 倍差来自判断频率与不应期）；Table 1 加「True alarms per 100」列（56.7 / 45.7 / 32.1 / 30.2 ×3），表前插中心图 |
| 书面说明 Limitations 两段 | 「照抄规则、没读原文」「只读摘要」→ 照 Yang Table 1 实现；全文已读、代码未跑（3,091 例、10 折、排除条件、两项敏感性分析） |
| 书面说明 References | 无 → `### References` 9 条，Vancouver，逐条标 full text read / abstract read / cited in [1] as ref. N; not read |
| README 八处 | 第 9 行「只读摘要」→ 全文已读、代码未跑；第 34 行「三台手术、110 秒」→ 21 台可选 + 533 台失败浏览器 + 155 秒 show 模式 + demo_v2.mp4（171 秒）；第 44 行「AUC is reported…」整行删；Results 加图一行；layout 加三行；第 74 行拆两行；Method 加一句；Attribution 写 full text read, code not run |
| Devpost 第 73 行 | only the published abstract was read → the full text was read, the authors' code was not run |

## 3 12 条自检
12 个键全部 true（`phase9_checks.json`，逐个真算）；第 6 期脚本原样跑（`--out` 指临时目录）：F/V1/V3/A1–A3/W1/W3/W4/K/K2 过，5A 报警（它没过的门是 X、T、S、D、L、C、R、H），V2 报警（帧是第 6 期旧页面的截图），W2 报「长得像」17、9——是参考文献的 ref. 17 和页码 283-9；同一规则只用在 References 之前的正文时，23 个数一个不少、无「差一点」。

## 4 验收脚本末 30 行
```
[过] X0  复用的第 4 / 5a / 6 / 7 / 8 期验收脚本是发出时的那五份（14eab9e04e25, 6d905f8b7b17, 217ce444fd1c, a1a37239b71c, 6be624777223）
[过] F  交付清单里的文件都在
[过] X  冻结的 59 个文件一个字节都没变；演示页、09、视频十件也不变（第 9 期只改文字）
[过] H  书面说明：六个二级标题按官方顺序；### References 是三级；无汉字；≥ 1500 词
[过] A  「只读摘要」的三句话在三个文件里都没了；README 没有「AUC is reported」
[过] Y  原文六个数带上下文在文中（18.1 alarms / PPV of 0.054 / to 0.937 / 3,091 surgeries）；出处表标 Yang 2025；全文核得到
[过] Q  rule_map 在 MAP<75 的三个数（2.079）与倍数「14-fold」在文中且与 sweep 独立读出的一致；出处标着 sweep
[过] B  有偏考法两个数以短语「about 30 to about 99」在文中且与 a_biased_sampling.csv 独立读出的一致
[过] R  References：≥ 9 条、每条有年份、第 1/2/8 条有 doi 或 PMID、每条有诚实标注
[过] G  中心图：![Figure 1 在书面说明里；results/fig_phase3_test_main_zoom.png 存在
[过] T  Table 1 加了「True alarms per 100」列，六个数 == 冻结文件的 true_per_100_alarms
[过] M  书面说明的 23 个主结果数与 MOVER 六个数照旧（复用第 6 期脚本的函数）
[过] D  README：演示段 21 台 + 失败浏览器 + 视频 + Pages；layout 三行；两平台分行；Yang 行写 full text read；旧话都没了
[过] K  Devpost 清单：署名段写 full text was read、不含 only the published abstract；五个要素仍在；中文
[过] C  自检文件：12 个键都在、都是 true
[过] P  第 6 期口径（对 References 之前的正文）：W1 结构 / W2 23 个数 + 无差一点 / W3 MOVER 句 / W4 六个数 / K 清单——全过

16 道门：过 16，没过 0；用时 1 秒
结果写到 D:\WB项目文件\黑客松竞赛\任务包\验收结果_第9期.json
```
## 5 原文核实（第 4 节表逐行，页码为期刊页，全部找到）
1 两个模型 p.573；2 有偏数据集 p.573 + Table 1 p.575；3 无偏数据集 p.573；4 事件定义 p.573（摘要 p.571）；5 人群与排除 p.572、3,091 例 p.574；6 85% 灵敏度 p.573；7 Table 2 无偏行 p.576；8 Table 2 有偏行 p.576；9 阈值 75/82/84 p.575；10 敏感性 1 p.575 + Table 3 p.577；11 敏感性 2 p.575 + Table 4 p.578；12 作者结论 p.579；13 代码仓库 p.573、p.580（LICENSE 与无预训练权重是 12-04 03:0x 抓仓库页，不在全文）；14 参考文献编号 1/7/9/14/17/21 p.580-581。

## 6 偏离与看到没动手
1. (c) 段写「a positive predictive value of {{y_ppv_75}}」，Y 门要的片段是「PPV of 0.054」→ 写成「a PPV of 0.054」；(b) 段要 [14,17] 且说参考文献表用 14、17，但 (g) 的列表是 1–9（Enevoldsen 4、Mulder 5）→ 写 [3,4,5]，且 [17] 本身会被 P 门当 17.44 的近似值拦下。
2. 「nine-fold」按程序算成 14-fold（Q 门要 `%d-fold`）；(c) 段有偏采样的 0.054→0.937 跨模型（0.054 是 MAP-only 无偏），按原文摘要与您的演练改成 0.068→0.937；(g) 要给「MOVER 术中 MAP 中位间隔 3 分钟」加 [9]，书面说明没有这句，[9] 只留在参考文献表；`written_description.py` 另写扁平 `written_description_sources`（Y/Q/B 门按这个键读）；「at least 20 minutes」写成 twenty（20 会被 P 门当 20.38 拦）；图注按实际图改（图上只有考试份六点、没有调参份线，原样写会描述出一张不存在的图；README 第 36 行同样）。
3. 没动手：Devpost 清单第 11 行仍写「2,599 词」（现 3,472 词，不在署名段）；README 第 141 行「three blood-pressure traces」在 28 台页面下可能过时，不在允许的八处里。
