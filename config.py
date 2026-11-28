# -*- coding: utf-8 -*-
"""全部常量（第 1 期定，第 2 期步骤 A 修订）。

所有脚本都从这里 import，脚本里不写魔法数字。
改口径只改这里，三处（01/02/03）自动跟着变。

v2 修订（2026-11-27，第 2 期任务包步骤 A）：
  - EXPECTED_TOTAL_EVENTS 15,436 → 15,435（4 号、7 号两个脏病例重下洗净后重算）；
  - GENERATE_MINUTES_SINCE_ANESTART 改为 True；
  - MAP_baseline 改成「最早 300 个有效 MAP 的中位数」，并新增 MAP_valid_upto_t；
  - 新增 FEATURE_RULES_VERSION，进 build_manifest_key：规则一改，旧分片自动作废。

v3 追加（2026-11-27，第 3 期任务包 3.1–3.8）：文件末尾加「第 3 期：主模型」一段常量
（三个复杂度档、137 列特征的排除清单、重抽样次数与种子、「现状」阈值）。前两期的常量一个都没动。
"""
from pathlib import Path

# ---------------------------------------------------------------- 路径
REPO_ROOT = Path(__file__).resolve().parent          # repo/
PROJECT_ROOT = REPO_ROOT.parent                      # 项目目录

VITALDB_DIR = PROJECT_ROOT / "vitaldb"
CASES_DIR = VITALDB_DIR / "cases"
EVENT_SUMMARY_CSV = VITALDB_DIR / "event_summary.csv"
ART_CASES_TXT = VITALDB_DIR / "art_cases.txt"

DATA_DIR = REPO_ROOT / "data"
SHARDS_DIR = DATA_DIR / "shards"
REPORTS_DIR = REPO_ROOT / "reports"
RESULTS_DIR = REPO_ROOT / "results"          # 第 2 期起：表与图
MODELS_DIR = REPO_ROOT / "models"            # 第 2 期起：拟合好的模型

CASES_TABLE_CSV = DATA_DIR / "cases_table.csv"
SPLITS_JSON = DATA_DIR / "splits.json"
FEATURES_PARQUET = DATA_DIR / "features.parquet"
EVENTS_PARQUET = DATA_DIR / "events.parquet"          # 每行一次事件（第 2 期新增）
DATA_DICT_MD = DATA_DIR / "data_dictionary.md"
CHECKS_JSON = REPORTS_DIR / "phase1_checks.json"

CASES_URL = "https://api.vitaldb.net/cases"
PARQUET_URL_TEMPLATE = "https://api.vitaldb.net/{caseid}.parquet"
HTTP_HEADERS = {"User-Agent": "curl/8.5.0", "Accept": "*/*"}
HTTP_TIMEOUT_SEC = 600

# ---------------------------------------------------------------- 低血压事件
HYPOTENSION_THRESHOLD_MMHG = 65.0     # MAP 低于此值算低
EVENT_MIN_DURATION_SEC = 60           # 连续不少于这么多秒才算一次事件
EXPECTED_TOTAL_EVENTS = 15435         # 3,508 例上的事件总数（第 2 期步骤 A 洗净 4、7 号后重算；旧值 15436）

# ---------------------------------------------------------------- 判断时刻
CANDIDATE_FIRST_SEC = 600             # 候选时刻从第 600 秒起
CANDIDATE_STEP_SEC = 30               # 每 30 秒一个候选
INPUT_WINDOW_SEC = 600                # 条件 (a)：往前 10 分钟
INPUT_MIN_VALID_SEC = 300             # 条件 (a)：其中 MAP 有效秒数下限
MIN_REMAINING_SEC = 300               # 条件 (b)：之后至少还剩 5 分钟
HORIZON_SEC = 300                     # 标签窗：(t, t+300]
MIN_MAP_AT_T = 65.0                   # 条件 (c)：此刻 MAP 不低于 65

# ---------------------------------------------------------------- 特征
WINDOWS_SEC = (60, 180, 300, 600)     # 四个回看窗口
STATS = ("mean", "min", "std", "slope")
MIN_POINTS_IN_WINDOW = 10             # 窗口内有效点少于 10 个则统计量缺失
SLOPE_TO_PER_MINUTE = 60.0            # 斜率从「每秒」换成「每分钟」
SIGNALS = (                           # (列名前缀, CSV 里的列名)
    ("MAP", "ART_MBP"),
    ("SBP", "ART_SBP"),
    ("DBP", "ART_DBP"),
    ("HR", "HR"),
    ("SPO2", "PLETH_SPO2"),
    ("ETCO2", "ETCO2"),
    ("BT", "BT"),
)
BASELINE_EARLY_N = 300                # 新基线：取该病例最早的这么多个有效 MAP 值
BASELINE_WINDOW_SEC = 600             # 旧基线（第 1 期）用的头 600 秒；新定义下不再用它算基线
BASELINE_MIN_VALID = 300              # 病例有效 MAP 少于这个数就整例跳过（同时也是新基线的门槛）
MAP_MAX_WINDOW_SEC = 600              # MAP_w600_max
PP_WINDOW_SEC = 300                   # PP_w300_*
MAP_LOW_LEVELS = (("70", 70.0), ("75", 75.0))   # MAP_below{70,75}_sec_w600
MISSING_FRAC_WINDOW_SEC = 600         # *_missing_frac_w600

# ---------------------------------------------------------------- 背景列
BACKGROUND_COLS = ("age", "sex", "height", "weight", "bmi", "asa", "emop",
                   "department", "optype", "ane_type")
STRING_BACKGROUND_COLS = ("sex", "department", "optype", "ane_type")
INT_BACKGROUND_COLS = ("emop",)

# ---------------------------------------------------------------- 切分
SPLIT_SEED = 2026
SPLIT_RATIOS = (0.70, 0.15, 0.15)     # 两个边界：0.70 与 0.70+0.15
SPLIT_NAMES = ("train", "val", "test")
EVENT_DENSITY_MIN = 1.0               # 每份的事件密度必须落在这个区间
EVENT_DENSITY_MAX = 1.4
SEED_MAX_OFFSET = 20                  # 种子 2026 … 2046

# ---------------------------------------------------------------- 时间对齐（3.6）
ALIGN_CHECK_CASEIDS = (1, 10, 1001)
ALIGN_TOLERANCE_SEC = 5.0
# 3.6 的字面判据（两个绝对时刻相减 ≤5 秒）在这个数据集上不成立，因为 parquet 的 dt
# 是被平移到 2100-01-01 起算的刻度（case 1 的 min(dt) = 4102444800），而背景表
# casestart 全为 0。第 1 期据此没有生成 minutes_since_anestart；第 2 期总指挥拍板
# 放开，理由是全部 3,508 例的 max(sec) − caseend 中位只差 1 秒，说明 sec=0 就是记录
# 起点，两个时间列都是以记录起点为零的相对刻度（见 reports/phase1_report.md 第 4 期、
# 第 2 期任务包第 3 节）。
GENERATE_MINUTES_SINCE_ANESTART = True

# ---------------------------------------------------------------- 输出
BATCH_CASES = 250                     # 每 250 例写一个分片，便于中断续跑
FEATURE_RULES_VERSION = "2"           # 特征规则版本；进 build_manifest_key，改规则即作废旧分片
                                      # 1 = 第 1 期口径；2 = 新基线 + MAP_valid_upto_t + 麻醉时长

# ---------------------------------------------------------------- 门
MIN_ROWS = 1_000_000
MAX_MISSING_RATE = 0.30
MISSING_RATE_WHITELIST = ("asa", "minutes_since_anestart")
# 第 2 期步骤 A：新基线（最早 300 个有效值的中位数）在每个保留行上都算得出来，
# 所以 MAP_baseline / MAP_minus_baseline_w300 已从白名单里去掉（G5 要它们达标）。
ID_COLS = ("caseid", "subjectid", "t_sec", "split", "y",
           "in_event_input", "next_event_offset_sec")
POSITIVE_RATE_RANGE = (0.01, 0.30)
CHECK_SAMPLE_ROWS = 40                # 03 自检里独立重算的行数
CHECK_SAMPLE_SEED = 11

# ---------------------------------------------------------------- 第 3 期：主模型（梯度提升树）与中心图
# 第 3 期任务包 3.1–3.8。这里只放常量，口径的解释在 src\07_phase3_train.py 的文档字符串里。
P3_BUDGETS = (0.25, 0.5, 1.0, 2.0, 4.0, 6.0)      # 六档假警报预算（次/小时），第 2b 期定的刻度
P3_MODES = ("fixed", "state")                      # 固定型（主分析）/ 状态型（敏感性分析）
P3_BASELINES = ("rule_map", "rule_slope", "lr_map")  # 第 2 期的三个对照，原样沿用
P3_MAIN = "gbt_main"                               # 主模型
P3_MODELS = ("rule_map", "rule_slope", "lr_map", "gbt_main")
P3_SCORE_COLS = {"rule_map": "score_rule_map", "rule_slope": "score_rule_slope",
                 "lr_map": "score_lr_map", "gbt_main": "score_gbt"}
P3_N_QUANTILES = 401                               # 阈值扫描：分数的 401 个分位点（不许减点）
P3_CONFIGS = {                                     # 只差「树有多复杂」这一件事
    "A": {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 31, "min_samples_leaf": 20},
    "B": {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 15, "min_samples_leaf": 50},
    "C": {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 8, "min_samples_leaf": 200},
}
P3_GBM_EXTRA = {"early_stopping": False, "random_state": 2026}
P3_EXCLUDE_COLS = ("caseid", "subjectid", "t_sec", "split", "y", "in_event_input",
                   "next_event_offset_sec", "MAP_valid_upto_t")   # 145 − 8 = 137 列特征
P3_STRING_COLS = ("sex", "department", "optype", "ane_type")
P3_IMPUTE_MIN_MISSING = 0.01                       # 练习份缺失率不低于 1% 的数值列 → 中位数 + 指示列
P3_BOOT_N = 1000                                   # 按病人重抽样的次数
P3_BOOT_SEED = 2026
P3_CURRENT_PRACTICE_THRESHOLD = -65.0              # 「现状」= 1 分钟平均动脉压低于 65 就响（只算固定型）
P3_CURRENT_PRACTICE_MODEL = "rule_map_threshold65"
P3_METRIC_COLS = ("false_alarms_per_hour", "n_alarms", "n_true", "n_false", "ppv", "true_per_100_alarms",
                  "n_events", "n_detected", "detection_rate", "median_lead_min", "mean_lead_min",
                  "lead_per_event_min", "missed_fraction")
P3_MODEL_FILE = MODELS_DIR / "gbt_main.joblib"
P3_FROZEN_JSON = RESULTS_DIR / "phase3_frozen.json"
P3_TEST_RECORD = RESULTS_DIR / "phase3_test_record.json"

# ---------------------------------------------------------------- 中文标签（给数据字典用）
SIGNAL_LABELS = {
    "MAP": ("平均动脉压", "mmHg"),
    "SBP": ("收缩压", "mmHg"),
    "DBP": ("舒张压", "mmHg"),
    "HR": ("心率", "次/分"),
    "SPO2": ("脉搏血氧饱和度", "%"),
    "ETCO2": ("呼气末二氧化碳分压", "mmHg"),
    "BT": ("体温", "°C"),
}
STAT_LABELS = {
    "mean": "均值",
    "min": "最小值",
    "std": "样本标准差（自由度 n−1）",
    "slope": "最小二乘斜率（每分钟，把窗口内每个有效点当作 (秒, 值) 拟合）",
}
COLUMN_MEANINGS = {
    "caseid": ("病例号（一次手术）", "—"),
    "subjectid": ("病人号（一个人可有多台手术）", "—"),
    "t_sec": ("判断时刻，距记录开始的秒数", "秒"),
    "split": ("数据集划分：train / val / test（按病人切）", "—"),
    "y": ("标签：t 之后 300 秒内是否出现低血压事件起点", "0/1"),
    "in_event_input": ("审计：输入窗 (t−600, t] 内是否已有事件起点", "0/1"),
    "next_event_offset_sec": ("t 之后最近一次事件起点距 t 的秒数；之后没有事件则缺失", "秒"),
    "age": ("年龄", "岁"),
    "sex": ("性别（原始字符串 M/F）", "—"),
    "height": ("身高", "cm"),
    "weight": ("体重", "kg"),
    "bmi": ("体重指数", "kg/m²"),
    "asa": ("ASA 分级（原始值，缺失保留）", "级"),
    "emop": ("是否急诊手术", "0/1"),
    "department": ("手术科室", "—"),
    "optype": ("手术类型", "—"),
    "ane_type": ("麻醉方式", "—"),
    "minutes_since_record_start": ("判断时刻距记录开始的分钟数（= t/60）", "分钟"),
    "anestart_offset_min": ("麻醉开始相对记录开始的分钟数（负值表示麻醉早于记录开始）", "分钟"),
    "minutes_since_anestart": ("判断时刻距麻醉开始的分钟数", "分钟"),
    "MAP_w600_max": ("平均动脉压：600 秒窗口内有效值的最大值", "mmHg"),
    "PP_w300_mean": ("脉压（同一秒 SBP−DBP，两者都有值才算）：300 秒窗口内均值", "mmHg"),
    "PP_w300_std": ("脉压：300 秒窗口内样本标准差（n−1）", "mmHg"),
    "MAP_cv_w600": ("平均动脉压 600 秒窗口的变异系数（std ÷ mean）", "—"),
    "MAP_drop_from_w600": ("MAP_w60_mean − MAP_w600_mean（短窗比长窗低多少）", "mmHg"),
    "MAP_below70_sec_w600": ("往前 600 秒里 MAP 低于 70 mmHg 的秒数（缺失不算）", "秒"),
    "MAP_below75_sec_w600": ("往前 600 秒里 MAP 低于 75 mmHg 的秒数（缺失不算）", "秒"),
    "MAP_missing_frac_w600": ("往前 600 秒里 MAP 缺失的秒数 ÷ 600", "比例"),
    "HR_missing_frac_w600": ("往前 600 秒里心率缺失的秒数 ÷ 600", "比例"),
    "SPO2_missing_frac_w600": ("往前 600 秒里血氧缺失的秒数 ÷ 600", "比例"),
    "MAP_baseline": ("该病例最早的 300 个有效 MAP 值的中位数（有效值不足 300 个则缺失）", "mmHg"),
    "MAP_valid_upto_t": ("截至时刻 t（含 t），该病例累计有多少秒的有效 MAP", "秒"),
    "MAP_minus_baseline_w300": ("MAP_w300_mean − MAP_baseline", "mmHg"),
}
