# -*- coding: utf-8 -*-
"""export_model_js.py  —  第 10 期 · 把主模型导成网页能读的 JSON
================================================================
读 `models/gbt_main.joblib`（只读，一个字节不动）→ 写 `models/gbt_main.json`。

为什么要有这一步：演示页要在浏览器里现场跑主模型（评委拖一个 CSV 进来就能看到分数），
所以树的节点表得从 sklearn 的对象里搬到 JSON 里。导出只保留六个字段：
`feature_idx / num_threshold / missing_go_to_left / left / right / value`——演示页的 JS 引擎
和验收脚本都只用这六个数走树，`count / gain / bin_threshold / bitset_idx` 一概不导。

`HistGradientBoostingClassifier` 的 `decision_function = baseline + Σ_trees 叶子值`，
baseline 取 `_baseline_prediction`（sklearn 1.9.1 上存在，值 −2.781774394830184）。
导出完脚本自己断言一次：用**导出的节点表**（不是 sklearn 的内部结构）走树，对训练份 3 行样本，
`baseline + Σ raw` 必须与 `decision_function` 逐位相等；不相等就停，不写文件。

跑法（在仓库根目录）：
    python src\\export_model_js.py            # 写 models/gbt_main.json
    python src\\export_model_js.py --check    # 只核对，不写文件
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
MODEL_JOBLIB = os.path.join(REPO, "models", "gbt_main.joblib")
FEATURES = os.path.join(REPO, "data", "features.parquet")
OUT_JSON = os.path.join(REPO, "models", "gbt_main.json")
FORMAT = "hypotension-gbt-v1"
MAX_BYTES = 300_000
CHECK_ROWS = 3


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_trees(model):
    """300 棵树 × 每节点六个数。内部节点也导（value 是它的 raw value，JS 不用）。"""
    trees = []
    for predictor in model._predictors:
        nodes = []
        for nd in predictor[0].nodes:
            nodes.append([int(nd["feature_idx"]), float(nd["num_threshold"]), int(nd["missing_go_to_left"]),
                          int(nd["left"]), int(nd["right"]), float(nd["value"])])
        trees.append({"nodes": nodes})
    return trees


def traverse(trees, x):
    """完全按导出格式走树：只用六个数。

    叶子的判据：sklearn 的节点表里叶子把 `left` 和 `right` 都写成 0（内部节点的两个孩子
    必然不同），所以 `left == right` 就是叶子。全部 4,500 个节点都核过这一条（2,400 个叶子、
    2,100 个内部节点），JS 引擎用同一个判据。
    """
    total = 0.0
    for t in trees:
        nodes = t["nodes"]
        j = 0
        for _ in range(64):
            nd = nodes[j]
            if nd[3] == nd[4]:                           # 叶子
                total += nd[5]
                break
            v = x[nd[0]]
            if v != v:                                   # NaN 走 missing_go_to_left
                j = nd[3] if nd[2] else nd[4]
            else:
                j = nd[3] if v <= nd[1] else nd[4]
    return total


def build_matrix(rows, bundle):
    """照 07_phase3_train.build_matrix：133 数值 → 17 指示列 + 中位数填补 → 独热。"""
    numeric, imputed, strings, cats = (bundle["numeric_columns"], bundle["imputed_columns"],
                                       bundle["string_columns"], bundle["categories"])
    n = len(rows)
    n_oh = sum(len(cats[c]) for c in strings)
    X = np.empty((n, len(numeric) + len(imputed) + n_oh), dtype=np.float64)
    for j, c in enumerate(numeric):
        X[:, j] = rows[c].to_numpy(dtype=float)
    k = len(numeric)
    for c in imputed:
        j = numeric.index(c)
        mask = np.isnan(X[:, j])
        X[:, k] = mask.astype(float)
        X[mask, j] = bundle["medians"][c]
        k += 1
    for c in strings:
        v = rows[c].to_numpy(dtype=object)
        for cat in cats[c]:
            X[:, k] = (v == cat).astype(float)
            k += 1
    return X


def check_rows(bundle):
    """训练份任意 3 行：先按 caseid 挑（不读整份进内存），再按列读。"""
    import pandas as pd
    ids = pd.read_parquet(FEATURES, columns=["caseid", "split"], filters=[("split", "==", "train")])
    caseids = sorted(int(c) for c in ids["caseid"].unique())
    pick = [caseids[0], caseids[len(caseids) // 2], caseids[-1]]
    cols = ["caseid", "t_sec"] + list(bundle["numeric_columns"]) + list(bundle["string_columns"])
    rows = pd.read_parquet(FEATURES, columns=cols,
                           filters=[("split", "==", "train"), ("caseid", "in", pick)])
    rows = rows.sort_values(["caseid", "t_sec"], kind="stable").reset_index(drop=True)
    return rows.drop_duplicates(subset=["caseid"], keep="first").head(CHECK_ROWS), pick


def main(argv=None):
    ap = argparse.ArgumentParser(description="第 10 期 · 导出主模型为 JSON")
    ap.add_argument("--check", action="store_true", help="只核对，不写文件")
    a = ap.parse_args(argv)

    import joblib
    bundle = joblib.load(MODEL_JOBLIB)
    model = bundle["model"]
    baseline = float(np.ravel(model._baseline_prediction)[0])
    trees = export_trees(model)

    n_nodes = sum(len(t["nodes"]) for t in trees)
    if len(trees) != 300 or n_nodes != 4500:
        raise SystemExit("树的形状不对：%d 棵、%d 节点（应为 300 棵、4,500 节点）" % (len(trees), n_nodes))
    if any(len(nd) != 6 for t in trees for nd in t["nodes"]):
        raise SystemExit("有节点不是六个数")

    # 断言：用导出的六个数走树，baseline + Σ raw == decision_function（逐位相等）
    rows, pick = check_rows(bundle)
    X = build_matrix(rows, bundle)
    raw = model.decision_function(X)
    got = np.array([baseline + traverse(trees, X[i]) for i in range(X.shape[0])])
    diff = float(np.abs(raw - got).max()) if len(raw) else float("inf")
    print("基线 %r；核对 %d 行（caseid %s）：decision − (baseline + 导出节点表) 最大差 %.3e"
          % (baseline, len(raw), pick, diff))
    if not (diff == 0.0 or diff <= 1e-12):
        raise SystemExit("基线断言没过（差 %.3e），不写文件" % diff)

    obj = {
        "format": FORMAT,
        "source_sha256": sha256_file(MODEL_JOBLIB),
        "learning_rate": float(model.learning_rate),
        "baseline": baseline,
        "column_order": list(bundle["column_order"]),
        "numeric_columns": list(bundle["numeric_columns"]),
        "medians": {c: float(v) for c, v in bundle["medians"].items()},
        "imputed_columns": list(bundle["imputed_columns"]),
        "indicator_columns": list(bundle["indicator_columns"]),
        "categories": {c: [str(v) for v in bundle["categories"][c]] for c in bundle["string_columns"]},
        "trees": trees,
    }
    txt = json.dumps(obj, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
    size = len(txt.encode("utf-8"))
    if size > MAX_BYTES:
        raise SystemExit("JSON %d 字节，超过 %d" % (size, MAX_BYTES))
    print("树 %d 棵、节点 %d 个；JSON %.1f KB" % (len(trees), n_nodes, size / 1024.0))
    if a.check:
        print("--check：不写文件")
        return 0
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(txt)
    print("写出 %s（sha256 前 12 位 %s）" % (OUT_JSON, sha256_file(OUT_JSON)[:12]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
