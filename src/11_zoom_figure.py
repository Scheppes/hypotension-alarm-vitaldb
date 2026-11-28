# -*- coding: utf-8 -*-
"""Zoomed-in version of the main test-split figure.

The main figure (``results/fig_phase3_test_main.png``) shares one x axis from 0 to
6 false alarms per hour, so at a low false-alarm budget the four curves sit on top
of each other in the left fifth of the plot. This script redraws the same content
with the x axis limited to 0-1.2 so the low-budget region can be read.

It reads only the frozen summary tables - four small files, no row-level data:

* ``results/phase3_curve_test.csv``            (detection rate and median lead time at the six budgets)
* ``results/phase3_curve_val.csv``             (the validation-split curve, same table for the other split)
* ``results/phase3_bootstrap_test.csv``        (bootstrap confidence intervals, not drawn here)
* ``results/phase3_oracle_fixed_test.json``    (theoretical upper bound, drawn as a dashed line)

It never touches the feature table or any per-row, per-case or per-event file.

Usage (from the repository root)
--------------------------------
    python src/11_zoom_figure.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

CURVE_TEST = C.RESULTS_DIR / "phase3_curve_test.csv"
CURVE_VAL = C.RESULTS_DIR / "phase3_curve_val.csv"
BOOT_TEST = C.RESULTS_DIR / "phase3_bootstrap_test.csv"
ORACLE_TEST = C.RESULTS_DIR / "phase3_oracle_fixed_test.json"
OUT_PNG = C.RESULTS_DIR / "fig_phase3_test_main_zoom.png"

MODELS = ["rule_map", "rule_slope", "lr_map", "gbt_main"]
MAIN = "gbt_main"
# Same colours as the full-size figure, and the labels the demo page uses.
STYLE = {
    "rule_map": ("#c0392b", "Rule: MAP below a threshold"),
    "rule_slope": ("#2c7fb8", "Rule: MAP falling too fast"),
    "lr_map": ("#27ae60", "Logistic regression, MAP only"),
    "gbt_main": ("#6c3483", "Main model (gradient-boosted trees)"),
}
CURRENT = "rule_map_threshold65"
XMAX = 1.2


def load():
    """Read the four frozen summary tables and return what the figure needs.

    The validation curve and the bootstrap table are not drawn: the first confirms
    that both splits were evaluated on the same grid (six budgets, four scorers),
    the second is printed as a sanity check so the reader can see the interval
    behind the main comparison point.
    """
    cv = pd.read_csv(CURVE_TEST)
    val = pd.read_csv(CURVE_VAL)
    boot = pd.read_csv(BOOT_TEST)
    oracle = json.loads(ORACLE_TEST.read_text(encoding="utf-8"))

    grid = sorted(set(float(b) for b in cv["budget"]))
    if sorted(set(float(b) for b in val["budget"])) != grid:
        raise SystemExit("the validation and test curves do not use the same budgets")
    if set(cv["model"]) != set(val["model"]):
        raise SystemExit("the validation and test curves do not use the same scorers")
    ci = boot[(boot["mode"] == "fixed") & (boot["model"] == MAIN) & (abs(boot["budget"].astype(float) - 2) < 1e-9)]
    if len(ci) == 1:
        r = ci.iloc[0]
        print("main model, 2 false alarms per hour: %.3f (%.3f to %.3f)"
              % (float(r["detection_rate"]), float(r["detection_lo"]), float(r["detection_hi"])))
    return cv[cv["mode"] == "fixed"], oracle


def main():
    fixed, oracle = load()
    rate = float(oracle["detection_rate"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(19.2, 10.8), dpi=100, sharex=True,
                                   gridspec_kw={"height_ratios": [1.30, 1.00], "hspace": 0.12})
    fig.subplots_adjust(left=0.075, right=0.975, top=0.905, bottom=0.135)

    for m in MODELS:
        color, label = STYLE[m]
        d = fixed[fixed["model"] == m].sort_values("budget")
        x = d["false_alarms_per_hour"].to_numpy(dtype=float)
        y1 = d["detection_rate"].to_numpy(dtype=float)
        y2 = d["median_lead_min"].to_numpy(dtype=float)
        ax1.plot(x, y1, color=color, linewidth=3.2 if m == MAIN else 2.4, marker="o",
                 markersize=13 if m == MAIN else 10, markeredgecolor="white", markeredgewidth=1.6,
                 zorder=6, label=label)
        ax2.plot(x, y2, color=color, linewidth=3.2 if m == MAIN else 2.4, marker="o",
                 markersize=13 if m == MAIN else 10, markeredgecolor="white", markeredgewidth=1.6, zorder=6)

    rate = float(oracle["detection_rate"])
    ax1.axhline(rate, color="#333333", linestyle=(0, (5, 3)), linewidth=2.0, zorder=3,
                label="Theoretical upper bound (oracle, zero false alarms): %.1f%%" % (100 * rate))

    cp = fixed[fixed["model"] == CURRENT]
    if len(cp) == 1:
        xi = float(cp["false_alarms_per_hour"].iloc[0])
        ax1.scatter([xi], [float(cp["detection_rate"].iloc[0])], s=620, marker="*", color="#111111",
                    edgecolor="white", linewidth=1.2, zorder=9,
                    label="Current practice: alarm at MAP < 65 (validation split)")
        ax2.scatter([xi], [float(cp["median_lead_min"].iloc[0])], s=620, marker="*", color="#111111",
                    edgecolor="white", linewidth=1.2, zorder=9)

    for ax, ylab in ((ax1, "Detection rate of hypotensive events"),
                     (ax2, "Median lead time of detected events (min)")):
        ax.scatter([0], [0], s=150, marker="o", facecolor="white", edgecolor="#555555",
                   linewidth=1.6, zorder=5, label="No alarm" if ax is ax1 else None)
        ax.grid(alpha=0.30, linewidth=1.0)
        ax.set_ylabel(ylab, fontsize=15)
        ax.set_xlim(left=-0.02, right=XMAX)
        ax.tick_params(labelsize=13)

    ax1.scatter([0], [0], s=150, marker="o", facecolor="white", edgecolor="#555555", linewidth=1.6, zorder=5)
    ax1.set_ylim(-0.02, 0.80)
    ax2.set_ylim(bottom=-0.12, top=2.70)
    ax2.set_xlabel("False alarms per hour", fontsize=15)
    ax1.set_title("Test split (evaluated once; thresholds frozen on the validation split) - "
                  "the low false-alarm region, x axis 0 to 1.2", fontsize=17, pad=14)
    ax1.legend(fontsize=12.5, loc="upper left", framealpha=0.95)

    note = ("Alarm policy: score >= threshold; 600-s refractory period; 300-s prediction horizon. "
            "Each circle is one of the six pre-specified budget points (0.25, 0.5, 1, 2, 4, 6 per hour); "
            "at 1.04 per hour the last three budgets coincide.\n"
            "Numbers: results/phase3_curve_test.csv and results/phase3_oracle_fixed_test.json. "
            "This is the same content as fig_phase3_test_main.png, zoomed in.")
    fig.text(0.5, 0.015, note, ha="center", va="bottom", fontsize=12.5, color="#666666", linespacing=1.5)

    fig.savefig(OUT_PNG, facecolor="white")
    plt.close(fig)
    print("written:", OUT_PNG)
    return 0


if __name__ == "__main__":
    sys.exit(main())
