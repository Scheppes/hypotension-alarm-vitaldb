# Intraoperative hypotension alarm, honestly measured

This repository contains an alarm that watches arterial blood pressure during surgery and warns before hypotension happens. It is an independent reimplementation and extension of a published model, evaluated on a held-out set of real surgeries from a public database. Everything reported here is produced by the scripts in this repository and can be rebuilt from the raw data with one command.

## What this is

The alarm is deliberately simple to describe: every 30 seconds from the tenth minute of an operation it looks at the preceding 10 minutes of routinely recorded vital signs, returns a risk score for mean arterial pressure falling below 65 mmHg for at least 60 s within the next 5 minutes, and fires when that score crosses a fixed threshold.

Independent reimplementation and extension of Yang HL et al., Br J Anaesth 2025;135(3):571-581 (PMID 40404499). We read the full text; the authors' code was not run. That study asked how selection bias inflates the reported performance of a hypotension predictor; we take its unbiased evaluation as the starting point and report detection at a fixed false-alarm budget.

The MAP threshold rule is the comparator both studies share, and the demo page runs this same model, exported to JSON, in the browser.

The point of the project is not a bigger area under the curve. It is a question that matters at the bedside: at a fixed, pre-declared rate of false alarms, how many real hypotensive events does the alarm catch, and how early? Three simple comparators (a blood-pressure rule, a trend rule, and a logistic regression on blood pressure only) are held to the same budget, so the main model has to earn its complexity.

## Results

The table below is the held-out test split, evaluated once at thresholds frozen on the validation split. The "budget" is the false-alarm rate the thresholds were chosen for; the "actual" column is what the alarm really produced, because a threshold can only approximate a budget.

| False alarms per hour (budget) | Actual false alarms per hour | Events detected: main model (%) | Events detected: best of three comparators (%) | Difference (95% CI), percentage points |
|---|---|---|---|---|
| 0.25 | 0.188 | 25.32 | 10.61 | +14.71 (+12.11 to +17.44) |
| 0.5 | 0.439 | 36.98 | 19.40 | +17.58 (+14.77 to +20.38) |
| 1 | 0.941 | 44.22 | 37.98 | +6.24 (+4.29 to +8.56) |
| 2 | 1.042 | 44.13 | 43.17 | +0.96 (−0.62 to +2.48) |
| 4 | 1.042 | 44.13 | 42.71 | +1.41 (−0.30 to +2.97) |
| 6 | 1.042 | 44.13 | 42.71 | +1.41 (−0.30 to +2.97) |

Held-out test split (533 surgeries, 2196 events), fixed-type alarms, evaluated once at frozen thresholds. "Best of three comparators" is the maximum of the three comparators at each budget.

Every number in that table can be read straight from two shipped files, without downloading data or running the pipeline: `results/phase3_curve_test.csv` (column `detection_rate`, and `false_alarms_per_hour` for the actual column) and `results/phase3_bootstrap_test.csv` (rows `gain_vs_envelope`). `results/phase3_test_record.json` holds the cohort sizes and the seeds.

At the pre-specified main comparison point (2 false alarms per hour) the main model and the best simple comparator could not be told apart: 44.13% versus 43.17% of hypotension events detected (difference +0.96 percentage points, 95% CI −0.62 to +2.48). At lower false-alarm budgets the main model detected more events (0.5 per hour: 36.98% versus 19.40%).

Two things are worth reading carefully in that table. First, the budget is an upper bound, not a promise: at about one false alarm per hour the model catches 44.22% of events while the best comparator catches 37.98%. Second, the gain shrinks as the budget grows, and at 4 and 6 per hour all four curves sit on a plateau - the frozen thresholds do not spend the extra budget, so the comparison there is not informative.

Figure: results/fig_phase3_test_main_zoom.png (detection vs false alarms per hour on the held-out test split, one point per false-alarm budget; dashed line = theoretical upper bound, star = current practice).

An interactive demo is in demo/index.html and online at https://scheppes.github.io/hypotension-alarm-vitaldb/demo/: replay any of 21 validation-split surgeries with four models and six false-alarm budgets, and open "Where it fails" to see, for every one of the 533 held-out surgeries, which events were caught and why each missed event could not be caught under our rules. Add ?mode=show to the address for a 155-second guided playback. A narrated recording of that playback is in video/demo_v2.mp4 (171 s); the cut embedded on Devpost and on YouTube opens with a 25-second problem statement and runs 196 s, and the file here is the same recording without that opening. The page also carries the trained model itself: models/gbt_main.json (300 trees, 180 KB) and a dependency-free JavaScript engine (src/demo_engine.js) that recomputes the 170 model inputs from a raw one-second CSV and scores it in the browser, so under "Try your own data" a visitor can drop in any VitalDB-format file (three examples are embedded for download) and watch the alarm run on it. Nothing is uploaded. The engine was checked against the Python pipeline on all 195,591 validation-split decision times: the 170 inputs agree to the bit and the scores to 1.1e-16.

## External check (MOVER)

Beyond the held-out split, the same pipeline - judgement times, event definition, alarm rule, budget scale and threshold-selection rule unchanged - was replayed on MOVER (Samad et al., JAMIA Open 2023;6(4):ooad084), a US operating-room database with different monitors, years and practice. The model transferred is the frozen blood-pressure-only comparator: 21 features, coefficients and training-split standardisation frozen, no refit. On 117 patients (471.4 hours, 450 events) it detected 15.33 / 23.33 / 34.00 / 45.78 / 46.67 / 46.67% of events at the six budgets, against 10.5 / 21.1 / 32.3 / 41.6 / 42.1 / 42.1% on the internal validation split. `results/mover_external.json` holds the whole result: thresholds, false alarms actually produced, patient-level intervals, the screening figures of the archive, the 101-case sensitivity rerun and the fingerprints of the coefficient and model files.

MOVER is public-access but carries its own data-use agreement, and registration is required (https://mover.ics.uci.edu/). **This repository redistributes nothing from it**: no waveform, no decoded series, no per-patient record, no per-case result. Site credentials are never committed either; the download step kept them in a local `.mover_auth` file, which is not shipped, and the decoder here only reads an archive you already have.

Reproducing the check therefore means getting the package yourself, decoding it (`src/12_mover_decode.py`, optional, the package is 404 GB) and replaying:

```
export MOVER_CACHE=/path/to/mover_series        (Windows: set MOVER_CACHE=...)
python src/12_mover_external.py                 # writes results/mover_external.json
```

This step sits deliberately outside `run_all.py`. The 18 steps there rebuild everything from VitalDB, which one script can download unattended; the external check needs a second archive, an account and about 15 GB of transfer to reach 117 patients, so it cannot belong to a run that has to finish by itself. Nothing in it is fitted either: given the decoded series the replay is deterministic, and the only randomness is the patient-level bootstrap (1,000 resamples, seed 2026).

## Evaluation protocol

Patients (not cases) were split 70 / 15 / 15 into train, validation and held-out test sets with a fixed seed (2026); no patient appears in two splits.

Thresholds and the model configuration were chosen on the validation split and frozen before the held-out test split was evaluated. The held-out test split was evaluated once, at the frozen thresholds; the cost curves were drawn on the validation split and the test split is a single-point confirmation.

The primary metric is the share of hypotension events detected at a fixed false-alarm budget; an alarm counts as true only if hypotension starts within 5 minutes, and each alarm silences the following 10 minutes.

A few details behind those sentences. An event is mean arterial pressure below 65 mmHg lasting at least 60 seconds. A judgement is made every 30 seconds, starting at minute 10, only when the preceding 10 minutes contain at least 300 seconds of valid blood pressure and the pressure at that moment is not already below 65 mmHg - the alarm is not allowed to claim credit for an event that has already started. Confidence intervals come from 1,000 bootstrap resamples of patients, not of rows. Six false-alarm budgets were fixed in advance (0.25 to 6 per hour); at each budget the threshold is the one that catches the most events within that budget, ties going to fewer false alarms and then to the higher threshold.

## Limitations

533 held-out surgeries from a single hospital database (VitalDB), plus one external check on MOVER that covers the evaluation framework and one comparator, not the main model (see External check); no prospective validation.

About 25.9% of test events cannot be caught under our own rules: judgements start at minute 10 and look 5 minutes ahead, and each alarm silences the following 10 minutes.

The data include a small number of patients under 18; they were not excluded.

State-type alarms (release when the score falls, re-arm after 60 s) raised the main model's detection to 55.05% at 1.469 false alarms per hour but lowered the blood-pressure-only logistic regression to 25.82%; this is reported as a sensitivity analysis, not as the main analysis.

When "hypotension" was redefined as MAP below 70 mmHg, the main model still led at false-alarm budgets of 1 per hour or less but not at higher budgets, because its frozen threshold no longer used the whole budget.

In pre-specified subgroups the advantage at 1 false alarm per hour held in most strata; small strata (fewer than 20 surgeries) are not interpretable.

This is a research demo, not a medical device.

Two further caveats do not fit in a single sentence. The comparison is honest about its own ceiling: even a perfect oracle working inside our rules would catch only about three quarters of the events, so the remaining quarter is a property of the alarm policy (when judgements are allowed, how long an alarm silences the next one), not of the data. And the model is trained on one hospital's practice; anaesthesia, monitoring and documentation differ elsewhere, which is exactly why no number here should be read as a clinical performance estimate.

## Reproduction

The raw data are downloaded into the sibling folder ..\vitaldb (about 2.7 GB of 1-Hz CSV files kept on disk; each of the 3,724 source files is 11-36 MB and is deleted after conversion; the download takes several hours - we measured 3-11 seconds per file).

Set up a fresh environment and run everything with one command:

```
python -m venv .venv
.venv\Scripts\activate            (Windows)
source .venv/bin/activate         (macOS / Linux)
python -m pip install -r requirements.txt
python run_all.py --check
python run_all.py
```

`--check` only looks: it verifies the Python and package versions, counts the raw CSV files and reports free disk space. The full run downloads what is missing (existing files are skipped), rebuilds every table and figure, and compares the feature-table fingerprint and the held-out record with the shipped ones.

After the download the computation is 18 steps. Two full reruns on the same 16-GB laptop took 9 minutes with 3 GB of memory free and 41 minutes with 1.5 GB free (the gradient-boosting steps page out below about 2.5 GB); close other programs first. The latest full rerun (2026-12-04) is archived in reports/phase5b_repro/run_all_summary.json.

Every shipped table is regenerated and must stay byte-identical; the held-out numbers are re-derived and must match the shipped record.

Run `run_all.py` only in a temporary clone of the repository, never in the folder where the results were produced. It refuses to start unless it is inside a clean git working tree, because the pipeline overwrites the shipped tables; a fresh `git clone` gives it exactly the state it expects.

### Version tags

The fifteen tags named `check-rN-before` and `check-rN-after` are acceptance snapshots: `-before` is the tree just before a revision, `-after` is the same tree once that revision had passed its acceptance script. They are the audit trail of the build, not releases, and `main` is always the submitted state.

## Repository layout

Every script is listed; paths are relative to the repository root.

| Path | What it does | Reads | Writes |
|---|---|---|---|
| `run_all.py` | runs every step below in order and checks that only the expected files changed | everything below | results/, models/, reports/, demo/ |
| `config.py` | every path and constant used by the scripts | nothing | nothing |
| `src/00_fetch_vitaldb.py` | downloads the raw cases, keeps the numeric tracks, resamples to 1 Hz, cleans | api.vitaldb.net | ../vitaldb/cases/*.csv |
| `src/00b_event_summary.py` | counts hypotension events per case | ../vitaldb/cases/*.csv | ../vitaldb/event_summary.csv |
| `src/01_split_patients.py` | splits patients 70 / 15 / 15 and builds the case table | ../vitaldb/event_summary.csv | data/cases_table.csv, data/splits.json |
| `src/02_build_features.py` | builds the judgement table and the 145-column feature table | ../vitaldb/cases/*.csv | data/features.parquet, data/events.parquet, data/shards/, data/data_dictionary.md |
| `src/03_check_phase1.py` | independent checks on the feature table | data/features.parquet | reports/phase1_checks.json |
| `src/04_fix_two_cases.py` | re-downloads and repairs two badly cleaned cases | ../vitaldb/cases/*.csv | ../vitaldb/cases/*.csv, reports/fix_two_cases.json |
| `src/05_alarm_sim.py` | reference implementation of the alarm rules | nothing | nothing |
| `src/06_baselines.py` | fits and evaluates the three comparators | data/features.parquet | results/phase2_*.csv, models/lr_map.joblib |
| `src/07_phase3_train.py` | fits the main model and freezes the thresholds | data/features.parquet | models/gbt_main.joblib, results/phase3_frozen.json, results/phase3_*.csv |
| `src/07_phase3_test.py` | evaluates the held-out split once, at the frozen thresholds | models/gbt_main.joblib, data/features.parquet | results/phase3_*_test.*, results/phase3_test_record.json |
| `src/08a_phase4_audit.py` | repeats the evaluation with a split by surgery instead of by patient | data/features.parquet | results/phase4/a_*.csv, models/gbt_case_split.joblib, reports/phase4a_report.md |
| `src/08b_phase4_audit.py` | stress tests: other definitions, biased sampling, per-case failures, state alarms | data/features.parquet | results/phase4/b_*.csv, reports/phase4b_report.md |
| `src/09_demo_page.py` | builds the offline demo page | results/phase3_scores_val.parquet, results/phase3_curve_val.csv | demo/index.html |
| `src/11_zoom_figure.py` | redraws the main figure with the x axis limited to 0-1.2 | results/phase3_curve_test.csv, results/phase3_oracle_fixed_test.json | results/fig_phase3_test_main_zoom.png |
| `src/features_fingerprint.py` | fingerprints the feature table column by column | data/features.parquet | data/features_fingerprint.json |
| `demo/index.html` | the offline demo (one file, no external resources) | nothing | nothing |
| `models/gbt_main.joblib` | the trained main model and its preprocessing constants (medians, indicator columns, one-hot categories, column order) | src/07_phase3_train.py | nothing |
| `models/lr_map.joblib` | the trained blood-pressure-only logistic regression used for the external check | src/07_phase3_train.py | nothing |
| `models/gbt_case_split.joblib` | the same architecture trained on the by-surgery split (robustness check) | src/08a_phase4_audit.py | nothing |
| `src/export_model_js.py` | exports the trained model to JSON (six numbers per node, baseline, preprocessing constants) | models/gbt_main.joblib | models/gbt_main.json |
| `models/gbt_main.json` | the exported model read by the demo page (300 trees, 4,500 nodes) | nothing | nothing |
| `src/demo_engine.js` | dependency-free JavaScript: feature rules of 02_build_features.py and preprocessing of 07_phase3_train.py, then tree traversal; verified against Python on 195,591 decision times | nothing | embedded in demo/index.html |
| `data/features_fingerprint.json` | the fingerprint the pipeline checks itself against | nothing | nothing |
| `LICENSE` | MIT license for the code | nothing | nothing |
| `src/make_video.py`, `src/make_natural.py` | the first (110 s) and second (155 s, Phase 6) demo videos; kept because the Phase 6 acceptance script reads their outputs | video/frames/, video/narration* | video/demo.mp4, video/demo_voiced.mp4, video/demo_natural.mp4, video/narration.json, video/narration.wav, video/narration_natural.json, video/narration_natural.wav |
| `src/make_video_v2.py` | builds the narrated demo video from the show-mode frames; SAPI narration, Windows Media Foundation muxing | demo/index.html, video/v2_frames/ | video/demo_v2.mp4, video/v2_narration.json, video/v2_narration.wav |
| `video/demo_v2.mp4` | the repository copy of the narrated demo, 171 s, 1920x1080, 10 fps, H.264 + AAC; the Devpost and YouTube cut adds a 25 s opening and runs 196 s | nothing | nothing |
| `src/written_description.py` | generates WRITTEN_DESCRIPTION.md from the frozen result files; the source of every number is written to reports/phase6_checks.json | results/, data/ | WRITTEN_DESCRIPTION.md |
| `src/12_mover_decode.py` | decodes the MOVER waveform package into one 1 Hz series per patient (optional; needs the 404 GB package and an account) | MOVER tar.gz or extracted XML | <cache>/<case>.npz, <cache>/manifest.json |
| `src/12_mover_external.py` | replays the frozen comparator on MOVER; not part of run_all.py because it needs the external data | <cache>/<case>.npz, models/lr_map.joblib, results/phase2_curve_val.csv | results/mover_external.json |
| `results/mover_external.json` | the external check: six budgets, patient-level intervals, screening, sensitivity, provenance | nothing | nothing |

## Attribution

| Item | What it is | License |
|---|---|---|
| VitalDB | The dataset: 3,724 surgical cases from 3,579 patients with high-fidelity vital signs, from Seoul National University Hospital; the 3,508 cases (3,376 patients) that passed quality control are the cohort used in this study | CC BY 4.0 |
| MOVER | The external-check dataset: operating-room waveforms and case records from a US hospital, used under its own data-use agreement and registration; no waveform or patient-level record is redistributed in this repository | not applicable (public access with registration) |
| Yang HL et al., Br J Anaesth 2025;135(3):571-581 (PMID 40404499) | The study this project reimplements and extends; full text read, code not run | not applicable |
| Lee HC, Park Y, Yoon SB, Yang SM, Park D, Jung CW. Sci Data 2022;9:279 | The dataset paper | not applicable |
| scikit-learn | Software: gradient-boosted trees, logistic regression, metrics | BSD 3-Clause |
| pandas | Software: tables and CSV input/output | BSD 3-Clause |
| numpy | Software: arrays and numerical work | BSD 3-Clause |
| pyarrow | Software: parquet input/output | Apache 2.0 |
| matplotlib | Software: all figures | PSF (Python Software Foundation) |
| joblib | Software: storing the fitted models | BSD 3-Clause |

Data: VitalDB (Lee HC, Park Y, Yoon SB, Yang SM, Park D, Jung CW. VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients. Sci Data 2022;9:279), licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changes we made: numeric tracks resampled to 1 Hz; out-of-range values removed; gaps of up to 120 s forward-filled.

The software license names above were read from the installed packages' metadata (License-Expression, then the license classifier, then the License field); they are not quoted from memory.

## AI disclosure

AI disclosure: the code in this repository and the text of this README were written with the assistance of AI coding assistants (WorkBuddy); every number is produced by the scripts in this repository and can be regenerated with run_all.py.

## License

Code: MIT License (see LICENSE).

The raw VitalDB recordings are not redistributed (download them with src/00_fetch_vitaldb.py); small derived files are included under the same CC BY 4.0 license: data/cases_table.csv, data/events.parquet, the blood-pressure traces of the replayed surgeries embedded in demo/index.html, and the three one-second sample recordings embedded in the same file for the upload panel.

Sole author: Wang Tao (Shenzhen University).
