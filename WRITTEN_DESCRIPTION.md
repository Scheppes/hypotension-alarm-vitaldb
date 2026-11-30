# Written description

**Summary.** Intraoperative hypotension is common and harmful, and the threshold alarms on today's monitors are noisy and late. We built and openly evaluated an alarm that reads the last ten minutes of vital signs and predicts mean arterial pressure below 65 mmHg within the next five minutes. A gradient-boosted model and three simple comparators were trained on VitalDB, split by patient, and evaluated once on a held-out test set at thresholds frozen on a validation set. At low false-alarm budgets the model detects more events than any comparator; at the pre-specified primary budget of two false alarms per hour it does not separate from the best simple rule. We report the full cost curve, the failure modes, and an external check on another hospital database.

## The problem, and who has it

Intraoperative hypotension, mean arterial pressure (MAP) below 65 mmHg for at least 60 seconds, is common during surgery and is associated with myocardial injury, acute kidney injury and longer hospital stays. The people who have this problem are anaesthesiologists and the rest of the operating-room team, who must notice a falling blood pressure early enough to act, and the patients who bear the consequences of a late or missed response.

The alarm on the monitor today is a fixed threshold: it sounds when MAP crosses a number, regardless of the trend, the surgery or the patient. In our held-out test set this current practice ran at 0.589 false alarms per hour and detected 26.00% of hypotension events, with a median lead time of 1.82 minutes. Most of its alarms are false, and the true ones often arrive after the pressure has already fallen. That combination teaches a team to ignore the alarm, which is the opposite of what an alarm is for.

The measurement problem is part of the clinical problem. A model can always raise its detection rate by alarming more often, so a single area under the receiver-operating-characteristic curve hides the cost that matters at the bedside. We therefore report detection at a fixed false-alarm budget: for each allowed number of false alarms per hour, how many events are caught, and how early.

## Method

Data. We used VitalDB, a public database of high-fidelity intraoperative recordings from Seoul National University Hospital (Lee et al., Sci Data 2022, article 279), released under CC BY 4.0. The version we used contains 3,508 surgeries from 3,376 patients, 12,651 hours of monitoring and 15,435 hypotension events. Numeric tracks were resampled to 1 Hz; out-of-range values were removed and gaps of up to 120 seconds were forward-filled. We did not redistribute the raw recordings.

Definition and judgement times. An event starts when MAP stays below 65 mmHg for at least 60 seconds. From the tenth minute of each surgery, a judgement is made every 30 seconds: the model sees the previous ten minutes of vital signs and predicts whether an event will start within the next five minutes. The first ten minutes are excluded because there is not yet enough history; this is our rule, and it is one reason some events cannot be caught (see Evaluation and Limitations).

Features and model. Each judgement uses 145 features derived from the available vital-sign tracks, vital-sign quality indicators and missingness flags. The main model is a gradient-boosted tree classifier (scikit-learn HistGradientBoostingClassifier) with configuration C: learning rate 0.05, 300 iterations, at most eight leaves per tree and at least 200 samples per leaf. Missing values are handled natively by the tree model; columns with at least 1% missingness in the training split also carry an explicit indicator.

Comparators. We compared the model with three simple, deliberately transparent alternatives: a rule that alarms when MAP is below a threshold (rule_map), a rule that alarms when MAP is falling faster than a threshold (rule_slope), and a logistic regression on 21 blood-pressure-only features (lr_map). The comparators are not straw men: they are the kinds of rule and model an anaesthesia team could build without a large feature set, and they set the bar the main model has to beat.

Alarm rule and thresholds. A judgement triggers an alarm when its score is at or above a threshold. After an alarm, no new alarm can fire for 600 seconds. An alarm is true if an event starts within 300 seconds after it; otherwise it is false. For each false-alarm budget on the scale 0.25, 0.5, 1, 2, 4 and 6 alarms per hour, the threshold was chosen on the validation split to maximise the number of events detected within that budget; ties were broken towards fewer false alarms and a higher threshold. The six thresholds were then frozen before the test split was opened, and the test split was evaluated once, at those frozen thresholds only.

Splits. The split is by patient, not by surgery: seventy, fifteen and fifteen percent of patients for training, validation and test. The test split contains 533 surgeries from 506 patients, 2,196 events and 1,933 hours. Splitting by patient prevents the same person's physiology from appearing in both training and test sets.

Positioning. This is an independent reimplementation and extension of Yang HL et al., Br J Anaesth 2025;135(3):571-581 (PMID 40404499). We read only the published abstract; the full text and the authors' code were not consulted. We do not claim priority or novelty. Our contribution is a fully specified, reproducible evaluation at a fixed false-alarm budget, with the failure modes reported alongside the successes.

## Evaluation

Metric. The primary metric is the event detection rate at a fixed false-alarm budget: among all hypotension events in the held-out test set, the fraction with an alarm in the 300 seconds before the event start, at a rule that produces no more than the stated number of false alarms per hour. We report six budgets. Confidence intervals are 95% bootstrap intervals from 1,000 resamples of patients, seed 2026. The test split was evaluated once, at the thresholds frozen on the validation split; no threshold was re-selected on test data.

Main result. Table 1 gives the test-set result. The best-comparator column is the envelope: at each budget, the highest detection rate among rule_map, rule_slope and lr_map. The gain is the main model minus that envelope, in percentage points.

Table 1. Detection on the held-out test set at six false-alarm budgets. Intervals are 95% bootstrap intervals over patients.

| False-alarm budget (per hour) | Main model detected (%) | Actual false alarms per hour | Best comparator detected (%) | Gain (percentage points) | 95% interval for the gain |
|---|---|---|---|---|---|
| 0.25 | 25.32 | 0.188 | 10.61 | +14.71 | +12.11 to +17.44 |
| 0.5 | 36.98 | 0.439 | 19.40 | +17.58 | +14.77 to +20.38 |
| 1 | 44.22 | 0.941 | 37.98 | +6.24 | +4.29 to +8.56 |
| 2 | 44.13 | 1.042 | 43.17 | +0.96 | -0.62 to +2.48 |
| 4 | 44.13 | 1.042 | 42.71 | +1.41 | -0.30 to +2.97 |
| 6 | 44.13 | 1.042 | 42.71 | +1.41 | -0.30 to +2.97 |

The pre-specified primary comparison point was a budget of two false alarms per hour. There the main model and the best comparator were not distinguishable: 44.13% versus 43.17%, a gain of +0.96 percentage points with a 95% interval from -0.62 to +2.48. The interval crosses zero, and we report that as a null result rather than moving the primary comparison point after seeing the test data. The value of the model is in the low-budget region: at the three lowest budgets the gains were +14.71 (+12.11 to +17.44), +17.58 (+14.77 to +20.38) and +6.24 (+4.29 to +8.56) percentage points, and none of those intervals includes zero. At the higher budgets all methods approach a plateau, so a gain there is both small and hard to measure.

The budget is an upper bound, not an achieved operating point. Because each threshold is the lowest one that stays inside the budget on the validation split, the realised false-alarm rate can be lower than the budget. At a realised rate of about one false alarm per hour, the main model detected 44.22% of events and the MAP-threshold rule 37.98% of events; the separation is larger than the budget-level comparison suggests, which is why we report both the budget and the realised rate.

The median lead time for the main model was between 1.23 and 1.93 minutes across the six budgets. The current-practice threshold rule, on the same test set, detected 26.00% of events at 0.589 false alarms per hour with a median lead of 1.82 minutes.

Ceiling. Not every event can be caught under our rules. With an oracle that sees the future and alarms at the best possible moment, 74.09% of test events (1,627 of 2,196) are detectable; 569 events (25.9%) are not. Of those 569, 184 start before the tenth minute, 248 have no usable judgement time in the five minutes before onset, and 137 fall into a refractory gap after a previous alarm. These are limits of our judgement schedule and alarm rule, not proof that the data contain no earlier signal.

Sensitivity analyses. We ran four checks, each decided before the test split was opened.

State alarms. A state alarm stays on while the score is above the threshold and clears when it falls below; after clearing, a new alarm is allowed 60 seconds later. This is a neutral-looking change that is not neutral in practice. For the main model it shortens the dead time from 600 to 60 seconds and raises detection at a budget of two per hour from 44.13% to 55.05%, at a realised 1.47 false alarms per hour. For lr_map it does the opposite: detection falls to about 26%, because lr_map's score stays high for long stretches, the alarm remains occupied, and an alarm only covers the 300 seconds after it fires. In the test set, 31% of lr_map's alarm states lasted more than 300 seconds, and 554 events started during such occupied periods, about a quarter of all test events. The state-alarm ranking therefore reflects the time shape of each score, not a better model; the main analysis remains the fixed rule.

Definition. We repeated the evaluation with hypotension defined as MAP below 70 mmHg. At the three lowest budgets the main model still detected more events than any comparator; at a budget of two per hour it no longer did. The advantage at low budgets is therefore not an artefact of the 65 mmHg cut-off, but it does not survive a looser definition at higher budgets.

Stratification. At a budget of one false alarm per hour, the point estimate of the gain was positive in fifteen of eighteen strata (age, ASA physical status, emergency status and surgery type) and the 95% interval excluded zero in ten. The eight intervals that included zero were small subgroups, emergency cases, or procedure types with few events; we do not interpret strata with fewer than twenty surgeries. We do not report stratification at a budget of two, where every stratum's interval included zero.

Split unit. We repeated the experiment with a split by surgery rather than by patient, so that 60 patients contribute to more than one split. Detection changed by -1.6 to +1.2 percentage points across the six budgets. The result is not an artefact of patient-level splitting.

External check. As an external check we replayed the same pipeline (judgement times, event definition, alarm rule, budget scale and threshold-selection rule all unchanged) on 117 patients (471.4 hours, 450 events) from MOVER, a US hospital database with different monitors, years and practice. We transferred the blood-pressure-only logistic regression (lr_map, 21 features) with its coefficients and training-split standardisation frozen; it detected 15.33 / 23.33 / 34.00 / 45.78 / 46.67 / 46.67% of events at the six budgets, against 10.5 / 21.1 / 32.3 / 41.6 / 42.1 / 42.1% on the internal validation split, with no degradation across hospitals. The main 145-feature model could not be transferred because the MOVER waveform package we accessed carries only arterial pressure and ECG; 124 of its inputs have no counterpart there. This checks the evaluation framework and one comparator across hospitals; it is not an external validation of the 145-feature model.

## Who benefits, and who could be harmed

Who benefits. Anaesthesiologists and operating-room teams would get fewer false alarms at the same detection rate, and more warning before a pressure fall, if the low-budget operating point held up in a real department. Researchers get a fully specified evaluation harness: the cost curve, the frozen thresholds, the unalertable-event accounting and the code are public, and the same harness can be applied to another model or another database without rewriting the metric.

Who could be harmed. The obvious risk is over-trust. This is a research demo, not a medical device. It was developed and evaluated on one hospital's data, it has not been tested prospectively, and it has no regulatory clearance. A clinician who treats the score as a decision support tool could stop watching the blood pressure trend itself, which would be worse than the current alarm. The model is also not better than a simple MAP threshold at budgets of two alarms per hour and above, so deploying it at a high budget would add complexity without adding detection. Finally, children were not excluded (27 training, 8 validation and 5 test surgeries were under eighteen), and specific surgery types and small subgroups were not separately validated; a model that works on average can still fail a group that is not represented in the evaluation.

## Limitations

Single centre. All development and the main evaluation use VitalDB from Seoul National University Hospital. The external check covers one comparator on one other database; it does not establish that the main model travels.

Rules, not data. About 25.9% of test events (569 of 2,196) cannot be caught under our judgement schedule: 184 start before the tenth minute, 248 have no usable judgement time in the five minutes before onset, and 137 fall into a refractory gap. These are consequences of our own rules (judgements from the tenth minute, a five-minute prediction window and a ten-minute refractory period), not evidence that the physiology contains no earlier warning. A different schedule would change the ceiling.

Minors. Patients under eighteen were not excluded: 27 training, 8 validation and 5 test surgeries. The model was not designed or evaluated for paediatric use.

Biased sampling. The fourth robustness check implements the biased-sampling rule literally, following the text of the rule rather than a re-analysis of its original paper, whose full text we did not read. It shows that this kind of evaluation can raise the share of true alarms from about 30 to about 99 per hundred alarms; it measures the sampling, not the clinical value of the alarm.

MOVER. The external check has three limits. First, 117 patients is not the 500 cases the protocol aimed for. Second, the cohort is filtered: of 1,992 patients, 24% had usable arterial pressure and only 3.83% of frames were usable, so the analysed set is the subset where the simulated output happened to work. Third, the 101 cases that passed every criterion changed the result by 0.6 percentage points when rerun, so the external estimate is stable but small.

The reproduced study. We read only the abstract of Yang et al. (2025); the full text and code were not read. Our reimplementation therefore follows the published definition and our own reading of the method, not the authors' implementation, and differences from their reported numbers may come from that gap.

No prospective or outcome data. We measure detection of a physiological event, not patient outcomes. No claim about reduced organ injury, length of stay or mortality is supported by this work.

## What we would do with another month

First, we would pre-register and run a short-refractory version of the alarm. The state-alarm sensitivity analysis suggests that a 60-second reset helps a model whose score falls quickly (detection rose from 44.13% to 55.05% at the same budget), but that result was chosen after looking at the test data, so it cannot become a main result without a new, pre-registered evaluation on data we have not seen. A month is enough to freeze the protocol, evaluate it on the validation split only, and reserve a fresh test set.

Second, we would finish the MOVER download. We currently use a filtered subset because the full waveform package is 404 GB; with a month of storage and bandwidth we would aim for 300 to 600 cases and repeat the transfer with the main model's full feature set where the signals exist.

Third, we would run a silent prospective study in one operating room: the alarm would run and log, but not sound, and we would compare its alerts with what the team did. That is the only way to learn whether the low-budget advantage survives real practice, and it is a prerequisite for any clinical claim. Until then, we would not describe this system as anything other than a research demo.
