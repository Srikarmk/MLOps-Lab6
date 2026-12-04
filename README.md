# Data Monitoring Lab: Evidently on the Adult census data

This lab monitors a model in production with [Evidently](https://www.evidentlyai.com/): whether the production data has drifted from the data the model was built on, whether the model's predictions have drifted, and how much its quality has dropped. It is based on the course's data monitoring lab (`Labs/Data_Labs/Data_Monitoring/Evidently_AI/Lab1.ipynb`), kept in [original/Lab1.ipynb](original/Lab1.ipynb), which runs Evidently's data drift report and nothing else.

The data is the Adult census data (48,842 people from the 1994 US census). As in the original, the "production" data is the people with the three most common education levels (some college, high school, bachelor's degree), and the reference data is everyone else. The model predicts whether a person's income is over $50K.

The last step adds a second dataset whose drift is real rather than split or simulated: Elec2, an electricity market recorded every half hour from 1996 to 1998, monitored month by month.

## Contents

- [Prerequisites](#prerequisites) and [Setup](#setup)
- [Run the whole lab in one command](#run-the-whole-lab-in-one-command)
- The steps, each a command: [the report](#run-the-report), [calibrate the drift check](#calibrate-the-drift-check), [monitor the model day by day](#monitor-the-model-day-by-day), [does drift mean the model got worse?](#does-drift-mean-the-model-got-worse), [real drift over time](#real-drift-over-time-an-electricity-market)
- [Tests](#tests)
- [Findings](#findings)
- [What changed from the original lab](#what-changed-from-the-original-lab)
- [Project layout](#project-layout) and [Troubleshooting](#troubleshooting)

## Prerequisites

- **Python 3.10 to 3.13** (Evidently 0.7.23 needs 3.10 or newer; tested on 3.12). Check with `python3 --version`. To install 3.12 on macOS: `brew install python@3.12`; on Ubuntu: `sudo apt install python3.12 python3.12-venv`; on Windows, the installer from [python.org](https://www.python.org/downloads/).
- **git**, to clone the repository.
- **bash**, for `run_lab.sh`: built into macOS and Linux. On Windows, use WSL 2 or Git Bash, or run the steps one by one.
- About 900 MB of disk for the packages, and an internet connection for the first run (the two datasets are downloaded from OpenML, about 4 MB in all).

No Evidently account is needed: the reports and the dashboard are saved locally.

## Setup

`run_lab.sh` ([next section](#run-the-whole-lab-in-one-command)) does all of this for you. To set up by hand:

```bash
git clone https://github.com/Srikarmk/MLOps-Lab6.git
cd MLOps-Lab6
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The pinned versions are in [requirements.txt](requirements.txt): Evidently 0.7.23, pandas 2.3.3, NumPy 2.5.5, scikit-learn 1.9.1, matplotlib 3.11.2 and pytest 9.2.0.

## Run the whole lab in one command

```bash
git clone https://github.com/Srikarmk/MLOps-Lab6.git
cd MLOps-Lab6
./run_lab.sh
```

`run_lab.sh` runs every stage and stops at the first failure:

1. finds Python 3.10 to 3.13 and creates `.venv` (only the first time; to choose the Python, `PYTHON=/path/to/python3.12 ./run_lab.sh`)
2. installs the pinned packages
3. runs the [tests](#tests)
4. runs each step in turn: [the report](#run-the-report), [the calibration](#calibrate-the-drift-check), [the day-by-day stream](#monitor-the-model-day-by-day), [drift against quality](#does-drift-mean-the-model-got-worse) and [real drift over time](#real-drift-over-time-an-electricity-market)

The first install takes about a minute, and the run about 10 minutes after it. `./run_lab.sh --quick` runs a short version of every step in about 4 minutes. Keep the computer plugged in: on battery, a laptop can slow the parallel steps down many times over (one step took 26 minutes on battery and 1 minute plugged in). The full run's output should match the "You should see" blocks below (the quick run's numbers differ), and each step's results are saved in `runs/`.

## Run the report

```bash
python -m monitoring
```

It takes a few seconds (plus the download the first time). It:
1. **Splits the reference data:** 70% (9,908 rows) trains the model, and 30% (4,247 rows, with the same share of high incomes) is held out as the monitoring reference. The model's predictions on data it was trained on would look better than they are, so the reference for monitoring is data it hasn't seen.
2. **Trains the model:** gradient boosted trees (scikit-learn's `HistGradientBoostingClassifier`) on the 14 other columns. It uses the categorical columns directly and handles missing values itself.
3. **Adds the model's outputs** to the held-out reference and to production: the `probability` of an income over $50K, and the `prediction` at a 0.5 cut-off.
4. **Runs one Evidently report** comparing production with the held-out reference: data drift of the 14 inputs, drift of the true label and of the model's outputs, and the model's classification quality, all with Evidently's default tests.

You should see:

```text
Reference: 14,155 rows (9,908 to train the model, 4,247 held out as the monitoring reference); production: 34,687 rows

==> Data drift: the model's 14 input columns, held-out reference vs production
column           method                             score threshold  drifted
education        Jensen-Shannon distance           0.8326      0.10  yes
education-num    Wasserstein distance (normed)     0.6200      0.10  yes
age              Wasserstein distance (normed)     0.1759      0.10  yes
occupation       Jensen-Shannon distance           0.1544      0.10  yes
native-country   Jensen-Shannon distance           0.1117      0.10  yes
hours-per-week   Wasserstein distance (normed)     0.0771      0.10  no
capital-gain     Wasserstein distance (normed)     0.0727      0.10  no
capital-loss     Wasserstein distance (normed)     0.0475      0.10  no
workclass        Jensen-Shannon distance           0.0407      0.10  no
fnlwgt           Wasserstein distance (normed)     0.0385      0.10  no
marital-status   Jensen-Shannon distance           0.0355      0.10  no
relationship     Jensen-Shannon distance           0.0277      0.10  no
sex              Jensen-Shannon distance           0.0190      0.10  no
race             Jensen-Shannon distance           0.0175      0.10  no

5 of 14 input columns drifted (36%). Evidently flags the dataset when at least 50% do: no dataset drift.

==> Drift of the true label (needs labels) and of the model's outputs (doesn't)
column           method                             score threshold  drifted
probability      Wasserstein distance (normed)     0.2469      0.10  yes
prediction       Jensen-Shannon distance           0.1385      0.10  yes
class            Jensen-Shannon distance           0.0344      0.10  no
Share with income >50K: reference 26.9% true, 24.5% predicted; production 22.7% true, 9.9% predicted

==> Model quality (needs labels)
metric     reference production   change  Evidently's default test
accuracy      0.8872     0.8444  -0.0429  pass (Accuracy metric: Equal 0.887 ± 0.177)
precision     0.8186     0.8598  +0.0412  pass (Precision metric: Equal 0.819 ± 0.164)
recall        0.7463     0.3761  -0.3702  FAIL (Recall metric: Equal 0.746 ± 0.149)
f1            0.7808     0.5233  -0.2575  FAIL (F1 score metric: Equal 0.781 ± 0.156)
roc_auc       0.9387     0.9037  -0.0350  pass (RocAuc metric: Equal 0.939 ± 0.188)
log_loss      0.2711     0.3201  +0.0490  pass (LogLoss metric: Equal 0.271 ± 0.054)

Saved runs/<date-time>/report.html (open it in a browser) and runs/<date-time>/report.json
```

Open `report.html` in a browser for Evidently's full report: each column's distributions in the reference and production data, the confusion matrices and the ROC curves. `report.json` has the same results as data.

## Calibrate the drift check

```bash
python -m monitoring.calibrate
```

A drift check is only useful if its alarms mean something, so this measures how often it raises one when nothing has drifted (false alarms), and how much drift it catches. It takes 3 to 5 minutes on an 18-core laptop, spread over all cores (`--workers` sets how many), and longer with fewer cores; `--quick` checks it runs in about 10 seconds.

Evidently picks each column's method from the size of the **reference** data, not the batch: with more than 1,000 reference rows, a distance (Wasserstein or Jensen-Shannon, drift at 0.1 or above); with 1,000 or fewer, a statistical test (Kolmogorov-Smirnov, chi-square or a z-test, drift when the p-value is below 0.05). So it measures two references: the lab's 4,247 held-out rows ("distance"), and a 1,000-row sample of them ("p-value"). For each, at batch sizes of 100, 300, 1,000 and 3,000 rows, it checks the 14 input columns of:
- **no-drift batches:** random rows from the training data, which comes from the same people as the reference. There are two sets of 200: one to calibrate thresholds on, and one to measure false alarms on, so the calibrated thresholds are never scored on the batches they were set from.
- **shifted batches:** 100 each with 10%, 25%, 50% or 100% of the rows from production instead.

It compares three alarm rules:
- **Evidently's dataset rule:** at least half the columns drift, at the default thresholds (what the report's dataset verdict uses).
- **Any column, default thresholds:** any one column drifts.
- **Any column, calibrated thresholds:** each column's threshold is set on the first set of no-drift batches, at the same quantile of its own scores, chosen so that 5% of those batches alarm.

Each rule is measured on all 14 columns, and again without `education` and `education-num`. Production's education levels never occur in the reference, so those two columns give the shift away: with them, the calibrated rule catches batches with only 10% production rows 65% of the time at 100 rows and every time at 300 or more. Real drift rarely comes with a column that *is* the shift, so the measurement without them is the more useful one.

The results of the full run are in [results/calibration.json](results/calibration.json) and [results/calibration.png](results/calibration.png); a new run writes its own copy to `runs/<date-time>-calibrate/`.

![False alarms of each rule by batch size, and the drift the calibrated rule catches](results/calibration.png)

False alarms (% of no-drift batches that alarm), with the lab's 4,247-row reference:

| Batch size | Evidently's dataset rule | Any column, default thresholds | Any column, calibrated |
|---|---|---|---|
| 100 | 63% | 100% | 7% |
| 300 | 0% | 100% | 5% |
| 1,000 | 0% | 2% | 4% |
| 3,000 | 0% | 0% | 6% |

Drift caught (% of shifted batches that alarm) without the two education columns, same reference:

| Batch size | Rule | 10% production | 25% | 50% | 100% |
|---|---|---|---|---|---|
| 100 | calibrated | 4% | 6% | 10% | 55% |
| 300 | calibrated | 3% | 7% | 41% | 100% |
| 1,000 | calibrated | 2% | 3% | 71% | 100% |
| 3,000 | calibrated | 7% | 61% | 100% | 100% |
| 1,000 | Evidently's dataset rule | 0% | 0% | 0% | 0% |
| 3,000 | Evidently's dataset rule | 0% | 0% | 0% | 0% |

With the 1,000-row reference, the any-column rule at the default thresholds alarms on 89% to 100% of no-drift batches at every batch size, and Evidently's dataset rule on 68% at 3,000 rows. Calibrated, the false alarms are 4% to 11%, and it catches less: a batch entirely from production, without the education columns, alarms 18% of the time at 100 rows and 26% at 300, against 55% and 100% with the larger reference.

## Monitor the model day by day

```bash
python -m monitoring.stream
```

This puts the monitoring to work on a stream of production data, the way it would run in production: one batch a day, each checked and stored, with alerts. It takes about a minute (`--quick` checks it runs in about 30 seconds).

1. **The stream:** 20 days of 1,000 people each, the batch size step 3 recommends. Days 1 to 8 come from the same people as the reference. From day 9, a growing share comes from production: 10% on day 9, 20% on day 10, and so on up to 100% from day 18.
2. **The no-drift days** are drawn from the training rows. A model scores rows it was trained on better than new ones (accuracy 0.925 against 0.887), so their predictions are **out-of-fold**: each fifth of the training rows is scored by a model trained on the other four fifths. Those score like new data: accuracy 0.880 and recall 0.736, against 0.887 and 0.746 on the held-out rows.
3. **Alert limits** are set on 200 separate no-drift days, each to alarm on about 5% of them:
   - **inputs:** any of the 14 columns above its own threshold, calibrated as in step 3 (and, recorded alongside, any of the 12 without the education columns)
   - **output:** drift of the model's predicted probability (no labels needed)
   - **quality:** accuracy or recall below the range seen on no-drift days (each at its 2.5th percentile, since either one alarms)
4. **Every day is checked twice,** with Evidently's defaults (as in `python -m monitoring`) and with the calibrated limits written into Evidently's own tests, and both reports are stored in a local Evidently workspace, `workspace/` (about 35 MB).

You should see:

```text
Reference: 4,247 held-out rows; no-drift days from 9,908 training rows (out-of-fold predictions); production: 34,687 rows

==> Setting the alert limits on 200 no-drift days
Inputs: each column's 99.50% quantile; output: probability drift above 0.0553; quality: accuracy below 0.8610 or recall below 0.6792

==> 20 days of 1,000 rows; production rows from day 9
day  prod accuracy recall  defaults: dataset / quality   calibrated: inputs (without education) / output / quality
  1    0%   0.8790 0.7343  - / -                         - (-) / - / -
  2    0%   0.8970 0.7538  - / -                         - (-) / - / -
  3    0%   0.8840 0.7396  - / -                         - (-) / - / -
  4    0%   0.8750 0.7473  - / -                         - (-) / - / -
  5    0%   0.8810 0.7188  - / -                         - (-) / - / -
  6    0%   0.8520 0.6920  - / -                         - (-) / - / accuracy
  7    0%   0.8820 0.7188  - / -                         - (-) / - / -
  8    0%   0.8820 0.7380  - / -                         1 (1) / - / -
  9   10%   0.9000 0.7592  - / -                         2 (1) / - / -
 10   20%   0.8680 0.7083  - / -                         2 (-) / - / -
 11   30%   0.8720 0.6356  - / -                         3 (1) / DRIFT / recall
 12   40%   0.8740 0.6298  - / -                         3 (1) / DRIFT / recall
 13   50%   0.8550 0.5894  - / recall                    4 (2) / DRIFT / accuracy, recall
 14   60%   0.8460 0.5289  - / recall, f1                3 (1) / DRIFT / accuracy, recall
 15   70%   0.8560 0.5021  - / recall, f1                4 (2) / DRIFT / accuracy, recall
 16   80%   0.8460 0.4754  - / recall, f1                4 (2) / DRIFT / accuracy, recall
 17   90%   0.8630 0.4664  - / recall, f1                5 (3) / DRIFT / recall
 18  100%   0.8430 0.4017  - / recall, f1                6 (4) / DRIFT / accuracy, recall
 19  100%   0.8400 0.3537  - / recall, f1                7 (5) / DRIFT / accuracy, recall
 20  100%   0.8460 0.3478  - / recall, f1                7 (5) / DRIFT / accuracy, recall

==> Alerts: on no-drift days (false alarms), and the first day from day 9 on
Evidently's dataset drift rule           no-drift days: none       first from day 9: never
Evidently's default quality tests        no-drift days: none       first from day 9: 13
calibrated inputs, all 14 columns        no-drift days: 8          first from day 9: 9
calibrated inputs, without education     no-drift days: 8          first from day 9: 9
calibrated output (probability drift)    no-drift days: none       first from day 9: 11
calibrated quality (accuracy or recall)  no-drift days: 6          first from day 9: 11

Saved runs/<date-time>-stream/stream.json, and the 40 reports to the Evidently workspace in workspace/ (projects: Adult income model: Evidently defaults, Adult income model: calibrated alerts)
Browse them: evidently ui --workspace workspace   then open http://localhost:8000
```

In the table, `inputs` is the number of columns over their thresholds, and the number in brackets counts only the 12 columns without education. The stream's results are also in [results/stream.json](results/stream.json).

Browse the stored days in Evidently's own interface:

```bash
evidently ui --workspace workspace
```

then open http://localhost:8000 (press Ctrl+C in the terminal to stop it). There are two projects, one per check. Each has a dashboard of the days over time, and the full report and tests of every day under **Reports**. The calibrated project's dashboard:

![Evidently dashboard: drifted input columns, drift of the predicted probability, and accuracy and recall over the 20 days](results/dashboard.jpg)

## Does drift mean the model got worse?

```bash
python -m monitoring.impact
```

Step 4 raises alarms on drift. An alarm is only worth acting on if the drift hurts the model, and some drift that hurts the model never shows in the inputs. This checks 472 batches of 1,000 rows, with five kinds of drift, against the model's actual quality. It takes about a minute plugged in (`--quick` checks it runs).

1. **Five kinds of batch,** each with drift at three strengths (weak, medium, strong):
   - **no drift** (40 batches), drawn like step 4's no-drift days
   - **covariate shift** (252): the people change, but the link between them and their income doesn't. Rows are resampled so that one column shifts: numbers toward high or low values, and categories toward the one with the highest or lowest share of high incomes (for `education`, `Prof-school` or `9th`). That's each of the 14 columns, in both directions, 3 batches each.
   - **a broken feature** (90): a bug upstream corrupts one column in 25%, 50% or all of the rows, and the model scores the corrupted rows. The bugs: `education-num` off by one, `native-country` lost and filled in as `Unknown`, and `capital-gain` lost (set to 0).
   - **concept drift** (60): the people don't change, the link does. Of the people near the model's line, 10%, 20% or 40% move across it: either incomes rise (people under $50K with a predicted probability between 0.2 and 0.5 go over it) or they fall (people over $50K with 0.5 to 0.8 go under).
   - **the lab's own shift** (30): 25%, 50% or 100% of the rows come from production.
2. **Harmed** means the batch's actual accuracy or recall is below the calibrated quality limits from step 4. They're set again here on 200 no-drift batches: accuracy below 0.861 or recall below 0.679.
3. **Four alarms that need no labels** are compared as warnings of harm:
   - **inputs:** step 4's any-column input alarm, also counted without the education columns
   - **output:** step 4's probability drift alarm
   - **estimated quality:** the model's quality estimated from its own confidence. If its probabilities are right, a prediction made with probability *p* is right with probability *p*. So the expected accuracy is the mean of max(*p*, 1 − *p*), and the expected recall is the sum of *p* over the predicted positives divided by the sum of all *p*. The model is a little overconfident: it estimates its accuracy at 0.894 when it is 0.879. So, like the other alarms, this one uses limits set on no-drift batches, and it is judged on how well its changes match the actual changes.
4. **Predictions first.** What each kind of drift would do was written down before the first full run, and checked against the results (below).

No-drift and covariate shift batches come from the training rows with out-of-fold predictions (as in step 4). A row with a broken feature is scored again by the same out-of-fold model, so it too is scored like new data.

You should see:

```text
Reference: 4,247 held-out rows; no-drift batches from 9,908 training rows (out-of-fold predictions); production: 34,687 rows

==> Setting the alert limits on 200 no-drift batches
No-drift batches: accuracy 0.879 (estimated 0.894), recall 0.734 (estimated 0.765)
Harmed: accuracy below 0.861 or recall below 0.679. Estimate alarms: estimated accuracy below 0.886 or recall below 0.735

==> Checking 472 batches of 1,000 rows

% of batches each alert fires on, and the change in actual quality from no-drift batches
no drift:
  scenario                     strength inputs no edu output estim. HARMED  accuracy  recall
  no drift                     -            2%     2%     8%     8%     8%    +0.001  +0.001
broken feature:
  scenario                     strength inputs no edu output estim. HARMED  accuracy  recall
  capital-gain lost            weak        10%    10%     0%    20%     0%    -0.005  -0.019
  capital-gain lost            medium      20%    20%    40%    30%    30%    -0.006  -0.040
  capital-gain lost            strong     100%   100%    80%   100%    80%    -0.021  -0.080
  education-num off by one     weak        20%    10%     0%    10%     0%    +0.005  +0.015
  education-num off by one     medium     100%    20%     0%     0%     0%    +0.002  +0.009
  education-num off by one     strong     100%    50%    10%    20%     0%    -0.002  -0.014
  native-country lost          weak       100%   100%    10%    20%     0%    +0.002  +0.005
  native-country lost          medium     100%   100%     0%    10%    10%    +0.000  +0.005
  native-country lost          strong     100%   100%     0%    50%     0%    +0.004  +0.017
concept drift:
  scenario                     strength inputs no edu output estim. HARMED  accuracy  recall
  incomes fall                 weak        10%    10%    10%    10%    10%    -0.003  +0.007
  incomes fall                 medium      10%    10%     0%    10%    20%    -0.013  -0.024
  incomes fall                 strong       0%     0%    20%    10%    90%    -0.022  -0.031
  incomes rise                 weak         0%     0%     0%    10%    10%    -0.005  -0.017
  incomes rise                 medium       0%     0%    10%    10%    30%    -0.015  -0.044
  incomes rise                 strong      10%    10%     0%     0%    80%    -0.024  -0.072
lab's shift:
  scenario                     strength inputs no edu output estim. HARMED  accuracy  recall
  rows from production         weak       100%    40%    30%    70%    50%    -0.006  -0.056
  rows from production         medium     100%    90%   100%   100%   100%    -0.021  -0.173
  rows from production         strong     100%   100%   100%   100%   100%    -0.032  -0.363
covariate shift (14 columns x 2 directions, by strength):
  scenario                     strength inputs no edu output estim. HARMED  accuracy  recall
  all columns                  weak        92%    88%    61%    29%    18%    +0.002  +0.002
  all columns                  medium     100%    98%    83%    49%    30%    +0.006  +0.001
  all columns                  strong     100%   100%    89%    71%    49%    +0.011  -0.012
  strong covariate shifts that harm the model most often, and the input alarms they raise:
    education-num down         harmed 100%, inputs 100%, recall -0.466
    marital-status down        harmed 100%, inputs 100%, recall -0.171
    age down                   harmed 100%, inputs 100%, recall -0.120
    hours-per-week down        harmed 100%, inputs 100%, recall -0.092
    hours-per-week up          harmed 100%, inputs 100%, recall +0.049
    marital-status up          harmed 100%, inputs 100%, recall +0.060
  strong covariate shifts the input alarm always flags but that never harm the model: 9 of 28

==> Each label-free alarm as a predictor of harm: all drift (432 batches, 142 harmed)
alarm                              alarms of which harmed harmed batches caught no-drift false alarms
inputs (any column)                   343             34%                   82%                    2%
inputs, without education             317             35%                   78%                    2%
output (probability drift)            237             46%                   77%                    8%
estimated quality (no labels)         183             61%                   78%                    8%

==> Each label-free alarm as a predictor of harm: covariate shift (252 batches, 81 harmed)
alarm                              alarms of which harmed harmed batches caught no-drift false alarms
inputs (any column)                   245             33%                  100%                    2%
inputs, without education             240             33%                   99%                    2%
output (probability drift)            196             40%                   96%                    8%
estimated quality (no labels)         125             59%                   91%                    8%
(actual quality alarms on no-drift batches:   8%)

==> How far the estimate's change is from the actual change (mean absolute error), by kind of drift
no drift         accuracy 0.006   recall 0.016
covariate shift  accuracy 0.007   recall 0.018
broken feature   accuracy 0.008   recall 0.021
concept drift    accuracy 0.016   recall 0.033
lab's shift      accuracy 0.014   recall 0.031

==> Rank correlation (Spearman) with the actual fall in recall
covariate shift  drifted columns -0.04   probability drift -0.10   estimated fall +0.91
all drift        drifted columns -0.10   probability drift -0.04   estimated fall +0.83

Saved runs/<date-time>-impact/impact.json and runs/<date-time>-impact/impact.png
```

The results are also in [results/impact.json](results/impact.json), with every batch. Each dot below is one batch: how much its recall changed against each label-free signal.

![Change in actual recall against drifted input columns, drift of the predicted probability, and the change in estimated recall, for each batch](results/impact.png)

The predictions, written before the first full run:

| Prediction | Result |
|---|---|
| Covariate shift: the input alarm fires on most batches, and fewer than half of its alarms are on harmed batches | **Held.** It fired on 92% to 100% of batches, and 33% of its alarms were on harmed batches. |
| Broken columns the model barely uses (`education-num`, `native-country`): the input alarm fires on nearly all of them, and about 5% are harmed | **Held** at medium and full strength: the input alarm fired on 100% and 0% to 10% were harmed. With a quarter of the rows off by one, `education-num` alarmed on only 20%. |
| `capital-gain` lost: harmful, and the input alarm fires | **Partly.** With every row broken, the alarm fired on 100% and 80% were harmed. With half the rows broken, 30% were harmed but the input alarm caught only 20%. |
| Concept drift: input and output alarms stay near their false-alarm rate, quality falls, and the estimate misses it | **Held.** At full strength, 80% to 90% of batches were harmed. The label-free alarms fired on 0% to 20%. |
| The output alarm is more precise about harm than the input alarm | **Held:** 46% of its alarms were on harmed batches, against 34%. |
| Covariate shift: the estimate's changes track the actual ones (accuracy within 0.015 on average), and its alarms match harm better than the input alarm's | **Held:** its mean error was 0.007. 59% of its alarms were on harmed batches, against 33%, though it caught 91% of harmed batches to the input alarm's 100%. |
| The lab's shift: the estimate misses part of the fall in recall, because the model is wrong about education levels it never saw without knowing it | **Failed.** With every row from production, recall fell 0.363 and the estimate saw a fall of 0.337. Its error, 0.026, was the same as for `capital-gain` lost in every row. With `education` missing, the model's confidence falls too, so the estimate sees it. |

## Real drift over time: an electricity market

```bash
python -m monitoring.real
```

Steps 2 to 5 split or simulated their drift. This step uses drift that actually happened, on a second dataset: **Elec2** (Harries, 1999), the New South Wales electricity market recorded every half hour for 944 days from 7 May 1996 (45,312 records, downloaded once from OpenML, under 1 MB). The model predicts whether the price goes UP or DOWN against its average over the previous 24 hours. Over the next two and a half years the market's prices and demand moved. Data from the neighbouring state of Victoria only starts on 5 May 1997: before that, its three columns (`vicprice`, `vicdemand`, `transfer`) hold a single filled-in value. It takes about a minute (`--quick` checks it runs in about 20 seconds).

Everything runs in time order, as it would in production:
1. **The model** (the same kind as in step 2) is trained on the first 26 weeks, 7 May to 4 November 1996. It never splits on the Victoria columns, which never moved in that period. The `date` column is left out: it is a time index, so a model or a drift check on it would only see time passing.
2. **The next 13 weeks are the monitoring reference** (the model's accuracy there: 0.833).
3. **Alert limits are set on the 13 weeks after that,** on every 29-day window (sliding by a day, 62 windows), each to alarm on about 5% of them, as in steps 3 to 5. The alerts are: any input column, drift of the predicted probability, quality estimated from the model's confidence (step 5), and accuracy or recall (which needs labels).
4. **20 months of 29 days are monitored,** from 5 May 1997 to 5 December 1998. Each month is checked with Evidently's defaults and with the calibrated limits, and stored in the Evidently workspace as a third project, browsed with `evidently ui --workspace workspace` like step 4's.
5. **The model is never retrained** during monitoring (the *frozen* model). To see whether a drop could have been fixed, each month is also scored by a model retrained on the 26 labelled weeks just before it.

Calibrating on the months just before monitoring exposed a mismatch between step 3's calibration and Evidently. Evidently flags a column whose score is *at or above* its threshold, while the calibration counted only scores above it. With real data the Victoria columns score exactly 0 in every calibration window, so a threshold of 0 would flag them every month, even unchanged. Each calibrated threshold is now set just above the calibrated value. For steps 3 to 5 this changes nothing printed.

You should see:

```text
Elec2: 45,312 half-hourly records, 7 May 1996 to 6 December 1998
Model trained on 7 May 1996 to 4 November 1996 (8,736 records); reference 5 November 1996 to 3 February 1997 (4,368, accuracy 0.833)
The model splits on: day, period, nswprice, nswdemand (never on the Victoria columns, constant until 5 May 1997)

==> Alert limits from 62 windows of 29 days, 4 February 1997 to 4 May 1997
Inputs: each column's 96.75% quantile; output: probability drift above 0.8454; estimate: accuracy below 0.800 or recall below 0.469; quality: accuracy below 0.691 or recall below 0.282

==> 20 months of 29 days, from 5 May 1997
month from accuracy estim. retrain recall  defaults   calibrated: inputs (drifted columns) / output / estimate / QUALITY
1997-05-05    0.815  0.859   0.810  0.605  DRIFT/Q    demand, vprice, vdemand, transfer / -     / -   / -
1997-06-03    0.603  0.920   0.727  0.240  DRIFT/Q    price, demand, vprice, vdemand, transfer / DRIFT / -   / HARMED
1997-07-02    0.710  0.973   0.757  0.124  DRIFT/Q    price, demand, vprice, vdemand, transfer / DRIFT / -   / HARMED
1997-07-31    0.661  0.963   0.756  0.136  DRIFT/Q    price, demand, vprice, vdemand, transfer / DRIFT / -   / HARMED
1997-08-29    0.693  0.974   0.723  0.225  DRIFT/Q    price, demand, vprice, vdemand, transfer / DRIFT / -   / HARMED
1997-09-27    0.665  0.927   0.740  0.239  DRIFT/Q    price, vprice, vdemand, transfer / DRIFT / -   / HARMED
1997-10-26    0.621  0.933   0.708  0.134  DRIFT/Q    price, vprice, vdemand, transfer / DRIFT / -   / HARMED
1997-11-24    0.652  0.973   0.722  0.128  DRIFT/Q    price, demand, vprice, vdemand, transfer / DRIFT / -   / HARMED
1997-12-23    0.637  0.984   0.715  0.058  DRIFT/Q    price, vprice, vdemand, transfer / DRIFT / -   / HARMED
1998-01-21    0.634  0.987   0.740  0.038  DRIFT/Q    price, demand, vprice, vdemand, transfer / DRIFT / -   / HARMED
1998-02-19    0.553  0.990   0.684  0.042  DRIFT/Q    price, demand, vprice, vdemand, transfer / DRIFT / -   / HARMED
1998-03-20    0.616  0.980   0.721  0.029  DRIFT/Q    price, vprice, vdemand, transfer / DRIFT / LOW / HARMED
1998-04-18    0.674  0.985   0.705  0.110  DRIFT/Q    price, vprice, vdemand, transfer / DRIFT / -   / HARMED
1998-05-17    0.766  0.950   0.709  0.421  DRIFT/Q    price, demand, vprice, vdemand, transfer / DRIFT / -   / -
1998-06-15    0.807  0.894   0.623  0.721  DRIFT/-    price, demand, vprice, vdemand, transfer / -     / -   / -
1998-07-14    0.787  0.819   0.710  0.813  DRIFT/-    demand, vprice, vdemand, transfer / -     / -   / -
1998-08-12    0.851  0.835   0.844  0.848  DRIFT/-    demand, vprice, vdemand, transfer / -     / -   / -
1998-09-10    0.843  0.886   0.860  0.762  DRIFT/-    vprice, vdemand, transfer    / -     / -   / -
1998-10-09    0.813  0.879   0.824  0.665  DRIFT/Q    vprice, vdemand, transfer    / -     / -   / -
1998-11-07    0.760  0.887   0.823  0.524  DRIFT/Q    vprice, vdemand, transfer    / -     / -   / -

==> Alerts over the 20 months (12 harmed: accuracy or recall below its limit)
Evidently's dataset drift rule fired on 20; its ±20% quality tests failed on 16
alarm                              months of which harmed harmed months caught
inputs (any column)                    20             60%                 100%
output (probability drift)             13             92%                 100%
estimated quality (no labels)           1            100%                   8%

==> Retraining each month on the 26 weeks before it: better in 15 of 20 months, mean accuracy 0.745 against 0.708 frozen (+0.037)
Rank correlation (Spearman) with the frozen model's actual accuracy: estimated accuracy -0.73, probability drift -0.81, drifted input columns -0.42

Saved runs/<date-time>-real/real.json and runs/<date-time>-real/real.png, and the 20 months to the Evidently workspace in workspace/ (project: Elec2 market model: real drift, month by month)
```

`month from` is each month's first day; `accuracy` and `recall` are the frozen model's, and `estim.` its accuracy estimated without labels; `retrain` is the accuracy of the model retrained on the 26 weeks before. Under `defaults`, `DRIFT` is Evidently's dataset drift rule and `Q` a failed ±20% quality test. The results are also in [results/real.json](results/real.json).

![The frozen model's actual and estimated accuracy and a retrained model's accuracy, month by month from May 1997 to November 1998, and the months each alert fired](results/real.png)

The predictions, written before the monitoring run. Already known when they were written: the model never splits on the Victoria columns; Evidently scores a column that was constant in the reference at 100 or more, rather than erroring; and `nswprice` and `nswdemand` drift by about 1.4 between a summer and a winter month.

| Prediction | Result |
|---|---|
| The calibrated input alarm fires on at least 90% of months, including months where the model's accuracy holds | **Held:** all 20 months, 8 of them unharmed |
| Evidently's default dataset rule fires on more than half of the months | **Held:** all 20 |
| The frozen model's accuracy or recall falls below its limit in at least half of the months | **Held:** 12 of 20 |
| The confidence-based estimate tracks real drift worse than step 5's simulated covariate shift: a rank correlation with actual accuracy below 0.5 (step 5: 0.91) | **Held, more strongly than predicted:** −0.73. The estimate moved the *opposite* way to the accuracy. |
| A model retrained each month on the latest 26 labelled weeks beats the frozen model in at least 70% of months, by at least 2 points on average | **Held:** 15 of 20 months, 3.7 points on average |
| The output alarm fires on fewer months than the input alarm, and a larger share of its alarms fall on harmed months | **Held:** 13 months against 20, and 92% of them harmed against 60% |

## Tests

```bash
python -m pytest
```

33 tests in [tests/](tests), one to two minutes. They check:
- **the data and the model:** the original lab's split (14,155 reference and 34,687 production rows), the stratified held-out reference, the predictions, and that production's education levels are scored as missing
- **the report:** that data with a column that isn't described is refused, that a p-value test flags drift by a *low* score, that a column missing from the report is an error, and that `python -m monitoring` prints exactly what this README shows
- **the calibration:** that calibrated thresholds alarm on the target share of no-drift batches (and keep it on separate ones), that a column that never moved alarms in Evidently only once it moves, Evidently's dataset rule, and a quick end-to-end run
- **the stream:** the production share by day, that out-of-fold predictions score training rows like new data, the alert limits, and that a rerun replaces the workspace's projects instead of adding more
- **the kinds of drift:** that the confidence-based estimate is right when the probabilities are, that covariate shift only resamples rows, that a broken feature changes only its column, that concept drift changes only labels near the line, that Evidently errors on an entirely missing column, and a quick end-to-end run
- **real drift over time:** that Elec2 is in time order with dates that match its weekdays, that the Victoria columns are filled in until May 1997, that the training, reference, calibration and monitored periods follow each other without overlap, that the frozen model never uses the Victoria columns, and a quick end-to-end run that stores its months in the workspace

## Findings

**The drift (from the original lab's report):**
- **The report mostly finds the split itself.** The two most drifted columns are `education` and `education-num`, the column the data was split on and its numeric code.
- **Evidently still says the dataset has not drifted.** 5 of the 14 inputs drifted, and Evidently only flags the dataset when at least half do.
- **The verdict depends on the size of the reference data.** When the reference has 1,000 rows or fewer, Evidently uses statistical tests (Kolmogorov–Smirnov, chi-square) instead of distances, with different thresholds, and a high score means *no* drift. Comparing 500-row samples of the same reference and production data, 6 columns drift, including `workclass`.

**What the drift does to the model:**
- **The model loses most of the people it should find.** Its recall falls from 0.75 to 0.38: in production it predicts an income over $50K for 9.9% of people, when 22.7% have one. Its accuracy only drops 4.3 points, because most people earn less and it still gets them right.
- **The cause is the education column.** None of production's three education levels appears in the training data, and the model treats a category it hasn't seen as missing. In training, `education` carried the information, so `education-num` doesn't make up for it: setting it to other values barely changes the predictions. Without its strongest input the model is less sure, fewer probabilities cross 0.5, and those with bachelor's degrees are underestimated most (an average predicted probability of 0.285, when 41.3% of them earn over $50K).
- **The model's outputs show it without labels.** The predicted share and the probability drifted (scores 0.14 and 0.25), while the true share of high incomes changed too little to be flagged (26.9% to 22.7%). In production, labels arrive late or never; these drift checks need only the model's outputs.
- **Evidently's default quality tests pass accuracy.** Each test allows ±20% of the reference value, so accuracy passes anywhere from 0.710 to 1.064. Only recall, F1 and the error rates fail. Tests need limits chosen for the model, not the defaults.

**Calibrating the drift check** (`python -m monitoring.calibrate`):
- **The default thresholds don't fit small batches.** With 100 or 300 rows, `native-country` (41 countries, most of them rare) has a Jensen-Shannon distance above 0.1 by chance in every batch, so a rule that alarms on any column alarms on all of them.
- **Evidently's dataset rule is wrong in both directions.** At 100 rows it alarms on 63% of batches with no drift. At 1,000 rows or more it alarms on 0% to 7% of batches that come *entirely* from production, because only 5 of the 14 columns drift and it needs half.
- **Evidently's chi-square test raises false alarms when the reference is small.** It treats the reference's category shares as exact, ignoring that a 1,000-row reference is itself a noisy sample, so the larger the batch, the more often it flags no-drift batches: 90% to 100% of 3,000-row batches for `occupation`, `race` and `relationship`, against 0% to 2% for a two-sample chi-square test on the same batches. A category a batch has and the reference lacks (rare countries, `Never-worked`) gives a p-value of 0.
- **Calibrated thresholds hold their false-alarm rate.** Set to alarm on 5% of one set of no-drift batches, they alarmed on 4% to 7% of a separate set with the 4,247-row reference, and 4% to 11% with the 1,000-row one.
- **Batch size decides how much drift is caught.** Without the education columns, a batch with half its rows from production is caught 10% of the time at 100 rows, 41% at 300, 71% at 1,000 and 100% at 3,000. A quarter is only caught at 3,000 rows (61%).
- **A larger reference catches more.** A whole batch from production, without the education columns, is caught 100% of the time at 300 rows with the 4,247-row reference, and 26% with the 1,000-row one.
- **So the monitoring setup is:** the full 4,247-row reference, batches of at least 1,000 rows, thresholds calibrated per column for that batch size, and an alarm when any column crosses its threshold.

**Monitoring day by day** (`python -m monitoring.stream`):
- **Evidently's defaults were late or silent.** The dataset drift rule never fired, not even on the last three days, which came entirely from production. The ±20% quality tests first failed on day 13, half production, when recall had already fallen from 0.73 on day 1 to 0.59.
- **The model's output warned as early as its quality did, without labels.** Drift of the predicted probability fired from day 11 (30% production), the same day as the calibrated quality alert, and never on the 8 no-drift days. In production, labels arrive late or never, so this is the alert that would actually come first.
- **The input alert's early warning is the education giveaway.** It fired from day 9, but on `education`. Without the education columns it fired on day 9 too (`occupation`), but also on day 8 with no drift (`workclass`), and not on day 10, so day 9 can't be told apart from chance. It fired every day from day 11.
- **Accuracy hides the damage.** Over the 20 days accuracy only fell from about 0.88 to 0.84, while recall fell from 0.73 to 0.35. On the dashboard the accuracy line is nearly flat.
- **Each alert costs false alarms, and they add up.** On the 8 no-drift days there was one false input alert (day 8) and one false quality alert (day 6, accuracy 0.852). At about 5% each, three alerts together would alarm on about one no-drift day in seven.

**Drift against harm** (`python -m monitoring.impact`):
- **Most drift alarms aren't about harm.** Under covariate shift the input alarm fired on 245 of 252 batches, and only a third of them were harmed. 9 of the 28 strongest shifts raised the alarm every time and never harmed the model, `fnlwgt` in either direction among them.
- **How much drift there is says nothing about whether quality falls.** Across the covariate shifts, the rank correlation with the fall in recall is −0.04 for the number of drifted columns and −0.10 for the drift of the predicted probability. Drift can make the model's job easier or harder. Shifting toward high capital gains raised recall by 0.20; shifting toward low `education-num` cut it by 0.47 while accuracy *rose* 0.07, because those people mostly earn less. The input alarm fired on every batch of both.
- **A broken feature is only harmful if the model uses it.** `education-num` off by one and `native-country` lost set off the input alarm on nearly every batch at medium and full strength, and harmed almost none. `capital-gain` lost was harmful, but with half the rows broken the input alarm caught only 20% of batches, because most people have no capital gains to lose.
- **Concept drift is invisible without labels.** The inputs and the model's outputs don't change, so neither alarm fires. At full strength 80% to 90% of batches were harmed, and the label-free alarms fired on 0% to 20% of them. Only quality measured on labels catches it.
- **The model's own confidence is the best label-free warning.** The estimated fall in recall has a rank correlation of 0.91 with the actual fall under covariate shift (0.83 over all drift). 61% of its alarms were on harmed batches, against 34% for the input alarm and 46% for the output alarm, and it caught 78% of harmed batches, as many as the others (77% to 82%). It even saw the lab's shift: with every row from production, it saw a fall in recall of 0.337 of the actual 0.363.
- **Use the estimate's changes, not its value.** The model is overconfident by 1.5 points of accuracy and 3 points of recall even without drift, so the estimate's limits are set on no-drift batches like any other alarm's. It relies on the model's probabilities staying right, which is exactly what concept drift breaks, so it can't replace labels.
- **So the alerts that matter are estimated quality without labels, and actual quality once labels arrive.** Input drift is better used to explain an alert (which column moved) than to raise one.
- **Evidently errors out when a column arrives entirely empty.** In version 0.7.23, a column with every value missing makes the whole report fail ("An empty column ... was provided for drift calculation"), instead of reporting the strongest drift there is. A monitoring job has to catch that error and treat it as an alert. The lab's "native-country lost" bug fills the column in as `Unknown` for this reason.

**Real drift over time** (`python -m monitoring.real`, Elec2):
- **The input alarm was always on.** It fired in all 20 months, and so did Evidently's dataset drift rule. Three of the alarming columns are Victoria's, which only switched on in May 1997: the model never uses them, yet they alone would raise the input alarm every month. Without them the alarm still fired in 17 months, 5 of them unharmed.
- **The model failed for a year, quietly.** From June 1997 to April 1998 the frozen model's accuracy was 0.55 to 0.71, against 0.83 on the reference, and its recall fell as low as 0.03. It predicted UP for 1% to 13% of half-hours while 33% to 52% went up. Those were the months of low prices (a monthly mean of 0.033 to 0.052, against 0.071 in training). When prices came back from June 1998, its accuracy came back too (0.79 to 0.85 from June to October).
- **The model's confidence pointed the wrong way.** In those bad months its confidence *rose*: an average of 0.92 to 0.99, against 0.81 on the reference. So the label-free estimate of its accuracy went up as the real accuracy went down (rank correlation −0.73), and its alarm fired in 1 of the 12 harmed months. Step 5's best label-free signal failed on real drift, as step 5 warned it could: it relies on the model's probabilities staying right.
- **Drift of the model's output was the alert to trust.** It fired in 13 months, 12 of them harmed, and caught all 12 harmed months. Its score's rank correlation with accuracy was −0.81, against −0.42 for the number of drifted inputs.
- **Retraining helped, but not always.** A model retrained each month on the 26 weeks before beat the frozen model in 15 of 20 months, by 3.7 points on average, and kept accuracy above 0.68 through the bad year. But in June 1998, after prices recovered, the retrained model had learned from the low-price months and scored 0.62 against the frozen model's 0.81. Retraining on the latest data assumes the latest data looks like what comes next.
- **Evidently's defaults were no help here either.** The dataset drift rule fired every month, harmed or not. The ±20% quality tests failed in 16 months, including the last two, when the frozen model's accuracy (0.81, 0.76) passed its test: in October 1998 only log loss failed, in November recall and log loss.

## What changed from the original lab

| Problem in the original | Change |
|---|---|
| A real Evidently Cloud API token is hard-coded in the notebook (and never used) | Removed: redacted in [original/Lab1.ipynb](original/Lab1.ipynb), and the lab saves its reports locally, so no account or token is needed |
| It doesn't run: with pandas 3, which pip installs today, Evidently fails on import (even the newest, 0.7.23) | Pinned versions that work together, with pandas 2.3.3 |
| The result is an interactive widget in the notebook | A script, `python -m monitoring`, that prints each column's method, score, threshold and verdict, and saves the HTML and JSON reports to `runs/<date-time>/` |
| A column left out of the column definitions would silently not be monitored | The script refuses data with columns that aren't described as numerical or categorical, and fails if the report is missing a column |
| The drift verdicts aren't shown, and a score alone can't give them: for p-values a high score means no drift | The verdicts come from Evidently's own per-column tests, and are checked against its count of drifted columns |
| Only the data is monitored: no model, so no way to tell whether the drift matters | A model is trained on part of the reference data, and the report adds drift of its outputs and its classification quality, against reference data it hasn't seen (step 2) |
| The target (`class`) is monitored as an input | The target is monitored on its own, next to the model's predicted share |
| The default thresholds and rules are used as they are, with no idea how often they raise false alarms | `python -m monitoring.calibrate` measures false alarms and drift caught for three alarm rules, two reference sizes and four batch sizes, and calibrates per-column thresholds on separate no-drift batches (step 3) |
| A single report, run once by hand in a notebook | `python -m monitoring.stream` checks a 20-day stream of production batches with calibrated alerts written as Evidently tests, and stores every day in a local Evidently workspace with a dashboard, browsed with `evidently ui` (step 4) |
| Drift is treated as the problem, with no check of whether it hurts the model | `python -m monitoring.impact` checks 472 batches with five kinds of drift (covariate shift, broken features, concept drift, the lab's shift, none) against the model's actual quality, and adds an alarm on quality estimated from the model's own confidence, without labels (step 5) |
| No tests | 26 pytest tests, including a check that the report prints what this README shows, and quick end-to-end runs of the calibration, the stream and the measurement of drift against quality |
| Manual cell-by-cell steps | `run_lab.sh`: Python check, pinned install, tests and every step in one command |
| Only drift made by splitting one dataset | `python -m monitoring.real` monitors a second dataset with real drift over time (Elec2, 1996 to 1998) month by month in time order, compares the alerts with what actually happened and with a monthly retrained model, and stores the months in the Evidently workspace (step 7) |
| Calibrated thresholds counted a score above the threshold, while Evidently flags one at or above it: a column that was constant before monitoring would be flagged every month | Each calibrated threshold is set just above the calibrated value, so Evidently's verdicts match the calibration (step 7) |

## Project layout

```text
MLOps-Lab6/
├── run_lab.sh              the whole lab in one command
├── requirements.txt        pinned package versions
├── pytest.ini              test settings
├── monitoring/
│   ├── data.py             the Adult data and the original lab's split
│   ├── model.py            the model and its held-out reference
│   ├── lab.py              python -m monitoring: the report
│   ├── calibrate.py        python -m monitoring.calibrate: false alarms and drift caught
│   ├── stream.py           python -m monitoring.stream: the day-by-day stream and the workspace
│   ├── impact.py           python -m monitoring.impact: drift against the model's quality
│   └── real.py             python -m monitoring.real: real drift over time, on Elec2
├── tests/                  pytest tests
├── results/                the results of the full runs shown in this README
├── original/Lab1.ipynb     the course's notebook (its API token redacted)
├── runs/                   each run's results (created when you run; not in git)
└── workspace/              the Evidently workspace (created by the stream and real.py; not in git)
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `Python 3.10 to 3.13 is needed` from `run_lab.sh` | Install Python 3.12 (see [Prerequisites](#prerequisites)), delete `.venv`, and run again, or point at it: `PYTHON=/path/to/python3.12 ./run_lab.sh` |
| An `ImportError` from inside Evidently on `import evidently` | pandas 3 is installed. Evidently 0.7.23 needs pandas 2: `pip install -r requirements.txt` (pandas 2.3.3) in the `.venv` |
| The first run fails downloading the data (`URLError`, or an OpenML error) | The Adult data is downloaded once from OpenML, so the first run needs the internet. If a download was interrupted, delete `~/scikit_learn_data/openml` and run again |
| A step is many times slower than this README says | The laptop is probably on battery and throttling its cores: plug it in. `--workers` sets how many processes the parallel steps use |
| `evidently ui` fails because port 8000 is in use | Use another port: `evidently ui --workspace workspace --port 8001`, then open http://localhost:8001 |
| `ValueError: An empty column '...' was provided for drift calculation` | A column in the batch has no values at all. Evidently 0.7.23 raises this instead of reporting drift; in monitoring, treat it as an alert (see [Findings](#findings)) |
