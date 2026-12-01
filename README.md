# Data Monitoring Lab: Evidently on the Adult census data

This lab monitors a model in production with [Evidently](https://www.evidentlyai.com/): whether the production data has drifted from the data the model was built on, whether the model's predictions have drifted, and how much its quality has dropped. It is based on the course's data monitoring lab (`Labs/Data_Labs/Data_Monitoring/Evidently_AI/Lab1.ipynb`), kept in [original/Lab1.ipynb](original/Lab1.ipynb), which runs Evidently's data drift report and nothing else.

The data is the Adult census data (48,842 people from the 1994 US census). As in the original, the "production" data is the people with the three most common education levels (some college, high school, bachelor's degree), and the reference data is everyone else. The model predicts whether a person's income is over $50K.

## Prerequisites

- **Python 3.10 to 3.13** (Evidently 0.7.23 needs 3.10 or newer; tested on 3.12). Check with `python3 --version`. To install 3.12 on macOS: `brew install python@3.12`; on Ubuntu: `sudo apt install python3.12 python3.12-venv`; on Windows, the installer from [python.org](https://www.python.org/downloads/).
- **git**, to clone the repository.
- About 900 MB of disk for the packages, and an internet connection for the first run (the data is downloaded from OpenML, about 3 MB).

No Evidently account is needed: the reports and the dashboard are saved locally.

## Setup

```bash
git clone https://github.com/Srikarmk/MLOps-Lab6.git
cd MLOps-Lab6
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The pinned versions are in [requirements.txt](requirements.txt): Evidently 0.7.23, pandas 2.3.3, NumPy 2.5.5, scikit-learn 1.9.1 and matplotlib 3.11.2.

## Run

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

A drift check is only useful if its alarms mean something, so this measures how often it raises one when nothing has drifted (false alarms), and how much drift it catches. It takes about 3 minutes on an 18-core laptop, spread over all cores (`--workers` sets how many), and longer with fewer cores; `--quick` checks it runs in about 10 seconds.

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
