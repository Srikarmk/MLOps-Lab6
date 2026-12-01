# Data Monitoring Lab: Evidently on the Adult census data

This lab monitors a model in production with [Evidently](https://www.evidentlyai.com/): whether the production data has drifted from the data the model was built on, whether the model's predictions have drifted, and how much its quality has dropped. It is based on the course's data monitoring lab (`Labs/Data_Labs/Data_Monitoring/Evidently_AI/Lab1.ipynb`), kept in [original/Lab1.ipynb](original/Lab1.ipynb), which runs Evidently's data drift report and nothing else.

The data is the Adult census data (48,842 people from the 1994 US census). As in the original, the "production" data is the people with the three most common education levels (some college, high school, bachelor's degree), and the reference data is everyone else. The model predicts whether a person's income is over $50K.

## Prerequisites

- **Python 3.10 to 3.13** (Evidently 0.7.23 needs 3.10 or newer; tested on 3.12). Check with `python3 --version`. To install 3.12 on macOS: `brew install python@3.12`; on Ubuntu: `sudo apt install python3.12 python3.12-venv`; on Windows, the installer from [python.org](https://www.python.org/downloads/).
- **git**, to clone the repository.
- About 900 MB of disk for the packages, and an internet connection for the first run (the data is downloaded from OpenML, about 3 MB).

No Evidently account is needed: the reports are saved as local files.

## Setup

```bash
git clone https://github.com/Srikarmk/MLOps-Lab6.git
cd MLOps-Lab6
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The pinned versions are in [requirements.txt](requirements.txt): Evidently 0.7.23, pandas 2.3.3, NumPy 2.5.5 and scikit-learn 1.9.1.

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

## Findings

**The drift (from the original lab's report):**
- **The report mostly finds the split itself.** The two most drifted columns are `education` and `education-num`, the column the data was split on and its numeric code.
- **Evidently still says the dataset has not drifted.** 5 of the 14 inputs drifted, and Evidently only flags the dataset when at least half do.
- **The verdict depends on the sample size.** With 1,000 rows or fewer, Evidently uses statistical tests (Kolmogorov–Smirnov, chi-square) instead of distances, with different thresholds, and a high score means *no* drift. On 500-row samples of the same data, 6 columns drift, including `workclass`.

**What the drift does to the model:**
- **The model loses most of the people it should find.** Its recall falls from 0.75 to 0.38: in production it predicts an income over $50K for 9.9% of people, when 22.7% have one. Its accuracy only drops 4.3 points, because most people earn less and it still gets them right.
- **The cause is the education column.** None of production's three education levels appears in the training data, and the model treats a category it hasn't seen as missing. In training, `education` carried the information, so `education-num` doesn't make up for it: setting it to other values barely changes the predictions. Without its strongest input the model is less sure, fewer probabilities cross 0.5, and those with bachelor's degrees are underestimated most (an average predicted probability of 0.285, when 41.3% of them earn over $50K).
- **The model's outputs show it without labels.** The predicted share and the probability drifted (scores 0.14 and 0.25), while the true share of high incomes changed too little to be flagged (26.9% to 22.7%). In production, labels arrive late or never; these drift checks need only the model's outputs.
- **Evidently's default quality tests pass accuracy.** Each test allows ±20% of the reference value, so accuracy passes anywhere from 0.710 to 1.064. Only recall, F1 and the error rates fail. Tests need limits chosen for the model, not the defaults.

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
