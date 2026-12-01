# Data Monitoring Lab: Evidently on the Adult census data

This lab checks whether "production" data has drifted from the data a model was built on, using [Evidently](https://www.evidentlyai.com/)'s data drift report. It is based on the course's data monitoring lab (`Labs/Data_Labs/Data_Monitoring/Evidently_AI/Lab1.ipynb`), kept in [original/Lab1.ipynb](original/Lab1.ipynb).

The data is the Adult census data (48,842 people from the 1994 US census). As in the original, the "production" data is the people with the three most common education levels (some college, high school, bachelor's degree), and the reference data is everyone else.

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

It takes a few seconds (plus the download the first time). You should see:

```text
Reference: 14,155 rows; production: 34,687 rows

column           method                             score threshold  drifted
education        Jensen-Shannon distance           0.8326      0.10  yes
education-num    Wasserstein distance (normed)     0.6177      0.10  yes
age              Wasserstein distance (normed)     0.1853      0.10  yes
occupation       Jensen-Shannon distance           0.1532      0.10  yes
native-country   Jensen-Shannon distance           0.1073      0.10  yes
hours-per-week   Wasserstein distance (normed)     0.0886      0.10  no
capital-gain     Wasserstein distance (normed)     0.0818      0.10  no
workclass        Jensen-Shannon distance           0.0405      0.10  no
marital-status   Jensen-Shannon distance           0.0358      0.10  no
class            Jensen-Shannon distance           0.0343      0.10  no
capital-loss     Wasserstein distance (normed)     0.0338      0.10  no
relationship     Jensen-Shannon distance           0.0311      0.10  no
fnlwgt           Wasserstein distance (normed)     0.0236      0.10  no
race             Jensen-Shannon distance           0.0194      0.10  no
sex              Jensen-Shannon distance           0.0190      0.10  no

5 of 15 columns drifted (33%). Evidently flags the dataset when at least 50% do: no dataset drift.

Saved runs/<date-time>/drift_report.html (open it in a browser) and runs/<date-time>/drift_report.json
```

Open `drift_report.html` in a browser for Evidently's full report, with each column's distributions in the reference and production data. `drift_report.json` has the same results as data.

## What the original lab's result shows

- **The report mostly finds the split itself.** The two most drifted columns are `education` and `education-num`, the column the data was split on and its numeric code.
- **Evidently still says the dataset has not drifted.** 5 of the 15 columns drifted, and Evidently only flags the dataset when at least half do.
- **The verdict depends on the sample size.** With 1,000 rows or fewer, Evidently uses statistical tests (Kolmogorov–Smirnov, chi-square) instead of distances, with different thresholds, and a high score means *no* drift. On 500-row samples of the same data, 6 columns drift, including `workclass`.

## What changed from the original lab

| Problem in the original | Change |
|---|---|
| A real Evidently Cloud API token is hard-coded in the notebook (and never used) | Removed: redacted in [original/Lab1.ipynb](original/Lab1.ipynb), and the lab saves its reports locally, so no account or token is needed |
| It doesn't run: with pandas 3, which pip installs today, Evidently fails on import (even the newest, 0.7.23) | Pinned versions that work together, with pandas 2.3.3 |
| The result is an interactive widget in the notebook | A script, `python -m monitoring`, that prints each column's method, score, threshold and verdict, and saves the HTML and JSON reports to `runs/<date-time>/` |
| A column left out of the column definitions would silently not be monitored | The script refuses data with columns that aren't described as numerical or categorical, and fails if the report is missing a column |
| The drift verdicts aren't shown, and a score alone can't give them: for p-values a high score means no drift | The verdicts come from Evidently's own per-column tests, and are checked against its count of drifted columns |
