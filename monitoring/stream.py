"""Monitor the model day by day: a stream of production batches, alerts from calibrated tests, and a dashboard.

    python -m monitoring.stream                 20 days of 1,000 rows, drift starting on day 9 (about a minute)
    python -m monitoring.stream --quick         a quick check that everything runs
    evidently ui --workspace workspace          then open http://localhost:8000 to browse the days

Each day the model scores a batch of 1,000 people. For the first 8 days the batches come from the same people as
the reference; from day 9, a growing share comes from production (10% on day 9, 20% on day 10, ... 100% from
day 18). Every day is checked twice, and both are stored in a local Evidently workspace:

- with Evidently's defaults (as in `python -m monitoring`): the dataset drift rule and the ±20% quality tests
- with calibrated alerts, set on separate no-drift days so that each alarms on about 5% of them (step 3):
  inputs (any column above its own threshold), the model's output (drift of its predicted probability), and
  quality (accuracy or recall below the range seen on no-drift days)

No-drift days are drawn from the training rows. A model scores rows it was trained on better than new ones,
so their predictions are out-of-fold: each fifth of the training rows is scored by a model trained on the
other four fifths, which scores them like new data (accuracy 0.880 against 0.887 on the held-out rows).
"""

import argparse
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import Report
from evidently.metrics import ValueDrift
from evidently.presets import ClassificationQuality, DataDriftPreset
from evidently.tests import gte
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from monitoring.calibrate import calibrate_thresholds
from monitoring.data import load_adult, split_by_education
from monitoring.lab import monitoring_report, summarize, to_dataset
from monitoring.model import (FEATURES, NEGATIVE, POSITIVE, SEED, TARGET, add_predictions, split_reference,
                              train_model)

DAYS, BATCH_ROWS, DRIFT_START = 20, 1000, 9
FIRST_DAY = datetime(2026, 11, 1)
TARGET_FALSE_ALARMS = 0.05
EDUCATION_COLUMNS = ["education", "education-num"]
ANY_COLUMN_SHARE = 0.07  # Evidently's dataset test fails when at least this share drifts: 1 column of 14 is 0.071
PROJECTS = {"default": "Adult income model: Evidently defaults",
            "calibrated": "Adult income model: calibrated alerts"}
DESCRIPTIONS = {
    "default": "Each day checked with Evidently's defaults: the dataset drift rule (half the input columns) and "
               "quality tests at ±20% of the reference.",
    "calibrated": "Each day checked with alerts set on no-drift days to alarm on about 5% of them: any input "
                  "column, drift of the predicted probability, and accuracy or recall."}

_state = {}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python -m monitoring.stream", description=__doc__.splitlines()[0])
    parser.add_argument("--calibration-days", type=int, default=200,
                        help="no-drift days to set the alert limits on (default 200)")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="parallel processes (default: all cores)")
    parser.add_argument("--workspace", default="workspace", help="the Evidently workspace folder (default workspace/)")
    parser.add_argument("--runs-dir", default="runs", help="where run folders are created (default runs/)")
    parser.add_argument("--quick", action="store_true", help="a fast check: 20 calibration days")
    args = parser.parse_args(argv)
    if args.quick:
        args.calibration_days = 20
    return args


def production_share(day):
    """The share of a day's batch that comes from production: 0 before DRIFT_START, then 10% more each day."""
    return min(1.0, max(0, day - DRIFT_START + 1) / 10)


def out_of_fold(model_rows):
    """The training rows with out-of-fold predictions: each fifth scored by a model trained on the other four."""
    model = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=SEED)
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    probability = cross_val_predict(model, model_rows[FEATURES], model_rows[TARGET] == POSITIVE, cv=folds,
                                    method="predict_proba")[:, 1]
    rows = model_rows.copy()
    rows["probability"] = probability
    rows["prediction"] = np.where(probability >= 0.5, POSITIVE, NEGATIVE)
    rows[TARGET] = rows[TARGET].astype(str)
    return rows


def init_worker(state):
    _state.update(state)


def make_batch(share, seed):
    """BATCH_ROWS rows: a share `share` from production, the rest from the (out-of-fold scored) training rows."""
    rng = np.random.default_rng(seed)
    n_production = round(BATCH_ROWS * share)
    parts = [_state["no_drift"].iloc[rng.choice(len(_state["no_drift"]), BATCH_ROWS - n_production, replace=False)]]
    if n_production:
        parts.append(_state["production"].iloc[rng.choice(len(_state["production"]), n_production, replace=False)])
    return pd.concat(parts)


def default_scores(seed):
    """One no-drift day checked with the defaults: each input column's drift score, the probability's, and
    accuracy and recall. The alert limits are set from many of these."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        summary = summarize(monitoring_report(_state["reference"], make_batch(0.0, seed)))
    outputs = {r["column"]: r["score"] for r in summary["outputs"]}
    return {"columns": {r["column"]: {"driftness": r["score"]} for r in summary["features"]},
            "probability": outputs["probability"],
            "accuracy": summary["quality"]["accuracy"]["value"], "recall": summary["quality"]["recall"]["value"]}


def alert_limits(days):
    """Limits that each alarm on about TARGET_FALSE_ALARMS of the no-drift `days`.

    Inputs: per-column thresholds for any of the 14 columns (and, separately, any of the 12 without the education
    columns), as in step 3. Output: the 95th percentile of the probability's drift score. Quality: the 2.5th
    percentiles of accuracy and recall, half the 5% each, since either one alarms.
    """
    inputs, quantile = calibrate_thresholds(days, FEATURES)
    without, _ = calibrate_thresholds(days, [c for c in FEATURES if c not in EDUCATION_COLUMNS])
    return {"inputs": inputs, "inputs_quantile": quantile, "inputs_without_education": without,
            "probability": float(np.quantile([d["probability"] for d in days], 1 - TARGET_FALSE_ALARMS)),
            "accuracy": float(np.quantile([d["accuracy"] for d in days], TARGET_FALSE_ALARMS / 2)),
            "recall": float(np.quantile([d["recall"] for d in days], TARGET_FALSE_ALARMS / 2))}


def calibrated_report(reference, current, limits, timestamp=None):
    """The day's report with the calibrated alerts as Evidently tests, so its tests and dashboard show them.

    Inputs: each column's threshold, and a dataset test that fails when any one column drifts. Output: drift of
    the predicted probability at its threshold. Quality: accuracy and recall at or above their limits.
    """
    report = Report([
        DataDriftPreset(columns=FEATURES, per_column_threshold=limits["inputs"], drift_share=ANY_COLUMN_SHARE),
        ValueDrift(column="probability", threshold=limits["probability"]),
        ClassificationQuality(accuracy_tests=[gte(limits["accuracy"])], recall_tests=[gte(limits["recall"])]),
    ], include_tests=True)
    return report.run(current_data=to_dataset(current), reference_data=to_dataset(reference), timestamp=timestamp)


def check_day(day, batch, limits):
    """Both checks of one day, and what each alerted on."""
    timestamp = FIRST_DAY + timedelta(days=day - 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        default = monitoring_report(_state["reference"], batch, timestamp)
        calibrated = calibrated_report(_state["reference"], batch, limits, timestamp)
    d, c = summarize(default), summarize(calibrated, outputs=["probability"])
    scores = {r["column"]: r["score"] for r in c["features"]}
    quality = {name: c["quality"][name]["value"] for name in ("accuracy", "recall")}
    return default, calibrated, {
        "day": day, "production_share": production_share(day),
        "true_positive_share": float((batch[TARGET] == POSITIVE).mean()), **quality,
        "default": {"dataset_drift": d["dataset"]["dataset_drifted"],
                    "quality_tests_failed": [n for n, q in d["quality"].items() if q.get("passed") is False]},
        "calibrated": {
            "inputs": [r["column"] for r in c["features"] if r["drifted"]],
            "inputs_without_education": [col for col, t in limits["inputs_without_education"].items()
                                         if scores[col] >= t],
            "probability_score": c["outputs"][0]["score"], "output": c["outputs"][0]["drifted"],
            "quality": [n for n in ("accuracy", "recall") if c["quality"][n].get("passed") is False],
            "inputs_dataset_test": c["dataset"]["dataset_drifted"]}}


def store(workspace_dir, runs, projects=PROJECTS, descriptions=DESCRIPTIONS):
    """Save each run's reports to a local Evidently workspace, with a dashboard for each project.

    `runs` is a list of (run name, {project key: report}). Projects with the same names from an earlier run are
    replaced, so rerunning doesn't pile up copies."""
    from evidently.sdk.models import PanelMetric
    from evidently.sdk.panels import line_plot_panel
    from evidently.ui.workspace import Workspace

    workspace = Workspace.create(str(workspace_dir))
    for name in projects.values():  # replace these projects from an earlier run
        for project in workspace.search_project(name):
            workspace.delete_project(project.id)
    projects = {key: workspace.create_project(name, description=descriptions[key])
                for key, name in projects.items()}
    for key, project in projects.items():
        project.dashboard.add_panel(line_plot_panel(title="Drifted input columns", size="half", values=[
            PanelMetric(legend="columns", metric="DriftedColumnsCount", metric_labels={"value_type": "count"})]))
        project.dashboard.add_panel(line_plot_panel(title="Drift of the predicted probability", size="half", values=[
            PanelMetric(legend="probability", metric="ValueDrift", metric_labels={"column": "probability"})]))
        project.dashboard.add_panel(line_plot_panel(title="Accuracy and recall", size="full", values=[
            PanelMetric(legend="accuracy", metric="Accuracy"), PanelMetric(legend="recall", metric="Recall")]))
        for run_name, reports in runs:
            workspace.add_run(project.id, reports[key], name=run_name)
    return projects


def main(argv=None):
    args = parse_args(argv)
    run_dir = Path(args.runs_dir) / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-stream")
    run_dir.mkdir(parents=True)

    reference, production = split_by_education(load_adult())
    train, held_out = split_reference(reference)
    model = train_model(train)
    state = {"reference": add_predictions(model, held_out), "production": add_predictions(model, production),
             "no_drift": out_of_fold(train)}
    _state.update(state)
    print(f"Reference: {len(held_out):,} held-out rows; no-drift days from {len(train):,} training rows "
          f"(out-of-fold predictions); production: {len(production):,} rows")

    print(f"\n==> Setting the alert limits on {args.calibration_days} no-drift days")
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(state,)) as pool:
        days = list(pool.map(default_scores, [[0, i] for i in range(args.calibration_days)], chunksize=4))
    limits = alert_limits(days)
    print(f"Inputs: each column's {limits['inputs_quantile']:.2%} quantile; output: probability drift above "
          f"{limits['probability']:.4f}; quality: accuracy below {limits['accuracy']:.4f} or recall below "
          f"{limits['recall']:.4f}")

    print(f"\n==> {DAYS} days of {BATCH_ROWS:,} rows; production rows from day {DRIFT_START}")
    print(f"{'day':>3} {'prod':>5} {'accuracy':>8} {'recall':>6}  {'defaults: dataset / quality':28}  "
          f"{'calibrated: inputs (without education) / output / quality'}")
    runs, timeline = [], []
    for day in range(1, DAYS + 1):
        batch = make_batch(production_share(day), [1, day])
        default, calibrated, row = check_day(day, batch, limits)
        runs.append((f"day {day}", {"default": default, "calibrated": calibrated}))
        timeline.append(row)
        c = row["calibrated"]
        defaults = (("DRIFT" if row["default"]["dataset_drift"] else "-") + " / "
                    + (", ".join(row["default"]["quality_tests_failed"]) or "-"))
        calibrated_text = (f"{len(c['inputs']) or '-'} ({len(c['inputs_without_education']) or '-'}) / "
                           f"{'DRIFT' if c['output'] else '-'} / {', '.join(c['quality']) or '-'}")
        print(f"{day:3} {row['production_share']:5.0%} {row['accuracy']:8.4f} {row['recall']:6.4f}  "
              f"{defaults:28}  {calibrated_text}")

    first = {}
    for label, fired in {
        "Evidently's dataset drift rule": lambda r: r["default"]["dataset_drift"],
        "Evidently's default quality tests": lambda r: bool(r["default"]["quality_tests_failed"]),
        "calibrated inputs, all 14 columns": lambda r: bool(r["calibrated"]["inputs"]),
        "calibrated inputs, without education": lambda r: bool(r["calibrated"]["inputs_without_education"]),
        "calibrated output (probability drift)": lambda r: r["calibrated"]["output"],
        "calibrated quality (accuracy or recall)": lambda r: bool(r["calibrated"]["quality"]),
    }.items():
        days_fired = [r["day"] for r in timeline if fired(r)]
        first[label] = {"before_drift": [d for d in days_fired if d < DRIFT_START],
                        "first_after": next((d for d in days_fired if d >= DRIFT_START), None)}
    print("\n==> Alerts: on no-drift days (false alarms), and the first day from day 9 on")
    for label, f in first.items():
        print(f"{label:40} no-drift days: {', '.join(map(str, f['before_drift'])) or 'none':10} "
              f"first from day {DRIFT_START}: {f['first_after'] or 'never'}")

    projects = store(args.workspace, runs)
    output = {"settings": {"days": DAYS, "batch_rows": BATCH_ROWS, "drift_start": DRIFT_START,
                           "calibration_days": args.calibration_days, "target_false_alarms": TARGET_FALSE_ALARMS},
              "limits": limits, "timeline": timeline, "alerts": first}
    (run_dir / "stream.json").write_text(json.dumps(output, indent=2))
    print(f"\nSaved {run_dir / 'stream.json'}, and the {DAYS * len(projects)} reports to the Evidently workspace "
          f"in {args.workspace}/ (projects: {', '.join(PROJECTS.values())})")
    print(f"Browse them: evidently ui --workspace {args.workspace}   then open http://localhost:8000")
    return output


if __name__ == "__main__":
    main()
