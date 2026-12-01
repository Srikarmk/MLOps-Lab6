"""Monitor a model in production with Evidently: data drift, prediction drift and model quality.

    python -m monitoring                 train the model, monitor production, save the report

A model is trained on part of the reference data. The rest of the reference data, with the model's
predictions, is the monitoring reference. Production data, with the model's predictions, is compared with it
for drift in the inputs, the predictions and the true labels, and for the model's quality.

Writes runs/<date-time>/report.html (open it in a browser) and report.json.
"""

import argparse
from datetime import datetime
from pathlib import Path

from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
from evidently.presets import ClassificationPreset, ClassificationQuality, DataDriftPreset

from monitoring.data import CATEGORICAL, NUMERICAL, load_adult, split_by_education
from monitoring.model import FEATURES, POSITIVE, TARGET, add_predictions, split_reference, train_model

# Monitored besides the features: the true label, and the model's outputs, which need no labels
OUTPUT_COLUMNS = [TARGET, "prediction", "probability"]
QUALITY_METRICS = {"Accuracy": "accuracy", "Precision": "precision", "Recall": "recall", "F1Score": "f1",
                   "RocAuc": "roc_auc", "LogLoss": "log_loss"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python -m monitoring", description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", default="runs", help="where run folders are created (default runs/)")
    return parser.parse_args(argv)


def to_dataset(frame):
    """An Evidently Dataset that says which columns are numerical and which categorical, and which hold the
    target and the model's predictions.

    Every column must be described: a column left out of the definition would silently not be monitored.
    """
    if frame.empty:
        raise ValueError("Cannot monitor an empty dataset")
    numerical, categorical = NUMERICAL + ["probability"], CATEGORICAL + ["prediction"]
    described = set(numerical) | set(categorical)
    if described != set(frame.columns):
        raise ValueError(f"Columns not described: {sorted(set(frame.columns) - described)}; "
                         f"described but missing: {sorted(described - set(frame.columns))}")
    classification = BinaryClassification(target=TARGET, prediction_labels="prediction",
                                          prediction_probas="probability", pos_label=POSITIVE)
    return Dataset.from_pandas(frame, data_definition=DataDefinition(
        numerical_columns=numerical, categorical_columns=categorical, classification=[classification]))


def monitoring_report(reference, current, timestamp=None):
    """Evidently's data drift preset on the features, drift of the label and the model's outputs, and its
    classification quality preset, all with their tests.

    The tests carry Evidently's own pass/fail decisions. For drift they are needed because a score alone doesn't
    say: for distances (used when the reference has more than 1,000 rows) a high score means drift, for
    p-values (used when it has 1,000 or fewer) a low one does. Returns the evaluated report (save_html, save_json, dict).
    """
    report = Report([DataDriftPreset(columns=FEATURES), *(ValueDrift(column=c) for c in OUTPUT_COLUMNS),
                     ClassificationPreset()], include_tests=True)
    return report.run(current_data=to_dataset(current), reference_data=to_dataset(reference), timestamp=timestamp)


def quality(frame):
    """The classification quality metrics of the model's predictions in `frame`, on their own.

    (ClassificationQuality, because ClassificationPreset(include_tests=False) crashes in Evidently 0.7.23.)
    """
    result = Report([ClassificationQuality()]).run(current_data=to_dataset(frame)).dict()
    return {name: value for name, value, _ in quality_metrics(result)}


def quality_metrics(result):
    """(name, value, metric id) for each quality metric in a report's results."""
    for metric in result["metrics"]:
        kind = metric["config"]["type"].rsplit(":", 1)[-1]
        if kind in QUALITY_METRICS:
            yield QUALITY_METRICS[kind], metric["value"], metric["id"]


def summarize(evaluated, features=FEATURES, outputs=OUTPUT_COLUMNS):
    """Drift per column, the dataset-level drift verdict, and model quality with its tests, from the report.

    Fails if any column is missing a drift result (so a column is never skipped without notice), or if the
    per-column verdicts don't add up to Evidently's own count of drifted features.
    """
    result = evaluated.dict()
    rows, dataset = {}, None
    for metric in result["metrics"]:
        config = metric["config"]
        if config["type"].endswith(":ValueDrift"):
            rows[config["column"]] = {"column": config["column"], "method": config["method"],
                                      "score": metric["value"], "threshold": config["threshold"]}
        elif config["type"].endswith(":DriftedColumnsCount"):
            dataset = {"drifted_columns": int(metric["value"]["count"]), "share": metric["value"]["share"],
                       "drift_share": config["drift_share"]}
    missing = set(features + outputs) - set(rows)
    if missing or dataset is None:
        raise RuntimeError(f"The report has no drift result for: {sorted(missing) or 'the dataset as a whole'}")

    quality_tests = {}
    for test in result["tests"]:
        params = test["metric_config"]["params"]
        if params["type"].endswith(":ValueDrift"):
            rows[params["column"]]["drifted"] = test["status"] == "FAIL"
        elif params["type"].endswith(":DriftedColumnsCount"):
            dataset["dataset_drifted"] = test["status"] == "FAIL"
        else:
            quality_tests[test["metric_config"]["metric_id"]] = {"passed": test["status"] == "SUCCESS",
                                                                 "test": test["name"]}
    if any("drifted" not in rows[c] for c in features + outputs) or "dataset_drifted" not in dataset:
        raise RuntimeError("The report has no drift test for some columns or for the dataset")
    if sum(rows[c]["drifted"] for c in features) != dataset["drifted_columns"]:
        raise RuntimeError("The per-column drift tests don't match Evidently's count of drifted columns")
    model_quality = {name: {"value": value, **quality_tests.get(metric_id, {})}
                     for name, value, metric_id in quality_metrics(result)}
    return {"features": [rows[c] for c in features], "outputs": [rows[c] for c in outputs],
            "dataset": dataset, "quality": model_quality}


def print_drift(rows):
    print(f"{'column':16} {'method':32} {'score':>7} {'threshold':>9}  drifted")
    for row in sorted(rows, key=lambda r: -r["score"]):
        print(f"{row['column']:16} {row['method']:32} {row['score']:7.4f} {row['threshold']:9.2f}  "
              f"{'yes' if row['drifted'] else 'no'}")


def main(argv=None):
    args = parse_args(argv)
    run_dir = Path(args.runs_dir) / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)

    reference, production = split_by_education(load_adult())
    train, held_out = split_reference(reference)
    print(f"Reference: {len(reference):,} rows ({len(train):,} to train the model, {len(held_out):,} held out "
          f"as the monitoring reference); production: {len(production):,} rows")
    model = train_model(train)
    held_out, production = add_predictions(model, held_out), add_predictions(model, production)

    evaluated = monitoring_report(held_out, production)
    summary = summarize(evaluated)
    summary["reference_quality"] = quality(held_out)
    summary["positive_share"] = {
        name: {"true": float((frame[TARGET] == POSITIVE).mean()), "predicted": float((frame["prediction"] == POSITIVE).mean())}
        for name, frame in (("reference", held_out), ("production", production))}

    dataset = summary["dataset"]
    print("\n==> Data drift: the model's 14 input columns, held-out reference vs production")
    print_drift(summary["features"])
    print(f"\n{dataset['drifted_columns']} of {len(FEATURES)} input columns drifted ({dataset['share']:.0%}). "
          f"Evidently flags the dataset when at least {dataset['drift_share']:.0%} do: "
          f"{'dataset drift detected' if dataset['dataset_drifted'] else 'no dataset drift'}.")

    print("\n==> Drift of the true label (needs labels) and of the model's outputs (doesn't)")
    print_drift(summary["outputs"])
    shares = summary["positive_share"]
    print(f"Share with income >50K: reference {shares['reference']['true']:.1%} true, "
          f"{shares['reference']['predicted']:.1%} predicted; production {shares['production']['true']:.1%} true, "
          f"{shares['production']['predicted']:.1%} predicted")

    print("\n==> Model quality (needs labels)")
    print(f"{'metric':10} {'reference':>9} {'production':>10} {'change':>8}  Evidently's default test")
    for name, q in summary["quality"].items():
        ref = summary["reference_quality"][name]
        verdict = ("pass" if q["passed"] else "FAIL") + f" ({q['test']})" if "passed" in q else "none"
        print(f"{name:10} {ref:9.4f} {q['value']:10.4f} {q['value'] - ref:+8.4f}  {verdict}")

    evaluated.save_html(str(run_dir / "report.html"))
    evaluated.save_json(str(run_dir / "report.json"))
    print(f"\nSaved {run_dir / 'report.html'} (open it in a browser) and {run_dir / 'report.json'}")
    return {**summary, "run_dir": run_dir}
