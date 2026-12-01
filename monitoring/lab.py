"""Compare production data with reference data using Evidently's data drift report.

    python -m monitoring                 run the original lab's comparison and save the report

Writes runs/<date-time>/drift_report.html (open it in a browser) and drift_report.json, and prints, for every
column, the drift method Evidently chose, its score and threshold, and whether the column drifted.
"""

import argparse
from datetime import datetime
from pathlib import Path

from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from monitoring.data import CATEGORICAL, NUMERICAL, load_adult, split_by_education


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python -m monitoring", description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", default="runs", help="where run folders are created (default runs/)")
    return parser.parse_args(argv)


def to_dataset(frame, numerical=NUMERICAL, categorical=CATEGORICAL):
    """An Evidently Dataset that says which columns are numerical and which categorical.

    Every column must be described: a column left out of the definition would silently not be monitored.
    """
    if frame.empty:
        raise ValueError("Cannot monitor an empty dataset")
    described = set(numerical) | set(categorical)
    if described != set(frame.columns):
        raise ValueError(f"Columns not described: {sorted(set(frame.columns) - described)}; "
                         f"described but missing: {sorted(described - set(frame.columns))}")
    return Dataset.from_pandas(frame, data_definition=DataDefinition(numerical_columns=list(numerical),
                                                                     categorical_columns=list(categorical)))


def drift_report(reference, current):
    """Run Evidently's data drift preset, with its tests: one per column, and one for the dataset as a whole.

    The tests carry Evidently's own drifted/not drifted decisions. They are needed because a score alone doesn't
    say: for distances (used above 1,000 rows) a high score means drift, for p-values (used at 1,000 rows or
    fewer) a low one does. Returns the evaluated report (save_html, save_json, dict).
    """
    return Report([DataDriftPreset()], include_tests=True).run(current_data=to_dataset(current),
                                                               reference_data=to_dataset(reference))


def summarize(evaluated, columns):
    """Per-column results and the dataset-level verdict, from the report's metrics and tests.

    Fails if any column is missing a drift result (so a column is never skipped without notice), or if the
    per-column verdicts don't add up to Evidently's own count of drifted columns.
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
    missing = set(columns) - set(rows)
    if missing or dataset is None:
        raise RuntimeError(f"The report has no drift result for: {sorted(missing) or 'the dataset as a whole'}")

    for test in result["tests"]:
        params = test["metric_config"]["params"]
        if params["type"].endswith(":ValueDrift"):
            rows[params["column"]]["drifted"] = test["status"] == "FAIL"
        elif params["type"].endswith(":DriftedColumnsCount"):
            dataset["dataset_drifted"] = test["status"] == "FAIL"
    if any("drifted" not in rows[c] for c in columns) or "dataset_drifted" not in dataset:
        raise RuntimeError("The report has no drift test for some columns or for the dataset")
    if sum(rows[c]["drifted"] for c in columns) != dataset["drifted_columns"]:
        raise RuntimeError("The per-column drift tests don't match Evidently's count of drifted columns")
    return [rows[c] for c in columns], dataset


def main(argv=None):
    args = parse_args(argv)
    run_dir = Path(args.runs_dir) / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)

    reference, production = split_by_education(load_adult())
    print(f"Reference: {len(reference):,} rows; production: {len(production):,} rows")

    evaluated = drift_report(reference, production)
    columns, dataset = summarize(evaluated, NUMERICAL + CATEGORICAL)

    print(f"\n{'column':16} {'method':32} {'score':>7} {'threshold':>9}  drifted")
    for row in sorted(columns, key=lambda r: -r["score"]):
        print(f"{row['column']:16} {row['method']:32} {row['score']:7.4f} {row['threshold']:9.2f}  "
              f"{'yes' if row['drifted'] else 'no'}")
    print(f"\n{dataset['drifted_columns']} of {len(columns)} columns drifted ({dataset['share']:.0%}). "
          f"Evidently flags the dataset when at least {dataset['drift_share']:.0%} do: "
          f"{'dataset drift detected' if dataset['dataset_drifted'] else 'no dataset drift'}.")

    evaluated.save_html(str(run_dir / "drift_report.html"))
    evaluated.save_json(str(run_dir / "drift_report.json"))
    print(f"\nSaved {run_dir / 'drift_report.html'} (open it in a browser) and {run_dir / 'drift_report.json'}")
    return {"columns": columns, "dataset": dataset, "run_dir": run_dir}
