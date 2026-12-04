"""Real drift over time: an electricity market model monitored month by month, against what actually happened.

    python -m monitoring.real             20 months, with alert limits set on the 3 months before (about a minute)
    python -m monitoring.real --quick     a quick check that everything runs

Steps 2 to 5 measured drift that was split or simulated. Here nothing is: Elec2 (Harries, 1999) records the New
South Wales electricity market every half hour for 944 days from 7 May 1996, 45,312 records, and whether
the price went UP or DOWN against its average over the previous 24 hours. Prices, demand and the market's rules
changed over those two and a half years, and data from the neighbouring state of Victoria only starts in May 1997:
before that, its three columns hold one filled-in value.

Everything runs in time order, as it would in production:
- the model (as in step 2) is trained on the first 26 weeks: 7 May to 4 November 1996
- the next 13 weeks are the monitoring reference
- the alert limits are set on every 29-day window of the 13 weeks after that (sliding by a day), each to alarm
  on about 5% of them, as in steps 3 to 5: any input column, drift of the predicted probability, quality
  estimated from the model's confidence (step 5), and accuracy or recall (needs labels)
- then 20 months of 29 days, from 5 May 1997, are monitored: each checked with Evidently's defaults and with
  the calibrated limits, and stored in the Evidently workspace as a third project

The model is never retrained during monitoring (the frozen model). To see whether a drop in its quality could
have been fixed, each month is also scored by a model retrained on the 26 labelled weeks just before it.

The `date` column is left out: it is a time index (and not even monotonic), so a model or a drift check on it
would only see time passing.

Writes runs/<date-time>-real/real.json and real.png.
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
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
from evidently.presets import ClassificationPreset, ClassificationQuality, DataDriftPreset
from evidently.tests import gte
from scipy.stats import spearmanr
from sklearn import datasets
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from monitoring.calibrate import calibrate_thresholds
from monitoring.impact import estimate
from monitoring.lab import summarize

TARGET, POSITIVE, NEGATIVE = "class", "UP", "DOWN"
NUMERICAL = ["period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]
FEATURES = ["day"] + NUMERICAL
VICTORIA = ["vicprice", "vicdemand", "transfer"]
ROWS_PER_DAY = 48  # one record every half hour
FIRST_DAY = datetime(1996, 5, 7)
TRAIN_DAYS, REFERENCE_DAYS, CALIBRATION_DAYS = 182, 91, 90
MONTH_DAYS, MONTHS = 29, 20
TARGET_FALSE_ALARMS = 0.05
ANY_COLUMN_SHARE = 0.14  # Evidently's dataset test fails when at least this share drifts: 1 column of 7 is 0.143
SEED = 0
PROJECTS = {"real": "Elec2 market model: real drift, month by month"}
DESCRIPTIONS = {"real": "The frozen model on 20 months of the New South Wales electricity market (May 1997 to "
                        "November 1998), with alerts calibrated on the 3 months before."}

_state = {}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python -m monitoring.real", description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="parallel processes (default: all cores)")
    parser.add_argument("--workspace", default="workspace", help="the Evidently workspace folder (default workspace/)")
    parser.add_argument("--runs-dir", default="runs", help="where run folders are created (default runs/)")
    parser.add_argument("--quick", action="store_true", help="a fast check: 4 months, a calibration window a week")
    args = parser.parse_args(argv)
    args.months = 4 if args.quick else MONTHS
    args.window_step = 7 if args.quick else 1
    return args


def load_elec2():
    """Download Elec2 from OpenML (once, under 1 MB, cached in ~/scikit_learn_data), in time order, with the day
    each record falls on (`day_index`, 0 = 7 May 1996)."""
    frame = datasets.fetch_openml(name="electricity", version=1, as_frame=True).frame
    missing = set(FEATURES + [TARGET]) - set(frame.columns)
    if missing:
        raise ValueError(f"OpenML's Elec2 data is missing expected columns: {sorted(missing)}")
    if len(frame) % ROWS_PER_DAY or (np.diff(frame["period"].to_numpy()) < 0).sum() != len(frame) // ROWS_PER_DAY - 1:
        raise ValueError("Elec2 is not in time order with 48 records a day")
    frame = frame[FEATURES + [TARGET]].copy()
    frame["day_index"] = np.arange(len(frame)) // ROWS_PER_DAY
    return frame


def days(frame, first, count):
    return frame[(frame["day_index"] >= first) & (frame["day_index"] < first + count)]


def train_model(rows):
    model = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=SEED)
    return model.fit(rows[FEATURES], rows[TARGET] == POSITIVE)


def add_predictions(model, rows):
    rows = rows[FEATURES + [TARGET]].copy()
    rows["probability"] = model.predict_proba(rows[FEATURES])[:, 1]
    rows["prediction"] = np.where(rows["probability"] >= 0.5, POSITIVE, NEGATIVE)
    rows[TARGET] = rows[TARGET].astype(str)
    return rows


def accuracy(rows):
    return float((rows["prediction"] == rows[TARGET]).mean())


def to_dataset(frame):
    """An Evidently Dataset for Elec2: which columns are numerical and which categorical, and the model's outputs."""
    numerical, categorical = NUMERICAL + ["probability"], ["day", "prediction", TARGET]
    if set(frame.columns) != set(numerical + categorical):
        raise ValueError(f"Columns not described: {sorted(set(frame.columns) - set(numerical + categorical))}")
    classification = BinaryClassification(target=TARGET, prediction_labels="prediction",
                                          prediction_probas="probability", pos_label=POSITIVE)
    return Dataset.from_pandas(frame, data_definition=DataDefinition(
        numerical_columns=numerical, categorical_columns=categorical, classification=[classification]))


def default_report(reference, current, timestamp=None):
    """Evidently's defaults: the data drift preset (dataset drift at half the columns), drift of the predicted
    probability, and the classification preset with its ±20% quality tests."""
    report = Report([DataDriftPreset(columns=FEATURES), ValueDrift(column="probability"), ClassificationPreset()],
                    include_tests=True)
    return report.run(current_data=to_dataset(current), reference_data=to_dataset(reference), timestamp=timestamp)


def calibrated_report(reference, current, limits, timestamp=None):
    """The calibrated alerts as Evidently tests: any input column, probability drift, accuracy and recall."""
    report = Report([
        DataDriftPreset(columns=FEATURES, per_column_threshold=limits["inputs"], drift_share=ANY_COLUMN_SHARE),
        ValueDrift(column="probability", threshold=limits["probability"]),
        ClassificationQuality(accuracy_tests=[gte(limits["accuracy"])], recall_tests=[gte(limits["recall"])]),
    ], include_tests=True)
    return report.run(current_data=to_dataset(current), reference_data=to_dataset(reference), timestamp=timestamp)


def init_worker(state):
    threadpool_limits(1)
    _state.update(state)


def window_scores(window):
    """One window of the calibration period checked with the defaults: what the alert limits are set from."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        summary = summarize(default_report(_state["reference"], window), features=FEATURES, outputs=["probability"])
    return {"columns": {r["column"]: {"driftness": r["score"]} for r in summary["features"]},
            "probability": summary["outputs"][0]["score"],
            "accuracy": summary["quality"]["accuracy"]["value"], "recall": summary["quality"]["recall"]["value"],
            "estimate": estimate(window)}


def alert_limits(windows):
    """Limits that each alarm on about TARGET_FALSE_ALARMS of the calibration windows (as in steps 4 and 5)."""
    inputs, quantile = calibrate_thresholds(windows, FEATURES)
    low = TARGET_FALSE_ALARMS / 2  # accuracy or recall: half the false alarms each
    return {"inputs": inputs, "inputs_quantile": quantile,
            "probability": float(np.quantile([w["probability"] for w in windows], 1 - TARGET_FALSE_ALARMS)),
            "accuracy": float(np.quantile([w["accuracy"] for w in windows], low)),
            "recall": float(np.quantile([w["recall"] for w in windows], low)),
            "estimate": {m: float(np.quantile([w["estimate"][m] for w in windows], low)) for m in ("accuracy", "recall")}}


def check_month(task):
    """One month: both reports, and what each alerted on."""
    month, rows, retrained_accuracy = task
    timestamp = FIRST_DAY + timedelta(days=int(rows["day_index"].iloc[0]))
    rows = rows.drop(columns=["day_index"])
    limits = _state["limits"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        default = default_report(_state["reference"], rows, timestamp)
        calibrated = calibrated_report(_state["reference"], rows, limits, timestamp)
    d = summarize(default, features=FEATURES, outputs=["probability"])
    c = summarize(calibrated, features=FEATURES, outputs=["probability"])
    estimated = estimate(rows)
    quality = {name: c["quality"][name]["value"] for name in ("accuracy", "recall")}
    row = {"month": month, "start": timestamp.strftime("%Y-%m-%d"), "rows": len(rows), **quality,
           "retrained_accuracy": retrained_accuracy, "estimate": estimated,
           "up_share": float((rows[TARGET] == POSITIVE).mean()),
           "scores": {r["column"]: r["score"] for r in c["features"]},
           "probability_score": c["outputs"][0]["score"],
           "default": {"dataset_drift": d["dataset"]["dataset_drifted"],
                       "drifted_columns": d["dataset"]["drifted_columns"],
                       "quality_tests_failed": [n for n, q in d["quality"].items() if q.get("passed") is False]},
           "alarms": {"inputs": c["dataset"]["dataset_drifted"],
                      "output": c["outputs"][0]["drifted"],
                      "estimate": (estimated["accuracy"] < limits["estimate"]["accuracy"]
                                   or estimated["recall"] < limits["estimate"]["recall"]),
                      "harmed": any(c["quality"][n].get("passed") is False for n in ("accuracy", "recall"))},
           "drifted_columns": [r["column"] for r in c["features"] if r["drifted"]]}
    return (f"{timestamp:%Y-%m-%d}", {"real": calibrated}), row


def months(frame, count):
    first = TRAIN_DAYS + REFERENCE_DAYS + CALIBRATION_DAYS
    return [days(frame, first + m * MONTH_DAYS, MONTH_DAYS) for m in range(count)]


def plot(timeline, limits, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    dates = [datetime.strptime(r["start"], "%Y-%m-%d") + timedelta(days=MONTH_DAYS / 2) for r in timeline]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, height_ratios=[3, 1.2])
    top.plot(dates, [r["accuracy"] for r in timeline], "o-", color="#b5443b", label="frozen model: actual accuracy")
    top.plot(dates, [r["estimate"]["accuracy"] for r in timeline], "o--", color="#3b6fb6",
             label="frozen model: estimated accuracy (no labels)")
    top.plot(dates, [r["retrained_accuracy"] for r in timeline], "s-", color="#4e9a5b", alpha=0.8,
             label="retrained each month on the 26 weeks before")
    top.axhline(limits["accuracy"], color="#b5443b", lw=0.8, ls=":")
    top.text(dates[0], limits["accuracy"], "accuracy limit", va="bottom", fontsize=8, color="#b5443b")
    top.set_ylabel("accuracy")
    top.legend(loc="lower right", frameon=False, fontsize=9)
    top.grid(alpha=0.3)
    signals = [("inputs", "input alarm"), ("output", "output alarm"), ("estimate", "estimate alarm"),
               ("harmed", "quality alarm (labels)")]
    for y, (key, label) in enumerate(signals):
        fired = [d for d, r in zip(dates, timeline) if r["alarms"][key]]
        bottom.scatter(fired, [y] * len(fired), marker="s", s=60, color="#333333")
    bottom.set_yticks(range(len(signals)), [label for _, label in signals])
    bottom.set_ylim(-0.6, len(signals) - 0.4)
    bottom.invert_yaxis()
    bottom.grid(alpha=0.3, axis="x")
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.suptitle("Elec2, May 1997 to November 1998: the frozen model month by month, and which alerts fired")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    run_dir = Path(args.runs_dir) / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-real")
    run_dir.mkdir(parents=True)

    frame = load_elec2()
    train = days(frame, 0, TRAIN_DAYS)
    model = train_model(train)
    reference = add_predictions(model, days(frame, TRAIN_DAYS, REFERENCE_DAYS))
    calibration_start = TRAIN_DAYS + REFERENCE_DAYS
    calibration = add_predictions(model, days(frame, calibration_start, CALIBRATION_DAYS)).assign(
        day_index=days(frame, calibration_start, CALIBRATION_DAYS)["day_index"])
    on = lambda d: (FIRST_DAY + timedelta(days=int(d))).strftime("%-d %B %Y")
    print(f"Elec2: {len(frame):,} half-hourly records, {on(0)} to {on(frame['day_index'].max())}")
    print(f"Model trained on {on(0)} to {on(TRAIN_DAYS - 1)} ({len(train):,} records); reference "
          f"{on(TRAIN_DAYS)} to {on(calibration_start - 1)} ({len(reference):,}, accuracy {accuracy(reference):.3f})")
    print(f"The model splits on: {', '.join(c for c in FEATURES if c in used_features(model))} "
          f"(never on the Victoria columns, constant until {on(first_change(frame))})")

    windows = [days(calibration, calibration_start + s, MONTH_DAYS).drop(columns=["day_index"])
               for s in range(0, CALIBRATION_DAYS - MONTH_DAYS + 1, args.window_step)]
    state = {"reference": reference}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(state,)) as pool:
        scored = list(pool.map(window_scores, windows))
    limits = alert_limits(scored)
    print(f"\n==> Alert limits from {len(windows)} windows of {MONTH_DAYS} days, {on(calibration_start)} to "
          f"{on(calibration_start + CALIBRATION_DAYS - 1)}")
    print(f"Inputs: each column's {limits['inputs_quantile']:.2%} quantile; output: probability drift above "
          f"{limits['probability']:.4f}; estimate: accuracy below {limits['estimate']['accuracy']:.3f} or recall "
          f"below {limits['estimate']['recall']:.3f}; quality: accuracy below {limits['accuracy']:.3f} or recall "
          f"below {limits['recall']:.3f}")

    tasks = []
    for m, rows in enumerate(months(frame, args.months), start=1):
        start = int(rows["day_index"].iloc[0])
        retrained = train_model(days(frame, start - TRAIN_DAYS, TRAIN_DAYS))
        tasks.append((m, add_predictions(model, rows).assign(day_index=rows["day_index"]),
                      accuracy(add_predictions(retrained, rows))))
    _state.update(state, limits=limits)  # months are checked here: Evidently's reports can't be sent between processes
    checked = [check_month(task) for task in tasks]
    runs, timeline = [c[0] for c in checked], [c[1] for c in checked]

    print(f"\n==> {len(timeline)} months of {MONTH_DAYS} days, from {on(int(months(frame, 1)[0]['day_index'].iloc[0]))}")
    print(f"{'month from':10} {'accuracy':>8} {'estim.':>6} {'retrain':>7} {'recall':>6}  {'defaults':9}  "
          f"{'calibrated: inputs (drifted columns) / output / estimate / QUALITY':}")
    for r in timeline:
        a = r["alarms"]
        defaults = ("DRIFT" if r["default"]["dataset_drift"] else "-") + "/" + (
            "Q" if r["default"]["quality_tests_failed"] else "-")
        columns = ", ".join(short(c) for c in r["drifted_columns"]) or "-"
        print(f"{r['start']:10} {r['accuracy']:8.3f} {r['estimate']['accuracy']:6.3f} {r['retrained_accuracy']:7.3f} "
              f"{r['recall']:6.3f}  {defaults:9}  {columns:28} / {'DRIFT' if a['output'] else '-':5} / "
              f"{'LOW' if a['estimate'] else '-':3} / {'HARMED' if a['harmed'] else '-'}")

    harmed = [r for r in timeline if r["alarms"]["harmed"]]
    summary = {"months": len(timeline), "harmed": len(harmed),
               "default_dataset_drift": sum(r["default"]["dataset_drift"] for r in timeline),
               "default_quality_failed": sum(bool(r["default"]["quality_tests_failed"]) for r in timeline),
               "alarms": {}, "retrained": {}, "correlation": {}}
    print(f"\n==> Alerts over the {len(timeline)} months ({len(harmed)} harmed: accuracy or recall below its limit)")
    print(f"Evidently's dataset drift rule fired on {summary['default_dataset_drift']}; its ±20% quality tests "
          f"failed on {summary['default_quality_failed']}")
    print(f"{'alarm':34} {'months':>6} {'of which harmed':>15} {'harmed months caught':>20}")
    for key, label in (("inputs", "inputs (any column)"), ("output", "output (probability drift)"),
                       ("estimate", "estimated quality (no labels)")):
        fired = [r for r in timeline if r["alarms"][key]]
        precision = np.mean([r["alarms"]["harmed"] for r in fired]) if fired else float("nan")
        caught = np.mean([r["alarms"][key] for r in harmed]) if harmed else float("nan")
        summary["alarms"][key] = {"months": len(fired), "precision": float(precision), "recall": float(caught)}
        print(f"{label:34} {len(fired):6} {fmt(precision):>15} {fmt(caught):>20}")

    gains = np.array([r["retrained_accuracy"] - r["accuracy"] for r in timeline])
    summary["retrained"] = {"months_better": int((gains > 0).sum()), "mean_gain": float(gains.mean()),
                            "frozen_mean": float(np.mean([r["accuracy"] for r in timeline])),
                            "retrained_mean": float(np.mean([r["retrained_accuracy"] for r in timeline]))}
    print(f"\n==> Retraining each month on the 26 weeks before it: better in {summary['retrained']['months_better']} "
          f"of {len(timeline)} months, mean accuracy {summary['retrained']['retrained_mean']:.3f} against "
          f"{summary['retrained']['frozen_mean']:.3f} frozen ({summary['retrained']['mean_gain']:+.3f})")
    actual = [r["accuracy"] for r in timeline]
    for label, values in (("estimated accuracy", [r["estimate"]["accuracy"] for r in timeline]),
                          ("probability drift", [r["probability_score"] for r in timeline]),
                          ("drifted input columns", [len(r["drifted_columns"]) for r in timeline])):
        summary["correlation"][label] = float(spearmanr(values, actual).statistic)
    print("Rank correlation (Spearman) with the frozen model's actual accuracy: "
          + ", ".join(f"{k} {v:+.2f}" for k, v in summary["correlation"].items()))

    from monitoring.stream import store
    store(args.workspace, runs, PROJECTS, DESCRIPTIONS)
    plot(timeline, limits, run_dir / "real.png")
    output = {"settings": {"train_days": TRAIN_DAYS, "reference_days": REFERENCE_DAYS,
                           "calibration_days": CALIBRATION_DAYS, "month_days": MONTH_DAYS, "months": args.months,
                           "calibration_windows": len(windows), "target_false_alarms": TARGET_FALSE_ALARMS},
              "limits": limits, "summary": summary, "timeline": timeline}
    (run_dir / "real.json").write_text(json.dumps(output, indent=2))
    print(f"\nSaved {run_dir / 'real.json'} and {run_dir / 'real.png'}, and the {len(runs)} months to the Evidently "
          f"workspace in {args.workspace}/ (project: {PROJECTS['real']})")
    return output


def used_features(model):
    """The features the model's trees split on."""
    used = set()
    for trees in model._predictors:
        for tree in trees:
            used |= {FEATURES[n["feature_idx"]] for n in tree.nodes if not n["is_leaf"]}
    return used


def first_change(frame):
    """The first day the Victoria columns move from the value filled in before Victoria's data begins."""
    changed = (frame[VICTORIA] != frame[VICTORIA].iloc[0]).any(axis=1).to_numpy()
    return int(frame["day_index"].iloc[int(np.argmax(changed))])


def short(column):
    return {"nswprice": "price", "nswdemand": "demand", "vicprice": "vprice", "vicdemand": "vdemand",
            "transfer": "transfer", "period": "period", "day": "day"}[column]


def fmt(value):
    return "  -" if value != value else f"{value:.0%}"


if __name__ == "__main__":
    main()
