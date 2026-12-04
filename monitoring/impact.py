"""Does drift mean the model got worse? Drift alarms against the model's actual quality, on many kinds of drift.

    python -m monitoring.impact             the full measurement (a few minutes, in parallel)
    python -m monitoring.impact --quick     a quick check that everything runs

A drift alarm is only useful if it warns about something that hurts the model. This checks batches of 1,000 rows
with five kinds of drift, each at several strengths, against no-drift batches:

- covariate shift: the people change, the link between them and their income doesn't. Rows are resampled so
  one column's values become more or less common (each of the 14 columns, in both directions).
- a broken feature: a bug upstream corrupts one column, and the model scores the corrupted rows.
  education-num off by one, native-country lost (filled in as "Unknown"), capital-gain lost (set to 0).
- concept drift: the people don't change, the link does. People near the model's line move across it:
  incomes rise (people just below 50K go above it) or fall (people just above go below).
- the lab's own shift: a share of the batch from production (education levels the model never saw).

Every batch is checked with the calibrated alerts from step 4 (inputs, the model's output, quality), set again
here on separate no-drift batches. A batch is *harmed* when its actual accuracy or recall falls below the
calibrated quality limits. Beside the drift alarms, the model's quality is also estimated without labels, from
its own confidence: if its probabilities are right, a prediction made with probability p is right with
probability p, so the expected accuracy is the mean of max(p, 1 - p), and the expected recall follows the same
way. Its alarms use limits set on the no-drift batches like the others.

No-drift batches come from the training rows with out-of-fold predictions (as in step 4). Rows with a broken
feature are scored again by the same out-of-fold model, so they too are scored like new data.

Writes runs/<date-time>-impact/impact.json and impact.png.
"""

import argparse
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from monitoring.data import NUMERICAL, load_adult, split_by_education
from monitoring.lab import monitoring_report, summarize
from monitoring.model import (FEATURES, NEGATIVE, POSITIVE, SEED, TARGET, add_predictions, split_reference,
                              train_model)
from monitoring.stream import TARGET_FALSE_ALARMS, alert_limits, calibrated_report

BATCH_ROWS = 1000
STRENGTHS = ["weak", "medium", "strong"]
NUMERIC_TILT = {"weak": 0.5, "medium": 1.0, "strong": 2.0}  # covariate shift: weight exp(tilt * z) by rank score z
CATEGORY_FACTOR = {"weak": 2, "medium": 5, "strong": 20}  # covariate shift: one category this many times as common
AFFECTED_SHARE = {"weak": 0.25, "medium": 0.5, "strong": 1.0}  # broken feature: share of rows corrupted
MOVED_SHARE = {"weak": 0.1, "medium": 0.2, "strong": 0.4}  # concept drift: share of people near the line who cross
PRODUCTION_SHARE = {"weak": 0.25, "medium": 0.5, "strong": 1.0}  # the lab's shift: share of rows from production
NEAR_LINE = {"rise": (0.2, 0.5), "fall": (0.5, 0.8)}  # concept drift: probabilities of the people who move
MIN_CATEGORY_SHARE = 0.02
FAULTS = ["education-num off by one", "native-country lost", "capital-gain lost"]
FAMILIES = ["no drift", "covariate shift", "broken feature", "concept drift", "lab's shift"]
SIGNALS = {"inputs": "inputs (any column)", "inputs_without_education": "inputs, without education",
           "output": "output (probability drift)", "estimate": "estimated quality (no labels)",
           "harmed": "actual quality (needs labels)"}

_state = {}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python -m monitoring.impact", description=__doc__.splitlines()[0])
    parser.add_argument("--calibration-batches", type=int, default=200,
                        help="no-drift batches to set the alert limits on (default 200)")
    parser.add_argument("--batches", type=int, default=10,
                        help="batches per scenario and strength (default 10; 3 per covariate shift column and "
                             "direction, which has 28 of them)")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="parallel processes (default: all cores)")
    parser.add_argument("--runs-dir", default="runs", help="where run folders are created (default runs/)")
    parser.add_argument("--quick", action="store_true", help="a fast check: 20 calibration batches, 1 per scenario")
    args = parser.parse_args(argv)
    if args.quick:
        args.calibration_batches, args.batches = 20, 1
    return args


def score(frame, probability):
    frame = frame.copy()
    frame["probability"] = probability
    frame["prediction"] = np.where(probability >= 0.5, POSITIVE, NEGATIVE)
    frame[TARGET] = frame[TARGET].astype(str)
    return frame


def fold_models(train):
    """Five models, each trained on four fifths of the training rows, and the fold each row was left out of.

    The same folds and model as step 4's out-of-fold predictions, so no-drift batches match it; the models are
    kept so that rows with a broken feature can be scored again by the model that never saw them.
    """
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    fold = np.empty(len(train), dtype=int)
    models = []
    base = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=SEED)
    for k, (fit_rows, left_out) in enumerate(folds.split(train[FEATURES], train[TARGET] == POSITIVE)):
        models.append(clone(base).fit(train[FEATURES].iloc[fit_rows], train[TARGET].iloc[fit_rows] == POSITIVE))
        fold[left_out] = k
    return models, fold


def out_of_fold_probability(models, fold, frame):
    probability = np.empty(len(frame))
    for k, model in enumerate(models):
        rows = fold == k
        if rows.any():
            probability[rows] = model.predict_proba(frame[FEATURES][rows])[:, 1]
    return probability


def init_worker(state):
    """Each worker process gets the data once, and one thread: the models re-score rows in every worker, and
    their default of a thread per core in each of them leaves the cores fighting over threads."""
    threadpool_limits(1)
    _state.update(state)


def sample(rng, weights=None, n=BATCH_ROWS):
    pool = _state["no_drift"]
    p = None if weights is None else weights / weights.sum()
    return pool.iloc[rng.choice(len(pool), n, replace=False, p=p)]


def rank_score(values):
    """Each value's rank as a score with mean 0 and standard deviation 1 (ties share their rank)."""
    ranks = pd.Series(values).rank(pct=True).to_numpy()
    return (ranks - 0.5) * np.sqrt(12)


def covariate_shift(rng, column, direction, strength):
    """Resample the no-drift rows so one column shifts: numbers toward high (or low) values, categories toward
    the one with the highest (or lowest) share of high incomes. Each row keeps its own label and prediction."""
    pool = _state["no_drift"]
    if column in NUMERICAL:
        sign = 1 if direction == "up" else -1
        weights = np.exp(sign * NUMERIC_TILT[strength] * rank_score(pool[column].to_numpy()))
    else:
        category = _state["categories"][column][direction]
        weights = np.where(pool[column].astype(str) == category, CATEGORY_FACTOR[strength], 1.0)
    return sample(rng, weights)


def broken_feature(rng, fault, strength):
    """A no-drift batch with one column corrupted in a share of its rows, scored again by the out-of-fold model."""
    rows = sample(rng)
    affected = rng.random(len(rows)) < AFFECTED_SHARE[strength]
    broken = rows.copy()
    if fault == "education-num off by one":
        broken.loc[affected, "education-num"] = broken.loc[affected, "education-num"] + 1
    elif fault == "native-country lost":
        # Filled in, as pipelines often do: Evidently 0.7.23 raises an error, not a drift alarm, on a column
        # that is entirely missing. The model treats the unseen category as missing.
        broken["native-country"] = broken["native-country"].cat.add_categories(["Unknown"])
        broken.loc[affected, "native-country"] = "Unknown"
    elif fault == "capital-gain lost":
        broken.loc[affected, "capital-gain"] = 0
    fold = _state["fold"][rows.index.to_numpy()]
    return score(broken.drop(columns=["probability", "prediction"]),
                 out_of_fold_probability(_state["models"], fold, broken))


def concept_drift(rng, direction, strength):
    """A no-drift batch whose labels change: a share of the people near the model's line move across it."""
    rows = sample(rng).copy()
    low, high = NEAR_LINE[direction]
    near = rows["probability"].between(low, high).to_numpy()
    before, after = (NEGATIVE, POSITIVE) if direction == "rise" else (POSITIVE, NEGATIVE)
    movers = near & (rows[TARGET].to_numpy() == before) & (rng.random(len(rows)) < MOVED_SHARE[strength])
    rows.loc[movers, TARGET] = after
    return rows


def labs_shift(rng, strength):
    n = round(BATCH_ROWS * PRODUCTION_SHARE[strength])
    production = _state["production"]
    return pd.concat([sample(rng, n=BATCH_ROWS - n), production.iloc[rng.choice(len(production), n, replace=False)]])


def make_batch(scenario, seed):
    rng = np.random.default_rng(seed)
    family, strength = scenario["family"], scenario.get("strength")
    if family == "no drift":
        return sample(rng)
    if family == "covariate shift":
        return covariate_shift(rng, scenario["column"], scenario["direction"], strength)
    if family == "broken feature":
        return broken_feature(rng, scenario["fault"], strength)
    if family == "concept drift":
        return concept_drift(rng, scenario["direction"], strength)
    return labs_shift(rng, strength)


def estimate(batch):
    """Accuracy and recall expected from the model's own probabilities, with no labels."""
    p = batch["probability"].to_numpy()
    predicted_positive = p >= 0.5
    return {"accuracy": float(np.where(predicted_positive, p, 1 - p).mean()),
            "recall": float((p * predicted_positive).sum() / p.sum())}


def calibration_batch(seed):
    """A no-drift batch checked with Evidently's defaults: the scores the alert limits are set from."""
    batch = make_batch({"family": "no drift"}, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        summary = summarize(monitoring_report(_state["reference"], batch))
    outputs = {r["column"]: r["score"] for r in summary["outputs"]}
    return {"columns": {r["column"]: {"driftness": r["score"]} for r in summary["features"]},
            "probability": outputs["probability"],
            "accuracy": summary["quality"]["accuracy"]["value"], "recall": summary["quality"]["recall"]["value"],
            "estimate": estimate(batch)}


def check(task):
    """One batch with the calibrated alerts (Evidently's tests), the estimate, and its actual quality."""
    scenario, seed = task
    batch = make_batch(scenario, seed)
    limits = _state["limits"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        summary = summarize(calibrated_report(_state["reference"], batch, limits), outputs=["probability"])
    scores = {r["column"]: r["score"] for r in summary["features"]}
    quality = {name: summary["quality"][name]["value"] for name in ("accuracy", "recall")}
    estimated = estimate(batch)
    return {**scenario, "seed": seed, **quality, "estimate": estimated,
            "drifted_columns": [r["column"] for r in summary["features"] if r["drifted"]],
            "probability_score": summary["outputs"][0]["score"],
            "alarms": {
                "inputs": summary["dataset"]["dataset_drifted"],
                "inputs_without_education": any(scores[c] >= t for c, t in limits["inputs_without_education"].items()),
                "output": summary["outputs"][0]["drifted"],
                "estimate": (estimated["accuracy"] < limits["estimate"]["accuracy"]
                             or estimated["recall"] < limits["estimate"]["recall"]),
                "harmed": any(summary["quality"][n].get("passed") is False for n in ("accuracy", "recall"))}}


def scenarios(batches):
    """(scenario, seed) for every batch: covariate shift has 3 per column, direction and strength."""
    tasks = [({"family": "no drift", "name": "no drift"}, [10, i]) for i in range(4 * batches)]
    per_column = max(1, round(batches * 0.3))
    for strength in STRENGTHS:
        for c, column in enumerate(FEATURES):
            for direction in ("up", "down"):
                scenario = {"family": "covariate shift", "name": f"{column} {direction}", "column": column,
                            "direction": direction, "strength": strength}
                tasks += [(scenario, [11, c, int(direction == "up"), STRENGTHS.index(strength), i])
                          for i in range(per_column)]
        for f, fault in enumerate(FAULTS):
            scenario = {"family": "broken feature", "name": fault, "fault": fault, "strength": strength}
            tasks += [(scenario, [12, f, STRENGTHS.index(strength), i]) for i in range(batches)]
        for direction in NEAR_LINE:
            scenario = {"family": "concept drift", "name": f"incomes {direction}", "direction": direction,
                        "strength": strength}
            tasks += [(scenario, [13, int(direction == "rise"), STRENGTHS.index(strength), i]) for i in range(batches)]
        scenario = {"family": "lab's shift", "name": "rows from production", "strength": strength}
        tasks += [(scenario, [14, STRENGTHS.index(strength), i]) for i in range(batches)]
    return tasks


def rate(rows, signal):
    return float(np.mean([r["alarms"][signal] for r in rows])) if rows else float("nan")


def as_predictor(rows, signal):
    """How well a label-free alarm predicts harm: the share of its alarms on harmed batches (precision) and the
    share of harmed batches it alarms on (recall)."""
    alarmed = [r for r in rows if r["alarms"][signal]]
    harmed = [r for r in rows if r["alarms"]["harmed"]]
    return {"alarms": len(alarmed), "harmed": len(harmed),
            "precision": rate(alarmed, "harmed"),
            "recall": float(np.mean([r["alarms"][signal] for r in harmed])) if harmed else float("nan")}


def change_error(row, metric, baseline):
    """How far the estimate's change from no-drift batches is from the actual change. The estimate runs a
    little high even with no drift (the model is slightly overconfident), so its changes are what it is used for."""
    return ((row["estimate"][metric] - baseline["estimate"][metric]) - (row[metric] - baseline[metric]))


def summarize_results(results, baseline):
    by_scenario = {}
    for r in results:
        key = (r["family"], r["name"], r.get("strength") or "-")
        by_scenario.setdefault(key, []).append(r)
    table = []
    for (family, name, strength), rows in by_scenario.items():
        table.append({"family": family, "scenario": name, "strength": strength, "batches": len(rows),
                      **{s: rate(rows, s) for s in SIGNALS},
                      "accuracy_change": float(np.mean([r["accuracy"] for r in rows]) - baseline["accuracy"]),
                      "recall_change": float(np.mean([r["recall"] for r in rows]) - baseline["recall"]),
                      "estimate_change_error": {m: float(np.mean([change_error(r, m, baseline) for r in rows]))
                                                for m in ("accuracy", "recall")}})
    drifted = [r for r in results if r["family"] != "no drift"]
    predictors = {group: {s: as_predictor(rows, s) for s in SIGNALS if s != "harmed"} for group, rows in (
        ("all drift", drifted), ("covariate shift", [r for r in drifted if r["family"] == "covariate shift"]))}
    families = {}
    for family in FAMILIES:
        rows = [r for r in results if r["family"] == family]
        families[family] = {"batches": len(rows), **{s: rate(rows, s) for s in SIGNALS},
                            "estimate_change_abs_error": {
                                m: float(np.mean([abs(change_error(r, m, baseline)) for r in rows]))
                                for m in ("accuracy", "recall")}}
    correlations = {}
    for family in ("covariate shift", "all drift"):
        rows = drifted if family == "all drift" else [r for r in results if r["family"] == family]
        fall = [baseline["recall"] - r["recall"] for r in rows]
        correlations[family] = {
            "drifted columns": float(spearmanr([len(r["drifted_columns"]) for r in rows], fall).statistic),
            "probability drift": float(spearmanr([r["probability_score"] for r in rows], fall).statistic),
            "estimated fall": float(spearmanr([baseline["estimate"]["recall"] - r["estimate"]["recall"]
                                               for r in rows], fall).statistic)}
    return table, families, predictors, correlations


FAMILY_COLORS = {"no drift": "#9a9a9a", "covariate shift": "#3b6fb6", "broken feature": "#d08a2e",
                 "concept drift": "#b5443b", "lab's shift": "#4e9a5b"}


def plot(results, limits, baseline, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    jitter = lambda r: (r["seed"][-1] % 5 - 2) * 0.07
    panels = [("Drifted input columns (calibrated)", "input columns that drift",
               lambda r: len(r["drifted_columns"]) + jitter(r)),
              ("Drift of the predicted probability", "drift score of the probability", lambda r: r["probability_score"]),
              ("Estimated recall, no labels", "change in estimated recall",
               lambda r: r["estimate"]["recall"] - baseline["estimate"]["recall"])]
    for ax, (title, label, x) in zip(axes, panels):
        for family in ["covariate shift", "no drift", "broken feature", "lab's shift", "concept drift"]:
            rows = [r for r in results if r["family"] == family]
            ax.scatter([x(r) for r in rows], [r["recall"] - baseline["recall"] for r in rows], s=12, alpha=0.6,
                       color=FAMILY_COLORS[family], label=family, edgecolors="none")
        ax.axhline(limits["recall"] - baseline["recall"], color="black", lw=0.8, ls="--")
        ax.set_title(title)
        ax.set_xlabel(label)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("change in actual recall")
    axes[0].text(axes[0].get_xlim()[1], limits["recall"] - baseline["recall"], "recall limit ", va="bottom",
                 ha="right", fontsize=8)
    axes[1].axvline(limits["probability"], color="black", lw=0.8, ls=":")
    axes[1].text(limits["probability"], axes[1].get_ylim()[1], " output alarm", va="top", fontsize=8)
    lo, hi = axes[2].get_ylim()
    axes[2].plot([lo, hi], [lo, hi], color="black", lw=0.8)
    axes[2].text(0.97, 0.04, "on the line: the estimate is right", transform=axes[2].transAxes, ha="right",
                 fontsize=8)
    handles = dict(zip(*reversed(axes[0].get_legend_handles_labels())))
    fig.legend([handles[f] for f in FAMILIES], FAMILIES, loc="center right", frameon=False, title="batch", markerscale=1.8)
    fig.suptitle(f"Does drift mean the model got worse? Each dot is a batch of {BATCH_ROWS:,} rows; "
                 f"recall on no-drift batches is {baseline['recall']:.2f}")
    fig.tight_layout(rect=(0, 0, 0.89, 1))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def pct(value):
    return "  -" if value != value else f"{value:4.0%}"


def build_state():
    """Everything the batches are made from: the scored reference and production rows, the training rows with
    out-of-fold predictions, the five fold models, and the category each categorical covariate shift moves toward."""
    reference, production = split_by_education(load_adult())
    train, held_out = split_reference(reference)
    model = train_model(train)
    models, fold = fold_models(train)
    train = train.reset_index(drop=True)
    categories = {}
    for column in FEATURES:
        if column not in NUMERICAL:
            shares = train.groupby(column, observed=True)[TARGET].agg(  # missing values are not a category
                rate=lambda t: (t == POSITIVE).mean(), share=lambda t: len(t) / len(train))
            common = shares[shares["share"] >= MIN_CATEGORY_SHARE]["rate"]
            categories[column] = {"up": str(common.idxmax()), "down": str(common.idxmin())}
    return {"reference": add_predictions(model, held_out), "production": add_predictions(model, production),
            "no_drift": score(train, out_of_fold_probability(models, fold, train)),
            "models": models, "fold": fold, "categories": categories}


def main(argv=None):
    args = parse_args(argv)
    run_dir = Path(args.runs_dir) / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-impact")
    run_dir.mkdir(parents=True)

    state = build_state()
    _state.update(state)
    print(f"Reference: {len(state['reference']):,} held-out rows; no-drift batches from {len(state['no_drift']):,} "
          f"training rows (out-of-fold predictions); production: {len(state['production']):,} rows")

    print(f"\n==> Setting the alert limits on {args.calibration_batches} no-drift batches")
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(state,)) as pool:
        calibration = list(pool.map(calibration_batch, [[0, i] for i in range(args.calibration_batches)],
                                    chunksize=4))
    limits = alert_limits(calibration)
    limits["estimate"] = {m: float(np.quantile([b["estimate"][m] for b in calibration], TARGET_FALSE_ALARMS / 2))
                          for m in ("accuracy", "recall")}
    baseline = {m: float(np.mean([b[m] for b in calibration])) for m in ("accuracy", "recall")}
    baseline["estimate"] = {m: float(np.mean([b["estimate"][m] for b in calibration])) for m in ("accuracy", "recall")}
    print(f"No-drift batches: accuracy {baseline['accuracy']:.3f} (estimated {baseline['estimate']['accuracy']:.3f}),"
          f" recall {baseline['recall']:.3f} (estimated {baseline['estimate']['recall']:.3f})")
    print(f"Harmed: accuracy below {limits['accuracy']:.3f} or recall below {limits['recall']:.3f}. "
          f"Estimate alarms: estimated accuracy below {limits['estimate']['accuracy']:.3f} or recall below "
          f"{limits['estimate']['recall']:.3f}")

    tasks = scenarios(args.batches)
    print(f"\n==> Checking {len(tasks)} batches of {BATCH_ROWS:,} rows")
    state["limits"] = limits
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(state,)) as pool:
        results = list(pool.map(check, tasks, chunksize=4))
    table, families, predictors, correlations = summarize_results(results, baseline)

    print("\n% of batches each alert fires on, and the change in actual quality from no-drift batches")
    header = (f"{'scenario':28} {'strength':8} {'inputs':>6} {'no edu':>6} {'output':>6} {'estim.':>6} "
              f"{'HARMED':>6}  {'accuracy':>8} {'recall':>7}")
    family = None
    for row in sorted(table, key=lambda r: (FAMILIES.index(r["family"]), r["scenario"],
                                            STRENGTHS.index(r["strength"]) if r["strength"] in STRENGTHS else 0)):
        if row["family"] == "covariate shift":
            continue
        if row["family"] != family:
            family = row["family"]
            print(f"{family}:\n  {header}")
        print(f"  {row['scenario']:28} {row['strength']:8} " + " ".join(f"{pct(row[s]):>6}" for s in SIGNALS)
              + f"  {row['accuracy_change']:+8.3f} {row['recall_change']:+7.3f}")
    print(f"covariate shift (14 columns x 2 directions, by strength):\n  {header}")
    for strength in STRENGTHS:
        rows = [r for r in results if r["family"] == "covariate shift" and r["strength"] == strength]
        print(f"  {'all columns':28} {strength:8} " + " ".join(f"{pct(rate(rows, s)):>6}" for s in SIGNALS)
              + f"  {np.mean([r['accuracy'] for r in rows]) - baseline['accuracy']:+8.3f}"
              f" {np.mean([r['recall'] for r in rows]) - baseline['recall']:+7.3f}")
    strong = [r for r in table if r["family"] == "covariate shift" and r["strength"] == "strong"]
    print("  strong covariate shifts that harm the model most often, and the input alarms they raise:")
    for row in sorted(strong, key=lambda r: (-r["harmed"], r["recall_change"]))[:6]:
        print(f"    {row['scenario']:26} harmed {pct(row['harmed'])}, inputs {pct(row['inputs'])}, "
              f"recall {row['recall_change']:+.3f}")
    harmless = [r for r in strong if r["harmed"] == 0 and r["inputs"] == 1]
    print(f"  strong covariate shifts the input alarm always flags but that never harm the model: "
          f"{len(harmless)} of {len(strong)}")

    for group, group_predictors in predictors.items():
        batches = sum(r["family"] != "no drift" and (group == "all drift" or r["family"] == group) for r in results)
        print(f"\n==> Each label-free alarm as a predictor of harm: {group} ({batches} batches, "
              f"{group_predictors['inputs']['harmed']} harmed)")
        print(f"{'alarm':34} {'alarms':>6} {'of which harmed':>15} {'harmed batches caught':>21} "
              f"{'no-drift false alarms':>21}")
        for signal, p in group_predictors.items():
            print(f"{SIGNALS[signal]:34} {p['alarms']:6} {pct(p['precision']):>15} {pct(p['recall']):>21} "
                  f"{pct(families['no drift'][signal]):>21}")
    print(f"(actual quality alarms on no-drift batches: {pct(families['no drift']['harmed'])})")

    print("\n==> How far the estimate's change is from the actual change (mean absolute error), by kind of drift")
    for family_name in FAMILIES:
        e = families[family_name]["estimate_change_abs_error"]
        print(f"{family_name:16} accuracy {e['accuracy']:.3f}   recall {e['recall']:.3f}")
    print("\n==> Rank correlation (Spearman) with the actual fall in recall")
    for family_name, c in correlations.items():
        print(f"{family_name:16} " + "   ".join(f"{k} {v:+.2f}" for k, v in c.items()))

    plot(results, limits, baseline, run_dir / "impact.png")
    output = {"settings": {"batch_rows": BATCH_ROWS, "calibration_batches": args.calibration_batches,
                           "batches": args.batches, "target_false_alarms": TARGET_FALSE_ALARMS,
                           "numeric_tilt": NUMERIC_TILT, "category_factor": CATEGORY_FACTOR,
                           "affected_share": AFFECTED_SHARE, "moved_share": MOVED_SHARE, "near_line": NEAR_LINE,
                           "production_share": PRODUCTION_SHARE, "categories": state["categories"]},
              "limits": limits, "baseline": baseline, "families": families, "predictors": predictors,
              "correlations": correlations, "scenarios": table, "batches": results}
    (run_dir / "impact.json").write_text(json.dumps(output, indent=2))
    print(f"\nSaved {run_dir / 'impact.json'} and {run_dir / 'impact.png'}")
    return output


if __name__ == "__main__":
    main()
