"""How often does the drift check raise a false alarm, and how much drift does it catch? Measured, not assumed.

    python -m monitoring.calibrate             the full measurement (a few minutes, in parallel)
    python -m monitoring.calibrate --quick     a quick check that everything runs

Evidently picks each column's drift method from the size of the *reference* data: above 1,000 rows a distance
(Wasserstein for numbers, Jensen-Shannon for categories, threshold 0.1), at 1,000 rows or fewer a statistical
test (Kolmogorov-Smirnov, chi-square or a z-test, drift when the p-value is below 0.05). This measures both:
the lab's 4,247-row reference, and a 1,000-row sample of it.

For each reference and batch size, batches of the model's 14 input columns are checked:
- no-drift batches: random rows from the training data, which comes from the same people as the reference
  (two separate sets: one to calibrate thresholds on, one to measure false alarms on)
- shifted batches: a share of the rows (10% to 100%) taken from production instead

and three alarm rules are compared:
- Evidently's dataset rule: at least half the columns drift, with the default thresholds
- any column drifts, with the default thresholds
- any column drifts, with thresholds calibrated on the first set of no-drift batches so that 5% of them alarm

Each rule is measured on all 14 columns, and on the 12 without `education` and `education-num`: production's
education levels never occur in the reference, so those two columns give the shift away, and real drift rarely
comes with a column that is the shift itself.

Writes runs/<date-time>-calibrate/calibration.json and calibration.png.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REFERENCES = {"distance": None, "p-value": 1000}  # reference rows: all 4,247 held-out rows, or a sample of 1,000
BATCH_SIZES = [100, 300, 1000, 3000]
SHIFTS = [0.1, 0.25, 0.5, 1.0]  # share of each shifted batch taken from production
TARGET_FALSE_ALARMS = 0.05
SETS = {"calibrate": 0, "evaluate": 1, "shifted": 2}  # seed offsets, so no two batches share their random draws
COLUMN_SETS = {"all 14 columns": None, "without education": ["education", "education-num"]}  # None: all; else left out
DRIFT_SHARE = 0.5  # Evidently's dataset rule: at least this share of the columns drift

_state = {}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python -m monitoring.calibrate", description=__doc__.splitlines()[0])
    parser.add_argument("--batches", type=int, default=200,
                        help="no-drift batches per set (calibrate, evaluate) and setting (default 200)")
    parser.add_argument("--shifted-batches", type=int, default=100,
                        help="shifted batches per shift and setting (default 100)")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="parallel processes (default: all cores)")
    parser.add_argument("--runs-dir", default="runs", help="where run folders are created (default runs/)")
    parser.add_argument("--quick", action="store_true", help="a fast check: 2 batch sizes, 1 shift, few batches")
    args = parser.parse_args(argv)
    if args.quick:
        args.batches, args.shifted_batches = 10, 5
    args.batch_sizes = [100, 1000] if args.quick else BATCH_SIZES
    args.shifts = [0.5] if args.quick else SHIFTS
    return args


def load_state():
    """The training rows (no-drift batches come from them), the production rows and the references.

    Called once in every worker process, so the data isn't sent with each batch.
    """
    from monitoring.data import load_adult, split_by_education
    from monitoring.model import FEATURES, split_reference

    reference, production = split_by_education(load_adult())
    train, held_out = split_reference(reference)
    _state.update(train=train[FEATURES], production=production[FEATURES], references={
        name: held_out[FEATURES] if rows is None else held_out[FEATURES].sample(rows, random_state=0)
        for name, rows in REFERENCES.items()})


def make_batch(n, shift, seed):
    """`n` rows: a share `shift` from production, the rest from the training rows."""
    rng = np.random.default_rng(seed)
    n_shifted = round(n * shift)
    parts = [_state["train"].iloc[rng.choice(len(_state["train"]), n - n_shifted, replace=False)]]
    if n_shifted:
        parts.append(_state["production"].iloc[rng.choice(len(_state["production"]), n_shifted, replace=False)])
    return pd.concat(parts)


def check_batch(task):
    """Evidently's drift report for one batch: each column's score and default verdict, and the dataset verdict.

    The score is returned as "drift-ness", higher meaning more drift: the distance itself, or minus the p-value.
    """
    import warnings

    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    from monitoring.data import CATEGORICAL, NUMERICAL
    from monitoring.lab import summarize
    from monitoring.model import FEATURES, TARGET

    if not _state:
        load_state()
    reference_name, n, shift, seed = task
    definition = DataDefinition(numerical_columns=NUMERICAL, categorical_columns=[c for c in CATEGORICAL if c != TARGET])
    with warnings.catch_warnings():
        # chi-square divides by zero when a batch has a category the reference lacks; its p-value is then 0
        warnings.simplefilter("ignore", RuntimeWarning)
        evaluated = Report([DataDriftPreset()], include_tests=True).run(
            current_data=Dataset.from_pandas(make_batch(n, shift, seed), data_definition=definition),
            reference_data=Dataset.from_pandas(_state["references"][reference_name], data_definition=definition))
    summary = summarize(evaluated, features=FEATURES, outputs=[])
    return {"columns": {r["column"]: {"driftness": -r["score"] if "p_value" in r["method"] else r["score"],
                                      "drifted": r["drifted"], "method": r["method"]} for r in summary["features"]},
            "dataset_drifted": summary["dataset"]["dataset_drifted"]}


def column_set(name, all_columns):
    left_out = COLUMN_SETS[name] or []
    return [c for c in all_columns if c not in left_out]


def calibrate_thresholds(batches, columns, target=TARGET_FALSE_ALARMS):
    """Per-column thresholds on drift-ness, so that about `target` of these no-drift batches alarm (any of
    `columns` above its threshold).

    Every column gets the same quantile of its own scores. Columns differ in how much their scores vary by
    chance, so a common quantile, rather than a common threshold, gives each the same share of the alarms.
    The lowest quantile that keeps the alarm rate at or below `target` is used.

    A batch alarms when a score is above its column's threshold. Evidently's tests flag a score *at or above*
    the threshold, so each threshold is returned as the next number above the calibrated one: Evidently then
    gives the same verdicts. It matters for a column that is constant before monitoring starts: its scores are
    all exactly 0, and a threshold of 0 would flag it in every batch.
    """
    scores = {c: np.array([b["columns"][c]["driftness"] for b in batches]) for c in columns}
    above = lambda thresholds: {c: float(np.nextafter(t, np.inf)) for c, t in thresholds.items()}
    for level in np.arange(0.90, 1.0, 0.0005):
        thresholds = {c: float(np.quantile(scores[c], level, method="higher")) for c in columns}
        if alarm_rate(batches, thresholds) <= target:
            return above(thresholds), round(float(level), 4)
    return above({c: float(scores[c].max()) for c in columns}), 1.0


def alarms(batch, thresholds):
    return any(batch["columns"][c]["driftness"] > t for c, t in thresholds.items())


def alarm_rate(batches, thresholds):
    return float(np.mean([alarms(b, thresholds) for b in batches]))


def dataset_rule(batch, columns):
    """Evidently's dataset rule on `columns`: at least half of them drift at the default thresholds."""
    return float(np.mean([batch["columns"][c]["drifted"] for c in columns])) >= DRIFT_SHARE


def rates(batches, columns, thresholds):
    """The share of batches each rule alarms on."""
    return {"dataset_rule": float(np.mean([dataset_rule(b, columns) for b in batches])),
            "any_column_default": float(np.mean([any(b["columns"][c]["drifted"] for c in columns) for b in batches])),
            "any_column_calibrated": alarm_rate(batches, thresholds)}


def column_false_alarms(batches):
    """Per column, the share of no-drift batches its default test flags."""
    return {c: float(np.mean([b["columns"][c]["drifted"] for b in batches])) for c in batches[0]["columns"]}


RULES = {"dataset_rule": "Evidently's dataset rule", "any_column_default": "any column, default thresholds",
         "any_column_calibrated": "any column, calibrated"}


def plot(results, path):
    """False alarms of each rule by batch size, and how much drift the calibrated rule catches."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(results), 2, figsize=(14, 3.8 * len(results)), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1.25]})
    for row, (reference, by_size) in enumerate(results.items()):
        sizes = list(by_size)
        ax = axes[row][0]
        width = 0.8 / len(RULES)
        for i, (rule, label) in enumerate(RULES.items()):
            values = [100 * by_size[n]["all 14 columns"]["false_alarms"][rule] for n in sizes]
            ax.bar(np.arange(len(sizes)) + (i - 1) * width, values, width, label=label)
        ax.axhline(100 * TARGET_FALSE_ALARMS, color="grey", linestyle=":", linewidth=1)
        ax.set_xticks(np.arange(len(sizes)), [f"{n:,}" for n in sizes])
        ax.set_xlabel("batch size (rows)")
        ax.set_ylabel("% of no-drift batches that alarm")
        ax.set_title(f"False alarms, {reference} reference ({by_size[sizes[0]]['reference_rows']:,} rows)", fontsize=10)
        ax.legend(fontsize=8)
        ax = axes[row][1]
        for k, n in enumerate(sizes):
            for name, style in (("all 14 columns", "-"), ("without education", "--")):
                r = by_size[n][name]
                shares = sorted(float(s) for s in r["shifted"])
                ax.plot([0] + [100 * s for s in shares],
                        [100 * r["false_alarms"]["any_column_calibrated"]]
                        + [100 * r["shifted"][str(s)]["any_column_calibrated"] for s in shares],
                        style, marker="o", color=f"C{k}", label=f"{n:,} rows, {name}")
        ax.set_xlabel("% of the batch from production (0 = no drift)")
        ax.set_ylabel("% of batches that alarm")
        ax.set_title(f"Calibrated rule: drift caught, {reference} reference", fontsize=10)
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
        for a in axes[row]:
            a.grid(alpha=0.3)
            a.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    run_dir = Path(args.runs_dir) / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-calibrate")
    run_dir.mkdir(parents=True)
    load_state()
    print(f"References: {', '.join(f'{k} ({len(v):,} rows)' for k, v in _state['references'].items())}; "
          f"{args.batches} no-drift batches per set, {args.shifted_batches} per shift, {args.workers} workers")

    tasks = {}
    for r_index, reference in enumerate(REFERENCES):
        for n in args.batch_sizes:
            for set_name in ("calibrate", "evaluate"):
                tasks[(reference, n, set_name)] = [(reference, n, 0.0, [r_index, n, SETS[set_name], i])
                                                   for i in range(args.batches)]
            for shift in args.shifts:
                tasks[(reference, n, shift)] = [(reference, n, shift, [r_index, n, SETS["shifted"], int(shift * 100), i])
                                                for i in range(args.shifted_batches)]
    flat = [t for group in tasks.values() for t in group]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=load_state) as pool:
        checked = list(pool.map(check_batch, flat, chunksize=8))
    done = iter(checked)
    checked_by_key = {key: [next(done) for _ in group] for key, group in tasks.items()}
    all_columns = list(checked[0]["columns"])
    if any(dataset_rule(b, all_columns) != b["dataset_drifted"] for b in checked):
        raise RuntimeError("The dataset rule recomputed from the columns doesn't match Evidently's own verdict")

    results = {}
    for reference in REFERENCES:
        results[reference] = {}
        for n in args.batch_sizes:
            evaluate = checked_by_key[(reference, n, "evaluate")]
            results[reference][n] = {"reference_rows": len(_state["references"][reference]),
                                     "methods": {c: v["method"] for c, v in evaluate[0]["columns"].items()},
                                     "column_false_alarms": column_false_alarms(evaluate)}
            for name in COLUMN_SETS:
                columns = column_set(name, all_columns)
                thresholds, level = calibrate_thresholds(checked_by_key[(reference, n, "calibrate")], columns)
                results[reference][n][name] = {
                    "calibrated_quantile": level, "calibrated_thresholds": thresholds,
                    "false_alarms": rates(evaluate, columns, thresholds),
                    "shifted": {str(s): rates(checked_by_key[(reference, n, s)], columns, thresholds)
                                for s in args.shifts}}

    for reference, by_size in results.items():
        print(f"\n==> {reference} reference ({len(_state['references'][reference]):,} rows): % of batches that "
              f"alarm, with no drift (false alarms) and with a share of the rows from production")
        for name in COLUMN_SETS:
            print(f"{name}:")
            print(f"  {'rule':32} {'batch':>6} {'no drift':>9}" + "".join(f"{f'{s:.0%} prod':>10}" for s in args.shifts))
            for rule, label in RULES.items():
                for n, r in by_size.items():
                    r = r[name]
                    print(f"  {label:32} {n:6} {r['false_alarms'][rule]:9.0%}"
                          + "".join(f"{r['shifted'][str(s)][rule]:10.0%}" for s in args.shifts))
        worst = {n: max(r["column_false_alarms"].items(), key=lambda kv: kv[1]) for n, r in by_size.items()}
        print("Column with the most false alarms at its default threshold: "
              + "; ".join(f"batches of {n:,}: {c} {rate:.0%}" for n, (c, rate) in worst.items()))

    output = {"settings": {"references": {k: len(v) for k, v in _state["references"].items()},
                           "batches": args.batches, "shifted_batches": args.shifted_batches,
                           "target_false_alarms": TARGET_FALSE_ALARMS, "column_sets": COLUMN_SETS},
              "results": results}
    (run_dir / "calibration.json").write_text(json.dumps(output, indent=2))
    plot(results, run_dir / "calibration.png")
    print(f"\nSaved {run_dir / 'calibration.json'} and {run_dir / 'calibration.png'}")
    return output


if __name__ == "__main__":
    main()
