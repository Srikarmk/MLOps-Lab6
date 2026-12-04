"""Calibrated thresholds and the alarm rules, and a quick end-to-end run of python -m monitoring.calibrate."""

import json

import numpy as np

from monitoring import calibrate


def batches(n, columns, seed=0):
    rng = np.random.default_rng(seed)
    return [{"columns": {c: {"driftness": float(rng.normal(scale=1 + i)), "drifted": False}
                         for i, c in enumerate(columns)}} for _ in range(n)]


def test_calibrated_thresholds_alarm_on_about_the_target_share():
    columns = ["a", "b", "c"]
    calibration = batches(400, columns)
    thresholds, level = calibrate.calibrate_thresholds(calibration, columns, target=0.05)
    assert 0.03 <= calibrate.alarm_rate(calibration, thresholds) <= 0.05
    assert 0.98 < level < 1
    # the same quantile of each column's own scores: a noisier column gets a higher threshold
    assert thresholds["a"] < thresholds["b"] < thresholds["c"]
    # and they hold on separate batches from the same distribution
    assert calibrate.alarm_rate(batches(2000, columns, seed=1), thresholds) < 0.08


def test_evidentlys_dataset_rule_needs_half_the_columns():
    columns = [str(i) for i in range(14)]
    batch = lambda k: {"columns": {c: {"drifted": i < k} for i, c in enumerate(columns)}}
    assert calibrate.dataset_rule(batch(7), columns) and not calibrate.dataset_rule(batch(6), columns)


def test_p_value_scores_become_drift_ness_with_higher_meaning_more_drift():
    checked = calibrate.check_batch(("p-value", 300, 1.0, [0]))
    education = checked["columns"]["education"]
    assert "p_value" in education["method"] and education["drifted"] and education["driftness"] <= 0


def test_the_quick_calibration_runs(tmp_path):
    output = calibrate.main(["--quick", "--runs-dir", str(tmp_path)])
    run_dir = next(tmp_path.iterdir())
    assert (run_dir / "calibration.png").exists()
    assert json.loads((run_dir / "calibration.json").read_text())["settings"]["batches"] == 10
    for by_size in output["results"].values():
        for result in by_size.values():
            rates = result["all 14 columns"]["false_alarms"]
            assert all(0 <= r <= 1 for r in rates.values())


def test_a_column_that_never_moved_alarms_only_when_it_moves():
    """Evidently flags a score at or above the threshold, so a threshold of 0 would flag a constant column always."""
    import pandas as pd
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    calibration = [{"columns": {"x": {"driftness": 0.0}}} for _ in range(50)]
    thresholds, _ = calibrate.calibrate_thresholds(calibration, ["x"])
    assert thresholds["x"] > 0
    definition = DataDefinition(numerical_columns=["x"])
    drifted = lambda current: Report([DataDriftPreset(per_column_threshold=thresholds)], include_tests=True).run(
        current_data=Dataset.from_pandas(pd.DataFrame({"x": current}), data_definition=definition),
        reference_data=Dataset.from_pandas(pd.DataFrame({"x": [1.0] * 2000}), data_definition=definition),
    ).dict()["tests"][-1]["status"] == "FAIL"
    assert not drifted([1.0] * 500)
    assert drifted([1.0] * 400 + [2.0] * 100)
