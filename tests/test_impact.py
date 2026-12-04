"""The kinds of drift in python -m monitoring.impact, the label-free estimate, and a quick end-to-end run."""

import json

import numpy as np
import pandas as pd
import pytest
from evidently import Report
from evidently.presets import DataDriftPreset

from monitoring import impact, lab
from monitoring.model import FEATURES, NEGATIVE, POSITIVE, TARGET


@pytest.fixture(scope="module")
def state():
    state = impact.build_state()
    impact._state.update(state)
    return state


def test_the_estimate_is_right_when_the_probabilities_are():
    rng = np.random.default_rng(0)
    p = rng.beta(0.5, 1.5, 200_000)
    label = rng.random(p.size) < p  # each person is a high earner with exactly their probability
    batch = pd.DataFrame({"probability": p})
    estimated = impact.estimate(batch)
    predicted = p >= 0.5
    assert estimated["accuracy"] == pytest.approx((predicted == label).mean(), abs=0.003)
    assert estimated["recall"] == pytest.approx(predicted[label].mean(), abs=0.005)


def test_covariate_shift_moves_one_column_and_keeps_each_rows_label_and_prediction(state):
    pool = state["no_drift"]
    up = impact.covariate_shift(np.random.default_rng(0), "age", "up", "strong")
    down = impact.covariate_shift(np.random.default_rng(0), "age", "down", "strong")
    assert down["age"].mean() < pool["age"].mean() < up["age"].mean()
    pd.testing.assert_frame_equal(up, pool.loc[up.index])  # rows are resampled, not changed


def test_categorical_shift_targets_a_real_category(state):
    for column, picked in state["categories"].items():
        assert "nan" not in picked.values(), column  # missing values are not a category
    batch = impact.covariate_shift(np.random.default_rng(0), "sex", "down", "strong")
    assert (batch["sex"] == "Female").mean() > 0.85 > (state["no_drift"]["sex"] == "Female").mean()


def test_a_broken_feature_changes_only_that_column_and_is_scored_again(state):
    seed = [5]
    clean = impact.make_batch({"family": "no drift"}, seed)
    broken = impact.broken_feature(np.random.default_rng(seed), "capital-gain lost", "strong")
    assert (broken["capital-gain"] == 0).all()
    other = [c for c in FEATURES if c != "capital-gain"] + [TARGET]
    pd.testing.assert_frame_equal(broken[other], clean[other])
    had_gain = clean["capital-gain"] > 0
    assert (broken["probability"][had_gain] != clean["probability"][had_gain]).all()
    np.testing.assert_allclose(broken["probability"][~had_gain], clean["probability"][~had_gain])


def test_concept_drift_changes_only_labels_near_the_line(state):
    seed = [6]
    clean = impact.make_batch({"family": "no drift"}, seed)
    drifted = impact.concept_drift(np.random.default_rng(seed), "rise", "strong")
    pd.testing.assert_frame_equal(drifted.drop(columns=[TARGET]), clean.drop(columns=[TARGET]))
    moved = drifted[TARGET] != clean[TARGET]
    assert moved.sum() > 10
    assert (clean[TARGET][moved] == NEGATIVE).all() and (drifted[TARGET][moved] == POSITIVE).all()
    assert drifted["probability"][moved].between(*impact.NEAR_LINE["rise"]).all()


def test_the_labs_shift_takes_its_share_from_production(state):
    batch = impact.labs_shift(np.random.default_rng(0), "medium")
    assert len(batch) == impact.BATCH_ROWS
    assert batch["education"].isin(state["production"]["education"].unique()).mean() == 0.5


def test_evidently_errors_on_a_column_that_is_entirely_missing(state):
    """Why "native-country lost" fills the column in: Evidently 0.7.23 raises instead of reporting drift."""
    batch = state["no_drift"].head(500).copy()
    batch["native-country"] = pd.Categorical([np.nan] * len(batch),
                                             categories=batch["native-country"].cat.categories)
    with pytest.raises(ValueError, match="empty column 'native-country'"):
        Report([DataDriftPreset(columns=FEATURES)]).run(current_data=lab.to_dataset(batch),
                                                       reference_data=lab.to_dataset(state["reference"]))


def test_the_quick_measurement_runs(tmp_path):
    output = impact.main(["--quick", "--runs-dir", str(tmp_path)])
    run_dir = next(tmp_path.iterdir())
    assert (run_dir / "impact.png").exists()
    saved = json.loads((run_dir / "impact.json").read_text())
    assert len(saved["batches"]) == len(impact.scenarios(1))
    assert {b["family"] for b in saved["batches"]} == set(impact.FAMILIES)
    assert set(output["predictors"]["all drift"]) == set(impact.SIGNALS) - {"harmed"}
