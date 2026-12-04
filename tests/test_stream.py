"""The day-by-day stream: production share, out-of-fold predictions, alert limits, and the Evidently workspace."""

import numpy as np
from evidently.ui.workspace import Workspace
from sklearn.metrics import accuracy_score

from monitoring import stream
from monitoring.model import POSITIVE, TARGET


def test_production_rows_start_on_day_9_and_grow_10_points_a_day():
    shares = {day: stream.production_share(day) for day in range(1, 21)}
    assert all(shares[d] == 0 for d in range(1, 9))
    assert shares[9] == 0.1 and shares[13] == 0.5 and shares[18] == shares[20] == 1.0


def test_out_of_fold_predictions_score_training_rows_like_new_data(scored):
    train, held_out, _, model = scored
    rows = stream.out_of_fold(train)
    accuracy = lambda frame: accuracy_score(frame[TARGET] == POSITIVE, frame["prediction"] == POSITIVE)
    in_sample = accuracy_score(train[TARGET] == POSITIVE, model.predict(train[stream.FEATURES]))
    assert abs(accuracy(rows) - accuracy(held_out)) < 0.015  # 0.880 against 0.887
    assert in_sample - accuracy(rows) > 0.03  # in-sample predictions look better than they are (0.925)


def test_alert_limits_are_set_at_the_target_false_alarm_rate():
    rng = np.random.default_rng(0)
    columns = stream.FEATURES
    days = [{"columns": {c: {"driftness": float(rng.random())} for c in columns}, "probability": float(rng.random()),
             "accuracy": float(rng.random()), "recall": float(rng.random())} for _ in range(400)]
    limits = stream.alert_limits(days)
    assert np.mean([d["probability"] > limits["probability"] for d in days]) <= 0.05
    assert np.mean([d["accuracy"] < limits["accuracy"] or d["recall"] < limits["recall"] for d in days]) <= 0.06
    assert set(limits["inputs_without_education"]) == set(columns) - set(stream.EDUCATION_COLUMNS)


def test_the_stream_stores_its_days_and_a_rerun_replaces_them(tmp_path, monkeypatch):
    monkeypatch.setattr(stream, "DAYS", 3)
    workspace = tmp_path / "workspace"
    for _ in range(2):
        output = stream.main(["--quick", "--workspace", str(workspace), "--runs-dir", str(tmp_path / "runs")])
    assert [row["day"] for row in output["timeline"]] == [1, 2, 3]
    projects = Workspace(str(workspace)).list_projects()
    assert sorted(p.name for p in projects) == sorted(stream.PROJECTS.values())
    assert all(len(Workspace(str(workspace)).list_runs(p.id)) == 3 for p in projects)
