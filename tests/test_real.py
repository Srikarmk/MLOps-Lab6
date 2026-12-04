"""Step 7: the Elec2 data in time order, the time split, and a quick end-to-end run of python -m monitoring.real."""

from datetime import timedelta

import numpy as np
import pytest
from evidently.ui.workspace import Workspace

from monitoring import real


@pytest.fixture(scope="module")
def elec2():
    return real.load_elec2()


def test_elec2_is_in_time_order_with_dates_that_match_its_weekdays(elec2):
    assert len(elec2) == 45_312 and elec2["day_index"].max() == 943
    first_rows = elec2.groupby("day_index")["day"].first().astype(int)
    weekdays = [(real.FIRST_DAY + timedelta(days=int(d))).isoweekday() for d in first_rows.index]
    assert list(first_rows) == weekdays  # 1 is Monday; 7 May 1996 was a Tuesday


def test_victorias_columns_are_filled_in_until_may_1997(elec2):
    assert real.first_change(elec2) == 363  # 5 May 1997, the first monitored day
    before = real.days(elec2, 0, 363)
    assert (before[real.VICTORIA].nunique() == 1).all()


def test_the_periods_follow_each_other_without_overlap(elec2):
    months = real.months(elec2, real.MONTHS)
    first = real.TRAIN_DAYS + real.REFERENCE_DAYS + real.CALIBRATION_DAYS
    assert months[0]["day_index"].min() == first
    assert all(len(m) == real.MONTH_DAYS * real.ROWS_PER_DAY for m in months)
    starts = [int(m["day_index"].min()) for m in months]
    assert np.diff(starts).tolist() == [real.MONTH_DAYS] * (real.MONTHS - 1)
    assert months[-1]["day_index"].max() <= elec2["day_index"].max()


def test_the_frozen_model_never_uses_the_victoria_columns(elec2):
    model = real.train_model(real.days(elec2, 0, real.TRAIN_DAYS))
    assert not real.used_features(model) & set(real.VICTORIA)


def test_a_column_that_is_not_described_is_refused(elec2):
    model = real.train_model(real.days(elec2, 0, real.TRAIN_DAYS))
    rows = real.add_predictions(model, real.days(elec2, real.TRAIN_DAYS, 7))
    real.to_dataset(rows)
    with pytest.raises(ValueError, match="day_index"):
        real.to_dataset(rows.assign(day_index=0))


def test_the_quick_run_stores_its_months(tmp_path):
    workspace = tmp_path / "workspace"
    output = real.main(["--quick", "--workspace", str(workspace), "--runs-dir", str(tmp_path / "runs")])
    assert [row["start"] for row in output["timeline"]] == ["1997-05-05", "1997-06-03", "1997-07-02", "1997-07-31"]
    assert (next((tmp_path / "runs").iterdir()) / "real.png").exists()
    (project,) = Workspace(str(workspace)).search_project(real.PROJECTS["real"])
    assert len(Workspace(str(workspace)).list_runs(project.id)) == 4
