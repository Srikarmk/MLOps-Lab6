"""The monitoring report: column definitions, Evidently's verdicts, and the lab's printed results."""

import re

import pytest
from evidently import Report
from evidently.presets import DataDriftPreset

from monitoring import lab
from monitoring.model import FEATURES


def test_a_column_that_is_not_described_is_refused(scored):
    _, held_out, _, _ = scored
    with pytest.raises(ValueError, match="not described: \\['extra'\\]"):
        lab.to_dataset(held_out.assign(extra=1))
    with pytest.raises(ValueError, match="missing: \\['fnlwgt'\\]"):
        lab.to_dataset(held_out.drop(columns=["fnlwgt"]))
    with pytest.raises(ValueError, match="empty"):
        lab.to_dataset(held_out.iloc[:0])


def test_a_p_value_test_flags_drift_by_a_low_score(scored):
    """With a reference of 1,000 rows or fewer, Evidently uses p-values: drift is a LOW score."""
    _, held_out, production, _ = scored
    summary = lab.summarize(lab.monitoring_report(held_out.sample(800, random_state=0),
                                                  production.sample(800, random_state=0)))
    rows = {r["column"]: r for r in summary["features"]}
    assert "p_value" in rows["education"]["method"] and rows["education"]["drifted"]
    assert rows["education"]["score"] < rows["education"]["threshold"]
    assert all(r["drifted"] == (r["score"] < r["threshold"]) for r in summary["features"] if "p_value" in r["method"])


def test_a_column_missing_from_the_report_is_an_error(scored):
    _, held_out, production, _ = scored
    evaluated = Report([DataDriftPreset(columns=FEATURES[1:])], include_tests=True).run(
        current_data=lab.to_dataset(production.head(500)), reference_data=lab.to_dataset(held_out))
    with pytest.raises(RuntimeError, match=f"no drift result for: \\['{FEATURES[0]}'\\]"):
        lab.summarize(evaluated, outputs=[])


def test_the_lab_prints_what_the_readme_shows(tmp_path, capsys, readme_output):
    result = lab.main(["--runs-dir", str(tmp_path)])
    printed = capsys.readouterr().out.strip()
    printed = re.sub(r"runs/\S+?/report", "runs/<date-time>/report", printed.replace(str(tmp_path) + "/", "runs/"))
    assert printed == readme_output("python -m monitoring")
    assert (result["run_dir"] / "report.html").exists() and (result["run_dir"] / "report.json").exists()
