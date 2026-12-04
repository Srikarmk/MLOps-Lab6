"""The original lab's data and split."""

import pandas as pd
import pytest

from monitoring import data


def test_the_split_matches_the_original_lab(adult, split):
    reference, production = split
    assert len(adult) == 48_842
    assert (len(reference), len(production)) == (14_155, 34_687)
    assert set(production["education"].unique()) == set(data.PRODUCTION_EDUCATION)
    assert not reference["education"].isin(data.PRODUCTION_EDUCATION).any()


def test_data_without_an_expected_column_is_refused(monkeypatch, adult):
    broken = type("Bunch", (), {"frame": adult.drop(columns=["fnlwgt"])})
    monkeypatch.setattr(data.datasets, "fetch_openml", lambda **kwargs: broken)
    with pytest.raises(ValueError, match="fnlwgt"):
        data.load_adult()


def test_every_column_is_described_as_numerical_or_categorical(adult):
    assert set(data.NUMERICAL + data.CATEGORICAL) == set(adult.columns)
    assert all(pd.api.types.is_numeric_dtype(adult[c]) for c in data.NUMERICAL)
