"""The model, its held-out reference, and its predictions."""

import numpy as np
import pandas as pd

from monitoring.model import FEATURES, NEGATIVE, POSITIVE, TARGET, add_predictions, split_reference


def test_the_reference_is_split_with_the_same_share_of_high_incomes(split):
    reference, _ = split
    train, held_out = split_reference(reference)
    assert (len(train), len(held_out)) == (9_908, 4_247)
    assert not set(train.index) & set(held_out.index)
    share = lambda frame: (frame[TARGET] == POSITIVE).mean()
    assert abs(share(train) - share(held_out)) < 0.001


def test_predictions_follow_the_probability_and_leave_the_input_unchanged(split, scored):
    _, held_out, _, model = scored
    reference, _ = split
    before = reference.copy()
    frame = add_predictions(model, reference)
    pd.testing.assert_frame_equal(reference, before)
    assert frame["probability"].between(0, 1).all()
    assert (frame["prediction"] == np.where(frame["probability"] >= 0.5, POSITIVE, NEGATIVE)).all()
    assert frame[TARGET].map(type).eq(str).all()  # the same type as the prediction, so Evidently can compare them


def test_production_education_levels_are_scored_as_missing(scored):
    """Production's education levels never occur in training, and the model treats them as missing."""
    _, _, production, model = scored
    missing = production[FEATURES].head(500).copy()
    missing["education"] = pd.Categorical([np.nan] * len(missing), categories=missing["education"].cat.categories)
    np.testing.assert_array_equal(model.predict_proba(production[FEATURES].head(500)), model.predict_proba(missing))
