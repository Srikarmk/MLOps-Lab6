"""The monitored model: gradient boosted trees that predict whether a person's income is over $50K."""

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

from monitoring.data import CATEGORICAL, NUMERICAL

TARGET = "class"
POSITIVE = ">50K"
NEGATIVE = "<=50K"
FEATURES = [c for c in NUMERICAL + CATEGORICAL if c != TARGET]
HELD_OUT_FRACTION = 0.3
SEED = 0


def split_reference(reference, held_out=HELD_OUT_FRACTION, seed=SEED):
    """Split the reference data into (train, held_out), with the same share of high incomes in each.

    The model is trained on one part. The other is the monitoring reference: the model's predictions on it
    show how it performs on data like its training data, which training data itself can't (the model has
    seen it, so it scores better there).
    """
    return train_test_split(reference, test_size=held_out, stratify=reference[TARGET], random_state=seed)


def train_model(train, seed=SEED):
    """Gradient boosted trees on the 14 other columns. Categorical columns are used as categories directly
    (from their pandas dtype), so no encoding is needed, and missing values are handled by the model."""
    model = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=seed)
    return model.fit(train[FEATURES], train[TARGET] == POSITIVE)


def add_predictions(model, frame):
    """A copy of `frame` with the model's `probability` of a high income and its `prediction` (at 0.5)."""
    frame = frame.copy()
    frame["probability"] = model.predict_proba(frame[FEATURES])[:, 1]
    frame["prediction"] = (frame["probability"] >= 0.5).map({True: POSITIVE, False: NEGATIVE})
    frame[TARGET] = frame[TARGET].astype(str)  # the same type as the prediction, so Evidently can compare them
    return frame
