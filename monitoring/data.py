"""The Adult census data (48,842 people, 1994 US census) and the original lab's reference/production split."""

from sklearn import datasets

NUMERICAL = ["education-num", "age", "capital-gain", "hours-per-week", "capital-loss", "fnlwgt"]
CATEGORICAL = ["education", "occupation", "native-country", "workclass", "marital-status", "relationship", "race",
               "sex", "class"]
# The original lab's "production" data: the three most common education levels. Everyone else is the reference.
PRODUCTION_EDUCATION = ["Some-college", "HS-grad", "Bachelors"]


def load_adult():
    """Download Adult from OpenML (once, about 3 MB, cached in ~/scikit_learn_data) as a pandas DataFrame."""
    frame = datasets.fetch_openml(name="adult", version=2, as_frame=True).frame
    missing = set(NUMERICAL + CATEGORICAL) - set(frame.columns)
    if missing:
        raise ValueError(f"OpenML's Adult data is missing expected columns: {sorted(missing)}")
    return frame


def split_by_education(frame):
    """The original lab's split: (reference, production), with production the three most common education levels."""
    in_production = frame["education"].isin(PRODUCTION_EDUCATION)
    return frame[~in_production], frame[in_production]
