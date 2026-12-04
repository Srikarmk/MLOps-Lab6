"""Shared test data: the Adult data (downloaded once and cached by scikit-learn), its split, and the model."""

import re
from pathlib import Path

import pytest

from monitoring.data import load_adult, split_by_education
from monitoring.model import add_predictions, split_reference, train_model

README = Path(__file__).resolve().parent.parent / "README.md"


@pytest.fixture(scope="session")
def adult():
    return load_adult()


@pytest.fixture(scope="session")
def split(adult):
    return split_by_education(adult)


@pytest.fixture(scope="session")
def scored(split):
    """train, the scored held-out reference, the scored production rows, and the model."""
    reference, production = split
    train, held_out = split_reference(reference)
    model = train_model(train)
    return train, add_predictions(model, held_out), add_predictions(model, production), model


@pytest.fixture
def readme_output():
    """The README's "You should see" block for a command (the first ```text block after it)."""
    def block(command):
        text = README.read_text()
        start = text.index(f"```bash\n{command}\n```")
        return re.search(r"```text\n(.*?)\n```", text[start:], re.S).group(1)
    return block
