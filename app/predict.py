"""Prediction boundary for the trained Iris classifier."""

from collections.abc import Sequence
from functools import lru_cache
import math
from pathlib import Path
from typing import Any

import joblib


MODEL_PATH = Path(__file__).resolve().parent.parent / "model.joblib"
SPECIES_BY_LABEL = {
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica",
}


@lru_cache(maxsize=1)
def _load_model() -> Any:
    """Load the trained model once, regardless of the launch directory."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run `python train_model.py` first."
        )
    return joblib.load(MODEL_PATH)


def _validate_features(features: Sequence[float]) -> list[float]:
    """Return four finite floating-point measurements or raise ``ValueError``."""
    if isinstance(features, (str, bytes)):
        raise ValueError("Features must be a sequence of four numeric measurements.")

    try:
        values = list(features)
    except TypeError as error:
        raise ValueError(
            "Features must be a sequence of four numeric measurements."
        ) from error

    if len(values) != 4:
        raise ValueError(f"Expected 4 features, received {len(values)}.")

    validated: list[float] = []
    for position, value in enumerate(values, start=1):
        if isinstance(value, bool):
            raise ValueError(f"Feature {position} must be numeric, not a boolean.")
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Feature {position} must be numeric.") from error
        if not math.isfinite(numeric_value):
            raise ValueError(f"Feature {position} must be a finite number.")
        validated.append(numeric_value)

    return validated


def predict(features: Sequence[float]) -> str:
    """Predict and return the species for one flower.

    Measurements must be supplied in this order: sepal length, sepal width,
    petal length, and petal width, all in centimeters.
    """
    values = _validate_features(features)
    predicted_label = int(_load_model().predict([values])[0])

    try:
        return SPECIES_BY_LABEL[predicted_label]
    except KeyError as error:
        raise ValueError(
            f"The model returned an unknown class label: {predicted_label}."
        ) from error
