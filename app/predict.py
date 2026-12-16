"""Prediction boundary for the trained Iris classifier."""

from collections.abc import Sequence
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any

import joblib


MODEL_PATH = Path(__file__).with_name("model.joblib")
SPECIES_BY_LABEL = {
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica",
}


def read_metadata():
    return json.loads(MODEL_PATH.with_name("model_meta.json").read_text())


@lru_cache(maxsize=1)
def _load_model(digest: str) -> Any:
    data = MODEL_PATH.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Model and metadata do not match. Reload after training finishes.")
    return joblib.load(io.BytesIO(data))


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


def predict(features: Sequence[float], *, digest: str | None = None) -> str:
    """Predict and return the species for one flower.

    Measurements must be supplied in this order: sepal length, sepal width,
    petal length, and petal width, all in centimeters.
    """
    values = _validate_features(features)
    predicted_label = int(_load_model(digest or read_metadata()["sha256"]).predict([values])[0])

    try:
        return SPECIES_BY_LABEL[predicted_label]
    except KeyError as error:
        raise ValueError(
            f"The model returned an unknown class label: {predicted_label}."
        ) from error
