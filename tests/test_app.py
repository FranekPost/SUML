import pytest

from app.predict import predict


@pytest.mark.parametrize(
    ("features", "expected_species"),
    [
        ([5.1, 3.5, 1.4, 0.2], "Setosa"),
        ([6.0, 2.9, 4.5, 1.5], "Versicolor"),
        ([6.9, 3.1, 5.4, 2.1], "Virginica"),
        ([7.1, 3.1, 5.4, 2.1], "Virginica"),
    ],
)
def test_predicts_reference_species(features: list[float], expected_species: str) -> None:
    assert predict(features) == expected_species
