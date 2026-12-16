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


def test_streamlit_prediction(monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from app.predict import read_metadata

    directory = Path(__file__).resolve().parents[1] / "app"
    monkeypatch.syspath_prepend(str(directory))
    page = AppTest.from_file(str(directory / "app.py")).run(timeout=20)
    page.button[0].click().run(timeout=20)
    assert not page.exception
    assert "Setosa" in page.success[0].value
    meta = read_metadata()
    assert meta["best_model"] in [item.value for item in page.subheader]
    assert any(meta["mlflow_run_id"] in item.value for item in page.markdown)
    assert page.metric[0].value == f"{meta['metrics']['accuracy']:.2%}"


def test_rejects_mismatched_metadata():
    with pytest.raises(ValueError, match="do not match"):
        predict([5.1, 3.5, 1.4, 0.2], digest="wrong")
