"""Train and persist the classifier used by the Iris Streamlit app."""

from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


MODEL_PATH = Path(__file__).resolve().with_name("model.joblib")


def train_model(output_path: str | Path = MODEL_PATH) -> LogisticRegression:
    """Train the Delivery 1 model and save it to ``output_path``."""
    dataset = load_iris()
    features, labels = load_iris(return_X_y=True)

    print(f"Samples: {len(features)}")
    print(f"Features per sample: {len(features[0])}")
    print(f"Feature names: {dataset.feature_names}")
    print(f"Target names: {dataset.target_names}")

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.20,
        random_state=42,
    )

    model = LogisticRegression(max_iter=200)
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.3f}")
    print(f"Confusion matrix:\n{confusion_matrix(y_test, predictions)}")

    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination)

    loaded_model = joblib.load(destination)
    loaded_predictions = loaded_model.predict(x_test)
    print(f"Loaded accuracy: {accuracy_score(y_test, loaded_predictions):.3f}")
    print(f"Saved model to: {destination}")

    return loaded_model


if __name__ == "__main__":
    train_model()
