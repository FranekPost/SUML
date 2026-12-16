"""Delivery 5: compare Iris classifiers and publish one validation winner."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import joblib
import mlflow
import mlflow.sklearn
import sklearn
from matplotlib.figure import Figure
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report,
    precision_recall_fscore_support, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

APP = Path(__file__).resolve().parent / "app"
SEED = 42
VERSION = "v1.0.0"


# Only for the estimators fitted here, using the pinned sklearn/skops versions.
TRUSTED_TYPES = {
    "Random Forest": ["sklearn.tree._tree.Tree"],
    "SVM": ["sklearn.calibration._CalibratedClassifier", "sklearn.calibration._SigmoidCalibration"],
    "KNN": ["sklearn.metrics._dist_metrics.EuclideanDistance64", "sklearn.neighbors._kd_tree.KDTree"],
}


def candidates():
    return {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=500, random_state=SEED)
        ),
        "SVM": CalibratedClassifierCV(
            make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0)), cv=5
        ),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    }


def evaluate(model, x, y):
    predicted = model.predict(x)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predicted, average="macro", zero_division=0
    )
    return predicted, {
        "accuracy": accuracy_score(y, predicted),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "roc_auc": roc_auc_score(y, model.predict_proba(x), multi_class="ovr", average="macro"),
    }


def train_model(destination=APP, tracking_uri="http://127.0.0.1:5000"):
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("iris-model-zoo")
    iris = load_iris()
    x_train, x_val, y_train, y_val = train_test_split(
        iris.data, iris.target, stratify=iris.target, test_size=0.2, random_state=SEED
    )
    batch = uuid4().hex
    results = []
    with TemporaryDirectory(dir=destination) as tmp:
        for name, model in candidates().items():
            tags = {"version": VERSION, "split": "validation", "batch": batch, "model": name}
            with mlflow.start_run(run_name=name, tags=tags) as run:
                folder = Path(tmp) / run.info.run_id
                folder.mkdir()
                mlflow.log_params({"model_name": name, "split_seed": SEED, "validation_size": 0.2})
                mlflow.log_params({
                    key: value for key, value in model.get_params().items()
                    if value is None or isinstance(value, (str, bool, int, float))
                })
                model.fit(x_train, y_train)
                predicted, metrics = evaluate(model, x_val, y_val)
                mlflow.log_metrics(metrics)
                print(f"{name:22} validation F1-macro {metrics['f1_macro']:.6f}")
                figure = Figure(figsize=(6, 5), layout="constrained")
                ConfusionMatrixDisplay.from_predictions(
                    y_val, predicted, display_labels=iris.target_names,
                    cmap="Blues", colorbar=False, ax=figure.subplots(),
                )
                figure.suptitle(f"{name} · validation")
                figure.savefig(folder / "confusion_matrix.png", dpi=150)
                report = classification_report(y_val, predicted, target_names=iris.target_names)
                (folder / "classification_report.txt").write_text(report)
                joblib.dump(model, folder / "model.joblib")
                mlflow.log_artifacts(str(folder))
                logged = mlflow.sklearn.log_model(
                    model, name="model", input_example=x_train[:3],
                    pip_requirements=[f"scikit-learn=={sklearn.__version__}", "skops==0.16.0"],
                    serialization_format="skops", skops_trusted_types=TRUSTED_TYPES.get(name, []),
                )
                results.append({
                    "best_model": name, "metrics": metrics, "version": VERSION,
                    "mlflow_run_id": run.info.run_id, "model_uri": logged.model_uri,
                })

        # Stable tie break: first candidate in declaration order.
        winner = max(results, key=lambda result: result["metrics"]["f1_macro"])
        source = Path(tmp) / winner["mlflow_run_id"] / "model.joblib"
        restored = joblib.load(source)
        if evaluate(restored, x_val, y_val)[1] != winner["metrics"]:
            raise RuntimeError("Reloaded model failed validation")
        registered = mlflow.register_model(winner["model_uri"], "IrisModel")
        winner["registry_version"] = registered.version
        winner["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        metadata = Path(tmp) / "model_meta.json"
        metadata.write_text(json.dumps(winner, indent=2) + "\n")
        source.replace(destination / "model.joblib")
        metadata.replace(destination / "model_meta.json")
    print(f"Winner: {winner['best_model']} | F1-macro {winner['metrics']['f1_macro']:.6f}")
    return winner


if __name__ == "__main__":
    train_model()
