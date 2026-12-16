"""Run the full comparison twice in an isolated tracking store."""

from pathlib import Path

import mlflow
from mlflow import MlflowClient

from train_model import train_model


def test_registry_and_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    uri = f"sqlite:///{tmp_path / 'test.db'}"
    try:
        for version in (1, 2):
            winner = train_model(tmp_path, uri)
            client = MlflowClient(uri)
            experiment = client.get_experiment_by_name("iris-model-zoo")
            runs = client.search_runs([experiment.experiment_id])
            assert len(runs) == 4 * version
            current = client.get_run(winner["mlflow_run_id"])
            batch = [r for r in runs if r.data.tags["batch"] == current.data.tags["batch"]]
            assert {r.info.run_name for r in batch} == {
                "Random Forest", "Logistic Regression", "SVM", "KNN"
            }
            for run in batch:
                assert run.info.status == "FINISHED"
                assert {"accuracy", "f1_macro", "precision_macro", "recall_macro",
                        "roc_auc"} <= run.data.metrics.keys()
                assert {"classification_report.txt", "confusion_matrix.png", "model.joblib"} <= {
                    a.path for a in client.list_artifacts(run.info.run_id)
                }
                assert run.outputs.model_outputs
            assert current.data.metrics["f1_macro"] == max(r.data.metrics["f1_macro"] for r in batch)
            assert int(winner["registry_version"]) == version
            assert client.get_model_version("IrisModel", str(version)).run_id == current.info.run_id
            artifact = client.download_artifacts(current.info.run_id, "model.joblib")
            assert Path(artifact).read_bytes() == (tmp_path / "model.joblib").read_bytes()
    finally:
        mlflow.set_tracking_uri(previous)
