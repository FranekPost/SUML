# SUML Delivery 5 · Iris model comparison

On macOS with uv installed, double-click **demo.command** or run
`./demo.command` from Terminal. Keep the terminal open during the demo.
It starts local services and reuses the saved experiment on this Mac.
A fresh checkout needs a training run to populate its own MLflow store.

## Run manually

From the repository root, set up Python 3.11 and start MLflow.

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements-dev.txt
mlflow server --host localhost --backend-store-uri sqlite:///mlflow.db --port 5000 --workers 1
```

In a second terminal at the same root, run the comparison and start the app.

```bash
source .venv/bin/activate
python train_model.py
streamlit run app/app.py --server.address 127.0.0.1
```

Each training invocation creates four runs and registers one new version.
The SQLite database and mlartifacts directory are local. Keep both together.
The Docker image uses only the runtime dependencies and the saved app files.
Run `python -m pytest -q` to test predictions, the UI and two training
cycles in a separate temporary database.

## Class demo

1. Open [MLflow](http://localhost:5000) and select **iris-model-zoo**.
   An experiment groups related trials. A run records one fitted candidate.
   All four runs from one invocation share a batch tag.
2. Compare SVM and Random Forest. Inspect the parameters, validation metrics,
   classification report, confusion matrix and joblib file in each run.
   The MLflow model appears under model outputs.
3. Show the selection in train_model.py. We stratify 150 flowers into 120
   training and 30 validation examples with seed 42. Each species contributes
   equally to macro F1. The largest unrounded score wins, with ties going to
   the first declared model. These are validation scores used for selection.
4. Scaling stays inside the fitted pipelines. SVM uses five-fold calibration
   on training data for probabilities. All four models use macro one-vs-rest
   ROC-AUC. A registered **IrisModel** version points to the chosen model.
   MLflow increments that number independently of the project tag v1.0.0.
5. Match the registry run ID to app/model_meta.json. The app checks the
   SHA-256 digest of app/model.joblib so the displayed metrics describe the
   model serving predictions. A new digest invalidates the cached model.
6. In [Streamlit](http://127.0.0.1:8501), click **Predict species** with the
   default inputs for Setosa. Try sepal length 6.9, sepal width 3.1, petal
   length 5.4 and petal width 2.1 cm for Virginica. Show the run ID,
   validation results and MLflow link below the form.
