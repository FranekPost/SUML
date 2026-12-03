# Interactive Iris Prediction App

A small Streamlit application that loads a trained logistic-regression model and
predicts an Iris flower's species from four measurements.

## Project structure

```text
.
├── train_model.py
├── model.joblib
├── app/
│   ├── app.py
│   └── predict.py
└── tests/
```

## Setup

The project targets Python 3.11. With [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements-dev.txt
```

To install only the packages needed to run the app, use `requirements.txt`
instead.

## Train the model

The generated model is already included. Recreate it at any time with:

```bash
python train_model.py
```

The script trains a logistic-regression classifier from scikit-learn's Iris
dataset, evaluates it, and saves `model.joblib` beside the script.

## Run the app

From the project root:

```bash
streamlit run app/app.py
```

Open the local URL printed by Streamlit, normally
<http://localhost:8501>. Enter the four measurements in centimeters and choose
**Predict species**.

The model expects values in this exact order:

1. Sepal length
2. Sepal width
3. Petal length
4. Petal width

## Run the tests

```bash
pytest
```

The tests cover model generation, input validation, all three reference species,
working-directory-independent model loading, and the Streamlit interaction.
