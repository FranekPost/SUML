"""Streamlit interface for interactive Iris species prediction."""

import streamlit as st

# Streamlit executes this file with the app directory on ``sys.path``. Importing
# the sibling module directly avoids the script name (app.py) shadowing the app
# package during ``streamlit run app/app.py``.
from predict import predict, read_metadata


st.set_page_config(
    page_title="Iris Species Predictor",
    page_icon="🌸",
    layout="centered",
)

st.markdown(
    """
    <style>
        .block-container {max-width: 760px; padding-top: 3rem;}
        [data-testid="stForm"] {
            border: 1px solid rgba(125, 125, 125, 0.25);
            border-radius: 1rem;
            padding: 1.4rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🌸 Iris Species Predictor")
st.write(
    "Enter an Iris flower's four measurements. The trained classifier will "
    "identify it as **Setosa**, **Versicolor**, or **Virginica**."
)

try:
    meta = read_metadata()
except (OSError, ValueError):
    st.error("Model metadata unavailable. Run python train_model.py first.")
    st.stop()

with st.form("iris_measurements"):
    st.subheader("Flower measurements")
    st.caption("Enter every measurement in centimeters (cm).")

    left_column, right_column = st.columns(2)
    with left_column:
        sepal_length = st.number_input(
            "Sepal length (cm)",
            min_value=0.0,
            max_value=10.0,
            value=5.1,
            step=0.1,
            format="%.1f",
        )
        petal_length = st.number_input(
            "Petal length (cm)",
            min_value=0.0,
            max_value=10.0,
            value=1.4,
            step=0.1,
            format="%.1f",
        )
    with right_column:
        sepal_width = st.number_input(
            "Sepal width (cm)",
            min_value=0.0,
            max_value=10.0,
            value=3.5,
            step=0.1,
            format="%.1f",
        )
        petal_width = st.number_input(
            "Petal width (cm)",
            min_value=0.0,
            max_value=10.0,
            value=0.2,
            step=0.1,
            format="%.1f",
        )

    submitted = st.form_submit_button(
        "Predict species", type="primary", use_container_width=True
    )

if submitted:
    measurements = [sepal_length, sepal_width, petal_length, petal_width]
    try:
        species = predict(measurements, digest=meta["sha256"])
    except (FileNotFoundError, ValueError) as error:
        st.error(f"Prediction unavailable: {error}")
    else:
        st.success(f"Predicted species: **{species}**")

st.divider()
st.subheader(meta["best_model"])
st.caption(f"Project {meta['version']}  ·  IrisModel v{meta['registry_version']}")
accuracy, f1 = st.columns(2)
accuracy.metric("Validation accuracy", f"{meta['metrics']['accuracy']:.2%}")
f1.metric("Macro F1", f"{meta['metrics']['f1_macro']:.4f}")
st.markdown(f"MLflow run `{meta['mlflow_run_id']}`")
st.link_button("Open MLflow", "http://localhost:5000")
