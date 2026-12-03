"""Streamlit interface for interactive Iris species prediction."""

import streamlit as st

# Streamlit executes this file with the app directory on ``sys.path``. Importing
# the sibling module directly avoids the script name (app.py) shadowing the app
# package during ``streamlit run app/app.py``.
from predict import predict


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
        species = predict(measurements)
    except (FileNotFoundError, ValueError) as error:
        st.error(f"Prediction unavailable: {error}")
    else:
        st.success(f"Predicted species: **{species}**")

st.info(
    "The feature order matters: sepal length, sepal width, petal length, "
    "then petal width. The saved model is loaded for prediction; it is not "
    "retrained by this app."
)
