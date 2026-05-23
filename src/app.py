import sys
from pathlib import Path

# Ensures imports work when running `streamlit run src/app.py` from project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.config import BEST_MODEL_PATH, RAW_DATA_PATH
from src.data_loader import load_data
from src.predict import load_trained_model, predict_dataframe


st.set_page_config(
    page_title="Advertising Click Prediction",
    page_icon="📊",
    layout="centered",
)


@st.cache_data
def load_reference_data() -> pd.DataFrame:
    return load_data(RAW_DATA_PATH)


@st.cache_resource
def load_model():
    return load_trained_model(BEST_MODEL_PATH)


def main() -> None:
    st.title("Advertising Click Prediction App")
    st.write(
        "This app predicts whether a user is likely to click on an advertisement "
        "based on the advertising dataset features."
    )

    if not BEST_MODEL_PATH.exists():
        st.error(
            "Trained model not found. Please run `python run_pipeline.py` from the "
            "project root before starting the Streamlit app."
        )
        st.stop()

    df = load_reference_data()
    model = load_model()

    st.subheader("Single Prediction")

    col1, col2 = st.columns(2)

    with col1:
        daily_time = st.number_input(
            "Daily Time Spent on Site",
            min_value=0.0,
            value=float(df["Daily Time Spent on Site"].median()),
        )
        age = st.number_input(
            "Age",
            min_value=1,
            max_value=100,
            value=int(df["Age"].median()),
        )
        area_income = st.number_input(
            "Area Income",
            min_value=0.0,
            value=float(df["Area Income"].median()),
        )

    with col2:
        daily_usage = st.number_input(
            "Daily Internet Usage",
            min_value=0.0,
            value=float(df["Daily Internet Usage"].median()),
        )
        male = st.selectbox("Male", options=[0, 1], format_func=lambda x: "Male" if x == 1 else "Female")
        city = st.selectbox("City", options=sorted(df["City"].unique()))
        country = st.selectbox("Country", options=sorted(df["Country"].unique()))

    input_record = {
        "Daily Time Spent on Site": daily_time,
        "Age": age,
        "Area Income": area_income,
        "Daily Internet Usage": daily_usage,
        "Ad Topic Line": "Manual input",
        "City": city,
        "Male": male,
        "Country": country,
        "Timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    if st.button("Predict"):
        input_df = pd.DataFrame([input_record])
        result_df = predict_dataframe(input_df)
        prediction = int(result_df.loc[0, "predicted_clicked_on_ad"])

        if prediction == 1:
            st.success("Prediction: The user is likely to click on the ad.")
        else:
            st.info("Prediction: The user is not likely to click on the ad.")

        if "predicted_probability_clicked" in result_df.columns:
            probability = float(result_df.loc[0, "predicted_probability_clicked"])
            st.metric("Probability of Click", f"{probability:.2%}")

    st.divider()

    st.subheader("Batch Prediction")
    uploaded_file = st.file_uploader("Upload a CSV file with the same raw feature columns", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write("Preview of uploaded data:")
        st.dataframe(batch_df.head())

        if st.button("Run Batch Prediction"):
            predictions_df = predict_dataframe(batch_df)
            st.write("Prediction Results:")
            st.dataframe(predictions_df.head())

            csv_bytes = predictions_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Predictions CSV",
                data=csv_bytes,
                file_name="batch_predictions.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
