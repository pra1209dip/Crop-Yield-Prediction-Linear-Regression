import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(
    page_title="Crop Yield Prediction",
    page_icon="🌾",
    layout="wide"
)

st.title("🌾 Crop Yield Prediction")
st.caption("A machine learning application using Multiple Linear Regression")

DATA_PATH = "Crop_Yield_Data.csv"

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data = data.drop_duplicates()
    return data

@st.cache_resource
def train_models(data):
    numeric_features = [
        "year",
        "average_rain_fall_mm_per_year",
        "pesticides_tonnes",
        "avg_temp"
    ]
    categorical_features = ["area", "item"]
    features = numeric_features + categorical_features
    target = "value_hg_ha"

    X = data[features]
    y = data[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numeric_transformer = SimpleImputer(strategy="median")
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    evaluation_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])
    evaluation_model.fit(X_train, y_train)
    test_predictions = evaluation_model.predict(X_test)

    metrics = {
        "MAE": mean_absolute_error(y_test, test_predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, test_predictions)),
        "R2": r2_score(y_test, test_predictions)
    }

    production_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])
    production_model.fit(X, y)

    return production_model, metrics, y_test, test_predictions

try:
    df = load_data()
except Exception as error:
    st.error(f"Could not load {DATA_PATH}. Make sure it is in the same folder as app.py.")
    st.exception(error)
    st.stop()

required_columns = {
    "area", "year", "average_rain_fall_mm_per_year",
    "pesticides_tonnes", "avg_temp", "item", "value_hg_ha"
}
missing_columns = required_columns - set(df.columns)
if missing_columns:
    st.error(f"Dataset is missing required columns: {', '.join(sorted(missing_columns))}")
    st.stop()

model, metrics, y_test, predictions = train_models(df)

tab_predict, tab_insights, tab_about = st.tabs(
    ["🌱 Predict Yield", "📊 Data Insights", "ℹ️ About"]
)

with tab_predict:
    st.subheader("Enter agricultural conditions")
    st.write("Choose a country and crop, then enter the environmental and farming details.")

    left, right = st.columns(2)
    with left:
        country = st.selectbox("Country / Area", sorted(df["area"].dropna().unique()))
        crop = st.selectbox("Crop", sorted(df["item"].dropna().unique()))
        year = st.number_input(
            "Year",
            min_value=int(df["year"].min()),
            max_value=int(df["year"].max()),
            value=int(df["year"].max()),
            step=1
        )
    with right:
        rainfall_min = float(df["average_rain_fall_mm_per_year"].min())
        rainfall_max = float(df["average_rain_fall_mm_per_year"].max())
        rainfall = st.number_input(
            "Average annual rainfall (mm)",
            min_value=rainfall_min,
            max_value=rainfall_max,
            value=float(df["average_rain_fall_mm_per_year"].median())
        )
        pesticide_min = float(df["pesticides_tonnes"].min())
        pesticide_max = float(df["pesticides_tonnes"].max())
        pesticides = st.number_input(
            "Pesticides (tonnes)",
            min_value=pesticide_min,
            max_value=pesticide_max,
            value=float(df["pesticides_tonnes"].median())
        )
        temp_min = float(df["avg_temp"].min())
        temp_max = float(df["avg_temp"].max())
        temperature = st.number_input(
            "Average temperature (°C)",
            min_value=temp_min,
            max_value=temp_max,
            value=float(df["avg_temp"].median())
        )

    if st.button("Predict Crop Yield", type="primary", use_container_width=True):
        input_data = pd.DataFrame([{
            "year": year,
            "average_rain_fall_mm_per_year": rainfall,
            "pesticides_tonnes": pesticides,
            "avg_temp": temperature,
            "area": country,
            "item": crop
        }])
        predicted_yield = float(model.predict(input_data)[0])
        st.success("Prediction completed")
        st.metric("Predicted crop yield", f"{predicted_yield:,.2f} hg/ha")
        st.caption(
            "This is a model estimate based on historical records, not a guaranteed "
            "real-world harvest result."
        )

with tab_insights:
    st.subheader("Dataset overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Records", f"{len(df):,}")
    c2.metric("Countries / Areas", f"{df['area'].nunique():,}")
    c3.metric("Crop types", f"{df['item'].nunique():,}")

    st.subheader("Model performance")
    m1, m2, m3 = st.columns(3)
    m1.metric("R² Score", f"{metrics['R2']:.4f}")
    m2.metric("MAE", f"{metrics['MAE']:,.2f}")
    m3.metric("RMSE", f"{metrics['RMSE']:,.2f}")
    st.caption("Metrics are calculated on a held-out 20% test set (random_state=42).")

    st.subheader("Top 10 crops by number of records")
    crop_counts = df["item"].value_counts().head(10)
    st.bar_chart(crop_counts)

    st.subheader("Rainfall vs crop yield")
    st.scatter_chart(
        df,
        x="average_rain_fall_mm_per_year",
        y="value_hg_ha",
        color="item"
    )

    st.subheader("Temperature vs crop yield")
    st.scatter_chart(df, x="avg_temp", y="value_hg_ha", color="item")

with tab_about:
    st.subheader("Project details")
    st.write(
        "This project explores crop-yield prediction with Simple Linear Regression, "
        "Multiple Linear Regression and the Normal Equation in the accompanying notebook. "
        "This Streamlit app uses a Multiple Linear Regression pipeline."
    )
    st.write("**Input features:** year, annual rainfall, pesticides, average temperature, country/area and crop.")
    st.write("**Target:** crop yield (`value_hg_ha`, hectograms per hectare).")
    st.write("**Dataset:** historical records from 1990 to 2013.")
    st.info(
        "Predictions outside the historical patterns represented in the dataset may be less reliable."
    )
