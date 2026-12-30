# Crop Yield Prediction — Streamlit App

Interactive web application for predicting crop yield using Multiple Linear Regression.

## Features
- Predict crop yield using year, rainfall, pesticide usage, temperature, country/area and crop.
- Dataset overview and exploratory visualizations.
- Test-set model metrics: R², MAE and RMSE.
- Scikit-learn preprocessing pipeline with imputation and one-hot encoding.

## Run locally

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app expects `Crop_Yield_Data.csv` in the same folder as `app.py`.

## Deploy on Streamlit Community Cloud
1. Push `app.py`, `requirements.txt`, and `Crop_Yield_Data.csv` to a GitHub repository.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app** and select the repository, branch, and `app.py` as the main file.
4. Deploy. Streamlit will install packages from `requirements.txt`.

## Dataset and model notes
The uploaded dataset was supplied with an `.xls` filename, but its contents are comma-separated text. It has been saved here with the correct `.csv` extension.

The dataset contains 25,932 records and these columns:
`area`, `year`, `average_rain_fall_mm_per_year`, `pesticides_tonnes`, `avg_temp`, `item`, `value_hg_ha`.

The app evaluates on a held-out 20% split using `random_state=42`, then trains a production model on the full dataset for user predictions. Predictions are estimates, not guaranteed agricultural outcomes.
