# Crop Yield Prediction Using Linear Regression

## Project Overview

Crop Yield Prediction is a Machine Learning project that uses Linear Regression to estimate agricultural crop yield based on factors such as rainfall, temperature, pesticide usage, year, country, and crop type.

The project analyzes historical agricultural data and builds regression models to understand the relationship between these factors and crop production.

## Objectives

- Analyze agricultural data using Python.
- Understand the relationship between environmental factors and crop yield.
- Apply Simple Linear Regression and Multiple Linear Regression.
- Evaluate model performance using regression metrics.
- Predict crop yield using new input values.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Dataset Information

The project uses a real agricultural dataset containing information about crop production and environmental conditions.

**Dataset features:**

| Feature | Description |
|---|---|
| `area` | Country or geographical area |
| `year` | Year of observation |
| `average_rain_fall_mm_per_year` | Average annual rainfall |
| `pesticides_tonnes` | Pesticides used in tonnes |
| `avg_temp` | Average temperature |
| `item` | Crop type |
| `value_hg_ha` | Crop yield in hectograms per hectare (target variable) |

## Project Workflow

1. Import the required Python libraries.
2. Load and understand the dataset.
3. Perform data cleaning and preprocessing.
4. Conduct Exploratory Data Analysis (EDA).
5. Visualize relationships using graphs and a correlation heatmap.
6. Implement Simple Linear Regression.
7. Implement Multiple Linear Regression.
8. Evaluate models using MAE, MSE, RMSE, and R² score.
9. Perform residual analysis.
10. Apply the Normal Equation method.
11. Predict crop yield using new input values.

## Model Evaluation

The models are evaluated using the following metrics:

- **MAE (Mean Absolute Error):** Measures the average absolute prediction error.
- **MSE (Mean Squared Error):** Measures the average squared prediction error.
- **RMSE (Root Mean Squared Error):** Measures prediction error in the target variable's unit.
- **R² Score:** Measures how well the model explains variations in crop yield.

### Results

The following are the recorded results from the project:

| Model | R² Score |
|---|---:|
| Simple Linear Regression | 0.0119 |
| Multiple Linear Regression | 0.6231 |

*Note: Verify that the models use the same train-test split and preprocessing before treating these scores as a direct comparison.*

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Crop-Yield-Prediction-Linear-Regression.git
```

### 2. Open the Project Folder

```bash
cd Crop-Yield-Prediction-Linear-Regression
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run Jupyter Notebook

```bash
jupyter notebook
```

Open `Crop_Yield_Regression.ipynb` and run the notebook cells.

## Project Structure

```text
Crop-Yield-Prediction-Linear-Regression/
│
├── Crop_Yield_Regression.ipynb
├── Crop_Yield_Data.csv
├── README.md
└── requirements.txt
```

## Future Improvements

- Experiment with additional machine learning algorithms.
- Improve prediction accuracy through feature engineering.
- Include more agricultural and environmental factors.
- Develop a simple web application for crop yield prediction.

## Conclusion

This project demonstrates how Linear Regression can be applied to agricultural data to estimate crop yield. It provides practical experience in data preprocessing, data visualization, regression modelling, model evaluation, and prediction using Python.

---

**Developed as an academic project in Regression and Correlation Analysis (RCA).**
---

## GitHub Submission

Submitted to: [@complexiota](https://github.com/complexiota)

## Author

**Student Name:** Pradip Rajput

**Roll Number:** AD3301

**Course:** Artificial Intelligence and Data Science

**Activity:** Activity 1 – Regression Algorithms
