# CarValue AI

## Used Car Price Prediction Using Machine Learning

An MSc Data Science project developed to estimate used
car prices using advanced feature engineering, optimized
ensemble learning and explainable artificial intelligence.

## Key Features

- Interactive Streamlit application
- Automated vehicle specification retrieval
- Four-model optimized ensemble
- Used car price prediction
- Empirically calibrated prediction intervals
- Explainable AI and model performance visualization

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- CatBoost
- XGBoost
- LightGBM
- Matplotlib
- Seaborn
- Plotly
- Streamlit
- Git and GitHub
- Docker

## Dataset

| Dataset Description | Records |
|---|---:|
| Original dataset | 8,128 |
| Duplicate records removed | 1,202 |
| Cleaned dataset | 6,926 |
| Training dataset | 5,540 |
| Independent test dataset | 1,386 |

The dataset is derived from Vehicle Dataset from CarDekho,
published by Nehal Birla and contributors on Kaggle.

Source:
https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho

The project uses the Car details v3.csv dataset.

## Machine Learning Algorithms

The research evaluated multiple machine learning algorithms,
including Ridge Regression, Random Forest, Gradient Boosting,
XGBoost, LightGBM and CatBoost.

### Final Ensemble Model

| Model | Weight |
|---|---:|
| Ridge Regression | 25% |
| Gradient Boosting - Log Target | 25% |
| Gradient Boosting - Raw Target | 25% |
| Native CatBoost | 25% |

The final prediction is calculated using an equal-weight
average of the four optimized machine learning models.

## Research Methodology

1. Data cleaning and preprocessing
2. Vehicle-specific feature engineering
3. Baseline model development
4. Hyperparameter optimization
5. Nested cross-validation
6. Ensemble learning experiments
7. Grouped generalization evaluation
8. Independent test evaluation
9. Explainable AI
10. Prediction uncertainty calibration
11. Streamlit application development

## Final Independent Test Results

| Evaluation Metric | Result |
|---|---:|
| R² Score | 0.9420 |
| Mean Absolute Error | INR 63,854 |
| Root Mean Squared Error | INR 112,767 |
| Mean Absolute Percentage Error | 15.23% |
| Predictions Within 20% Error | 74.17% |
| MAE Reduction Against Baseline | 75.40% |

## Research Contributions

- Physics-based vehicle feature engineering
- Optimized heterogeneous ensemble learning
- Grouped vehicle-family robustness evaluation
- Grouped Shapley value and permutation importance analysis
- Price-segment based uncertainty calibration
- User-friendly vehicle valuation application

## Application

The Streamlit application contains three sections:

1. Predict Price
2. Model Performance
3. About Project

The application supports historical catalogue vehicles,
automatic vehicle specification retrieval and real-time
predictions using saved machine learning models.

## Project Structure

    CarValue-AI/
    |-- carvalue_app.py
    |-- src/
    |-- data/
    |-- models/
    |-- reports/
    |-- requirements-model.txt
    |-- requirements-dashboard.txt
    |-- Dockerfile
    |-- README.md

## Limitations

The model is trained on historical vehicle prices using
a 2020 reference year. Predictions are not verified
present-day market quotations.

Prediction intervals are empirically calibrated and
do not provide formal coverage guarantees.

## Data Attribution and Licensing

The processed training catalogue is derived from the
CarDekho vehicle dataset published on Kaggle.

The adapted database is available under the Open Database
License (ODbL) v1.0:

https://opendatacommons.org/licenses/odbl/1.0/

Individual database contents are subject to the Database
Contents License:

https://opendatacommons.org/licenses/dbcl/1.0/

These data licenses are separate from the project's
original source code. No open-source software license
has been granted for the original project code.

## Author

Tushar Kashigaon

MSc Data Science

GitHub: https://github.com/k-tushar2530