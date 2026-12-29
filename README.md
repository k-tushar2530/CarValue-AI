# 🚘 CarValue AI

### Used Car Price Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Ensemble-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-red)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## Project Overview

CarValue AI is an MSc Data Science project developed to estimate
used car prices using advanced feature engineering, optimized
ensemble learning and explainable artificial intelligence.

The system combines four optimized machine learning models to
generate vehicle price estimates and empirically calibrated
prediction intervals through an interactive Streamlit application.

## Key Features

- Interactive Streamlit application
- Automated vehicle specification retrieval
- Four-model optimized ensemble
- Real-time used car price prediction
- Prediction uncertainty estimation
- Explainable artificial intelligence
- Interactive model performance visualization
- Independent model evaluation

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python 3.12 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, CatBoost, XGBoost, LightGBM |
| Visualization | Matplotlib, Seaborn, Plotly |
| Frontend | Streamlit |
| Version Control | Git, GitHub |
| Packaging | Docker |

## Dataset

| Dataset Description | Records |
|---|---:|
| Original dataset | 8,128 |
| Duplicate records removed | 1,202 |
| Cleaned dataset | 6,926 |
| Training dataset | 5,540 |
| Independent test dataset | 1,386 |

The dataset is derived from the Vehicle Dataset from CarDekho,
published by Nehal Birla and contributors on Kaggle.

**Dataset:** Car details v3.csv

**Source:** [CarDekho Vehicle Dataset](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)

## Machine Learning Algorithms

The research evaluated traditional and advanced machine
learning algorithms, including:

- Linear Regression
- Ridge Regression
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM
- CatBoost

### Final Ensemble Model

| Model | Weight |
|---|---:|
| Ridge Regression | 25% |
| Gradient Boosting - Log Target | 25% |
| Gradient Boosting - Raw Target | 25% |
| Native CatBoost | 25% |

The final prediction is calculated using an equal-weight
average of four optimized machine learning models.

## System Architecture

```mermaid
flowchart TD
    A[Vehicle Dataset] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Model Training and Optimization]
    D --> E[Ridge Regression]
    D --> F[Gradient Boosting Log]
    D --> G[Gradient Boosting Raw]
    D --> H[CatBoost]
    E --> I[Equal Weight Ensemble]
    F --> I
    G --> I
    H --> I
    I --> J[Predicted Vehicle Price]
    J --> K[Prediction Uncertainty]
    J --> L[Streamlit Application]
    K --> L
```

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

### Independent Model Comparison

| Model | MAE (INR) |
|---|---:|
| Proposed Four-Model Ensemble | **63,854** |
| Three-Model Ensemble | 64,020 |
| Two-Model Ensemble | 65,460 |
| Gradient Boosting - Log | 67,300 |
| Native CatBoost | 67,326 |
| Gradient Boosting - Raw | 68,302 |
| Ridge Regression | 70,606 |
| Median Baseline | 259,547 |

The proposed ensemble achieved the lowest MAE among the
evaluated independent test candidates.

## Research Contributions

- Physics-based vehicle feature engineering
- Optimized heterogeneous ensemble learning
- Grouped vehicle-family robustness evaluation
- Grouped Shapley value and permutation importance analysis
- Price-segment based uncertainty calibration
- User-friendly vehicle valuation application

## Application

The Streamlit application contains three sections:

### 1. Predict Price

Users select vehicle specifications and receive estimated
prices from the trained ensemble, together with estimated
lower and upper price ranges.

### 2. Model Performance

Displays independent evaluation metrics and model
comparison charts.

### 3. About Project

Explains the dataset, methodology, algorithms and
research contributions.

## Project Structure

```text
CarValue-AI/
|
|-- carvalue_app.py
|-- src/
|-- data/
|   |-- processed/
|       |-- DATA_LICENSE.md
|
|-- models/
|   |-- final_ensemble/
|
|-- reports/
|-- requirements-model.txt
|-- requirements-dashboard.txt
|-- Dockerfile
|-- README.md
|-- LICENSE
|-- .gitignore
|-- .gitattributes
```

## Running Locally on Windows

Clone the repository:

```powershell
git clone https://github.com/k-tushar2530/CarValue-AI.git
cd CarValue-AI
```

Use Python 3.12.10 to maintain compatibility with the
serialized machine learning models.

Create the machine learning environment:

```powershell
python -m venv .venv-model

.\.venv-model\Scripts\python.exe -m pip install -r requirements-model.txt
```

Create the dashboard environment:

```powershell
python -m venv .venv-dashboard

.\.venv-dashboard\Scripts\python.exe -m pip install -r requirements-dashboard.txt
```

Configure the prediction engine:

```powershell
$env:CARVALUE_MODEL_PYTHON = (Resolve-Path .\.venv-model\Scripts\python.exe).Path
```

Launch the application:

```powershell
.\.venv-dashboard\Scripts\python.exe -m streamlit run carvalue_app.py --theme.base light
```

Open the following address in your browser:

http://localhost:8501

The provided Dockerfile is intended for optional containerized
deployment. Cloud hosting is not required.

A fresh installation depends on the availability of the pinned
package versions for the chosen operating system.

## Limitations

- The model was trained on historical vehicle prices using
  a 2020 reference year.
- Predictions are not verified present-day market quotations.
- Unfamiliar vehicle families may have larger prediction errors.
- Prediction intervals are empirically calibrated and do not
  provide formal coverage guarantees.
- Vehicle condition and accident history are not explicitly
  included in the prediction system.

## Data Attribution and Licensing

The processed training catalogue is derived from the
CarDekho vehicle dataset published on Kaggle by Nehal Birla
and contributors.

The adapted database is available under the
[Open Database License (ODbL) v1.0](https://opendatacommons.org/licenses/odbl/1.0/).

Individual database contents are subject to the
[Database Contents License](https://opendatacommons.org/licenses/dbcl/1.0/).

See [DATA_LICENSE.md](data/processed/DATA_LICENSE.md)
for additional details.

## Software License

The original project source code is licensed under the
[MIT License](LICENSE).

The MIT License does not extend to the dataset, third-party
materials, trained model artifacts or research reports.
Applicable third-party and database license terms remain
in effect.

## Author

**Tushar Kashigaon**

MSc Data Science

**GitHub:** [k-tushar2530](https://github.com/k-tushar2530)

---

Developed as an academic research and machine learning
portfolio project.