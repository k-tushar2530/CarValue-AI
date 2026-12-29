# CarValue AI

MSc Data Science project for used car price prediction.

## Features

- Interactive Streamlit application.
- Four-model machine learning ensemble.
- Vehicle catalogue based price estimation.
- Empirically calibrated prediction intervals.
- Independent model performance visualization.

## Ensemble models

- Ridge Regression
- Gradient Boosting (Log Target)
- Gradient Boosting (Raw Target)
- Native CatBoost

Each model contributes 25% to the final estimate.

## Independent test results

| Metric | Result |
|---|---:|
| Test records | 1,386 |
| MAE | INR 63,854 |
| RMSE | INR 112,767 |
| R2 | 0.9420 |
| MAPE | 15.23% |
| Error reduction versus baseline | 75.40% |

## Deployment

The application uses Docker with separate dashboard
and machine learning Python environments.

## Limitations

This research prototype uses historical vehicle prices
and a 2020 reference year. Predictions are not verified
current-market valuations.

Prediction intervals are empirically calibrated and
do not have a formal coverage guarantee.
