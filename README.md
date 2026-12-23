
# Stock Price Prediction Using Machine Learning

A machine learning project that uses Linear Regression to predict the next trading session's closing price based on historical stock market data.

## Features

- Historical stock market data collection
- Data preprocessing
- Lag-based feature engineering
- Linear Regression model
- Chronological training and testing
- MAE, RMSE and R² evaluation
- Actual vs predicted price visualization
- CSV export of prediction results

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Yahoo Finance API (yfinance)

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/StockPricePrediction.git
cd StockPricePrediction

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

## Run the Project

For Apple:

```bash
python stock_prediction.py --ticker AAPL
```

For Tesla:

```bash
python stock_prediction.py --ticker TSLA
```

For Microsoft:

```bash
python stock_prediction.py --ticker MSFT
```

## Model Evaluation

The project evaluates its predictions using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

## Output

- stock_prediction_graph.png
- prediction_results.csv

## Disclaimer

This is an educational machine learning project. Predictions are experimental estimates, not reliable trading signals or financial advice.

## Author

Baby Afsheen
