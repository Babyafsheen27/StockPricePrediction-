
import argparse
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt


class LinearRegressionModel:
    """Linear Regression implemented using NumPy."""

    def __init__(self):
        self.weights = None
        self.bias = 0
        self.mean = None
        self.std = None

    def fit(self, X, y):
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std == 0] = 1

        X_scaled = (X - self.mean) / self.std
        X_bias = np.column_stack((np.ones(len(X_scaled)), X_scaled))

        coefficients = np.linalg.lstsq(X_bias, y, rcond=None)[0]

        self.bias = coefficients[0]
        self.weights = coefficients[1:]

    def predict(self, X):
        X_scaled = (X - self.mean) / self.std
        return X_scaled @ self.weights + self.bias


def download_data(ticker):
    print(f"Downloading historical data for {ticker}...")

    data = yf.download(
        ticker,
        period="5y",
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError("No stock data found. Check ticker or internet.")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data[["Close", "High", "Low", "Volume"]].copy()
    data = data.apply(pd.to_numeric, errors="coerce")
    data.dropna(inplace=True)

    return data


def prepare_features(data):
    df = data.copy()

    for lag in range(1, 6):
        df[f"Close_Lag_{lag}"] = df["Close"].shift(lag)

    df["Average_5_Days"] = df["Close"].shift(1).rolling(5).mean()
    df["Price_Range"] = df["High"] - df["Low"]
    df["Target"] = df["Close"].shift(-1)

    df.dropna(inplace=True)

    features = [
        "Close_Lag_1",
        "Close_Lag_2",
        "Close_Lag_3",
        "Close_Lag_4",
        "Close_Lag_5",
        "Average_5_Days",
        "Price_Range",
        "Volume"
    ]

    return df[features].to_numpy(), df["Target"].to_numpy(), features


def evaluate(actual, predicted):
    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    total_variation = np.sum((actual - np.mean(actual)) ** 2)

    r2 = (
        1 - np.sum(errors ** 2) / total_variation
        if total_variation > 0 else float("nan")
    )

    return mae, rmse, r2


def main(ticker):
    data = download_data(ticker)

    X, y, features = prepare_features(data)

    split = int(len(X) * 0.8)

    if split < 2 or len(X) - split < 2:
        raise ValueError("Insufficient historical data.")

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = LinearRegressionModel()

    print("\nTraining Linear Regression model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae, rmse, r2 = evaluate(y_test, predictions)

    print("\n========== MODEL RESULTS ==========")
    print("Stock:", ticker)
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2 Score: {r2:.4f}")

    # Prepare next-session prediction
    latest = data.iloc[-1]

    next_features = np.array([[
        data["Close"].iloc[-i] for i in range(1, 6)
    ] + [
        data["Close"].tail(5).mean(),
        latest["High"] - latest["Low"],
        latest["Volume"]
    ]])

    next_prediction = model.predict(next_features)[0]

    print("\n========== NEXT SESSION ESTIMATE ==========")
    print(f"Latest Close: {latest['Close']:.2f}")
    print(f"Predicted Close: {next_prediction:.2f}")

    # Export results
    results = pd.DataFrame({
        "Actual Price": y_test,
        "Predicted Price": predictions
    })

    results.to_csv("prediction_results.csv", index=False)

    # Plot graph
    plt.figure(figsize=(12, 6))

    test_dates = data.index[-len(y_test)-1:-1]

    plt.plot(test_dates, y_test, label="Actual Price")
    plt.plot(test_dates, predictions, label="Predicted Price")

    plt.title(f"{ticker} Stock Price Prediction")
    plt.xlabel("Date")
    plt.ylabel("Adjusted Closing Price")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig("stock_prediction_graph.png", dpi=150)
    plt.show()

    print("\nGraph saved successfully!")
    print("Results saved successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--ticker", default="AAPL")

    args = parser.parse_args()

    try:
        main(args.ticker.upper())
    except Exception as error:
        print("Error:", error)
