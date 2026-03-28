# natural_gas_predictor.py
# Predicts natural gas futures prices using Random Forest and SVR
# Data source: Yahoo Finance (NG=F ticker)

import os
import warnings
from datetime import timedelta

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import yfinance as yf  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVR  # noqa: E402

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FORECAST_DAYS = 5  # how many trading days ahead to predict


def download_data(ticker="NG=F", start="2010-01-01"):
    """Pull historical natural gas futures data from Yahoo Finance."""
    print(f"Downloading {ticker} data from {start}...")
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)

    # yfinance sometimes gives multi-level columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    print(f"  Got {len(df)} trading days")
    return df


def create_features(df):
    """Build technical indicator features from the raw price/volume data."""
    data = df.copy()

    # simple returns over different windows
    data["Return_1d"] = data["Close"].pct_change(1)
    data["Return_5d"] = data["Close"].pct_change(5)
    data["Return_21d"] = data["Close"].pct_change(21)

    # moving averages + how far price is from each one
    for w in [5, 10, 21, 50]:
        data[f"SMA_{w}"] = data["Close"].rolling(w).mean()
        data[f"Close_to_SMA_{w}"] = data["Close"] / data[f"SMA_{w}"]

    # EMA for MACD calculation
    data["EMA_12"] = data["Close"].ewm(span=12, adjust=False).mean()
    data["EMA_26"] = data["Close"].ewm(span=26, adjust=False).mean()
    data["MACD"] = data["EMA_12"] - data["EMA_26"]
    data["MACD_Signal"] = data["MACD"].ewm(span=9, adjust=False).mean()

    # volatility
    data["Volatility_21d"] = data["Return_1d"].rolling(21).std()

    # bollinger bands
    bb_std = data["Close"].rolling(21).std()
    data["BB_Upper"] = data["SMA_21"] + 2 * bb_std
    data["BB_Lower"] = data["SMA_21"] - 2 * bb_std
    data["BB_Width"] = (data["BB_Upper"] - data["BB_Lower"]) / data["SMA_21"]

    # RSI (14-day)
    delta = data["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    data["RSI_14"] = 100 - (100 / (1 + rs))

    # volume compared to recent average
    data["Volume_SMA_21"] = data["Volume"].rolling(21).mean()
    data["Volume_Ratio"] = data["Volume"] / data["Volume_SMA_21"]

    # daily high-low range as pct of close
    data["HL_Range"] = (data["High"] - data["Low"]) / data["Close"]

    # seasonality - natural gas is very seasonal
    data["Month"] = data.index.month

    # previous closing prices
    for lag in [1, 2, 3, 5]:
        data[f"Close_Lag_{lag}"] = data["Close"].shift(lag)

    return data


def build_dataset(df, horizon=FORECAST_DAYS):
    """Set up feature matrix X and target y (future price)."""
    data = create_features(df)
    data["Target"] = data["Close"].shift(-horizon)
    data = data.dropna()

    drop_cols = ["Open", "High", "Low", "Close", "Volume", "Target"]
    feature_cols = [c for c in data.columns if c not in drop_cols]

    X = data[feature_cols]
    y = data["Target"]
    return X, y, data.index, feature_cols


def train_models(X, y, dates):
    """Train both models and evaluate on the last time-series fold."""
    print("\nTraining models...")

    # split data chronologically so we dont leak future info
    tscv = TimeSeriesSplit(n_splits=5)
    folds = list(tscv.split(X))
    train_idx, test_idx = folds[-1]

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    dates_test = dates[test_idx]

    # SVR needs scaled features, RF doesnt care
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # random forest
    rf = RandomForestRegressor(
        n_estimators=300, max_depth=15,
        min_samples_split=5, min_samples_leaf=2,
        random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)

    # support vector regression
    svr = SVR(kernel="rbf", C=100, gamma="scale", epsilon=0.1)
    svr.fit(X_train_scaled, y_train)
    svr_preds = svr.predict(X_test_scaled)

    # print metrics for both
    results = {}
    for name, preds in [("Random Forest", rf_preds), ("SVR", svr_preds)]:
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        results[name] = {
            "MAE": mae, "RMSE": rmse,
            "R2": r2, "Predictions": preds
        }
        print(f"  {name}: MAE=${mae:.4f}, "
              f"RMSE=${rmse:.4f}, R2={r2:.4f}")

    return rf, svr, scaler, X_test, y_test, dates_test, results


def make_prediction(df, rf, svr, scaler):
    """Use trained models to predict the next FORECAST_DAYS closing price."""
    data = create_features(df).dropna()
    drop_cols = ["Open", "High", "Low", "Close", "Volume"]
    feat_cols = [c for c in data.columns if c not in drop_cols]

    latest = data[feat_cols].iloc[[-1]]
    rf_pred = rf.predict(latest)[0]
    svr_pred = svr.predict(scaler.transform(latest))[0]

    last_close = float(data["Close"].iloc[-1])
    last_date = data.index[-1]
    approx_target = last_date + timedelta(
        days=int(FORECAST_DAYS * 1.5)
    )

    print(f"\n{'='*50}")
    print(f"  Last price ({last_date.date()}): ${last_close:.2f}")
    print(f"  Predicting {FORECAST_DAYS} trading days "
          f"out (~{approx_target.date()})")
    print(f"  Random Forest: ${rf_pred:.2f}")
    print(f"  SVR:           ${svr_pred:.2f}")
    print(f"  Average:       ${(rf_pred + svr_pred)/2:.2f}")
    print(f"{'='*50}\n")

    return rf_pred, svr_pred, last_close, last_date


# -- plotting functions --

def plot_history(df):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df.index, df["Close"], linewidth=0.8)
    ax.set_title("Natural Gas Futures - Price History")
    ax.set_ylabel("Price (USD)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/1_price_history.png", dpi=150)
    plt.close(fig)


def plot_predictions(dates_test, y_test, results):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5), sharey=True)

    for ax, name in [(ax1, "Random Forest"), (ax2, "SVR")]:
        ax.plot(dates_test, y_test.values,
                label="Actual", color="black", linewidth=1)
        color = "green" if name == "Random Forest" else "red"
        ax.plot(dates_test, results[name]["Predictions"],
                label=name, color=color, linewidth=0.9, alpha=0.8)
        ax.set_title(f"{name} vs Actual")
        ax.set_ylabel("Price (USD)")
        ax.legend()
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)

    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/2_predictions_vs_actual.png", dpi=150)
    plt.close(fig)


def plot_importance(model, feature_cols, n=15):
    importance = pd.Series(model.feature_importances_, index=feature_cols)
    top = importance.nlargest(n)

    fig, ax = plt.subplots(figsize=(9, 5))
    top.plot.barh(ax=ax)
    ax.set_title(f"Top {n} Features (Random Forest)")
    ax.set_xlabel("Importance")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/3_feature_importance.png", dpi=150)
    plt.close(fig)


def plot_residuals(y_test, results):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    for ax, name in [(ax1, "Random Forest"), (ax2, "SVR")]:
        resid = y_test.values - results[name]["Predictions"]
        color = "green" if name == "Random Forest" else "red"
        ax.hist(resid, bins=35, edgecolor="white", color=color, alpha=0.75)
        ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
        ax.set_title(f"{name} Residuals")
        ax.set_xlabel("Error (Actual - Predicted)")

    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/4_residuals.png", dpi=150)
    plt.close(fig)


def plot_scatter(y_test, results):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for ax, name in [(ax1, "Random Forest"), (ax2, "SVR")]:
        preds = results[name]["Predictions"]
        color = "green" if name == "Random Forest" else "red"
        ax.scatter(y_test.values, preds, alpha=0.3, s=10, color=color)
        lo = min(y_test.min(), preds.min())
        hi = max(y_test.max(), preds.max())
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=0.8)
        ax.set_title(f"{name}")
        ax.set_xlabel("Actual Price")
        ax.set_ylabel("Predicted Price")

    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/5_scatter.png", dpi=150)
    plt.close(fig)


def plot_comparison(results):
    metrics = ["MAE", "RMSE", "R2"]
    models = list(results.keys())
    x = np.arange(len(metrics))

    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.3
    for i, name in enumerate(models):
        vals = [results[name][m] for m in metrics]
        color = "green" if i == 0 else "red"
        bars = ax.bar(x + i*w, vals, w, label=name, color=color, alpha=0.8)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x + w/2)
    ax.set_xticklabels(metrics)
    ax.set_title("Model Comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/6_model_comparison.png", dpi=150)
    plt.close(fig)


def main():
    print("Natural Gas Price Predictor")
    print("-" * 40)

    df = download_data()

    X, y, dates, feat_cols = build_dataset(df)
    print(f"  {X.shape[0]} samples, {X.shape[1]} features\n")

    rf, svr, scaler, X_test, y_test, dates_test, results = (
        train_models(X, y, dates)
    )

    make_prediction(df, rf, svr, scaler)

    # save all the plots
    print("Saving plots...")
    plot_history(df)
    plot_predictions(dates_test, y_test, results)
    plot_importance(rf, feat_cols)
    plot_residuals(y_test, results)
    plot_scatter(y_test, results)
    plot_comparison(results)
    print(f"Done - check the {OUTPUT_DIR}/ folder")


if __name__ == "__main__":
    main()
