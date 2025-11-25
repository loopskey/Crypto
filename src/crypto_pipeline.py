"""
Crypto price prediction pipeline including data download, technical indicators,
trend classification, support/resistance detection, Fibonacci targets, and
machine-learning based forecasting.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
import ta

try:  # Optional dependency; LSTM demo skipped if TensorFlow is unavailable.
    from tensorflow import keras
except Exception:  # pragma: no cover - environment-specific
    keras = None


@dataclasses.dataclass
class TrendSnapshot:
    symbol: str
    as_of: pd.Timestamp
    ema20: float
    ema50: float
    adx: float
    trend_label: str

    def to_dict(self) -> dict[str, float | str]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class TargetLevels:
    tp1: float
    tp2: float
    tp3: float
    support: float
    resistance: float

    def to_dict(self) -> dict[str, float]:
        return dataclasses.asdict(self)


def fetch_price_data(symbol: str, start: str | dt.date, end: str | dt.date) -> pd.DataFrame:
    """Download historical OHLCV data for a symbol from Yahoo Finance."""
    data = yf.download(symbol, start=start, end=end)
    if data.empty:
        raise ValueError(f"No data downloaded for {symbol}")
    return data


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute key technical indicators and append them to the DataFrame."""
    df = df.copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]

    df["rsi"] = ta.momentum.RSIIndicator(close).rsi()
    macd = ta.trend.MACD(close)
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["ema20"] = ta.trend.EMAIndicator(close, window=20).ema_indicator()
    df["ema50"] = ta.trend.EMAIndicator(close, window=50).ema_indicator()
    df["ema200"] = ta.trend.EMAIndicator(close, window=200).ema_indicator()
    boll = ta.volatility.BollingerBands(close)
    df["bb_high"] = boll.bollinger_hband()
    df["bb_low"] = boll.bollinger_lband()
    df["momentum"] = ta.momentum.PercentagePriceOscillator(close).ppo()
    df["roc"] = ta.momentum.ROCIndicator(close).roc()
    df["adx"] = ta.trend.ADXIndicator(high, low, close).adx()
    df["atr"] = ta.volatility.AverageTrueRange(high, low, close).average_true_range()
    return df


def classify_trend(df: pd.DataFrame) -> pd.Series:
    """Label rows as Bullish or Bearish based on EMA crossover and ADX strength."""
    def _label(row: pd.Series) -> str:
        base = "Bullish" if row["ema20"] > row["ema50"] else "Bearish"
        if row.get("adx", 0) and row["adx"] < 25:
            return f"{base} (weak)"
        return base

    return df.apply(_label, axis=1)


def support_resistance(close: Iterable[float], window: int = 10) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
    """Identify swing lows/highs as support and resistance levels."""
    supports: list[tuple[int, float]] = []
    resistances: list[tuple[int, float]] = []
    prices = list(close)
    for i in range(window, len(prices) - window):
        window_slice = prices[i - window : i + window]
        price = prices[i]
        if price == min(window_slice):
            supports.append((i, price))
        if price == max(window_slice):
            resistances.append((i, price))
    return supports, resistances


def fibonacci_targets(close: pd.Series) -> TargetLevels:
    """Generate Fibonacci-based upside targets using the latest swing range."""
    last_low = close.min()
    last_high = close.max()
    expansion = last_high - last_low
    tp1 = last_high + expansion * 0.618
    tp2 = last_high + expansion * 1.0
    tp3 = last_high + expansion * 1.618
    support = last_low
    resistance = last_high
    return TargetLevels(tp1=tp1, tp2=tp2, tp3=tp3, support=support, resistance=resistance)


def prepare_ml_dataset(df: pd.DataFrame, horizon: int = 1) -> tuple[pd.DataFrame, pd.Series]:
    """Create a supervised dataset predicting Close price `horizon` days ahead."""
    features = df[[
        "rsi",
        "macd",
        "macd_signal",
        "ema20",
        "ema50",
        "ema200",
        "bb_high",
        "bb_low",
        "momentum",
        "roc",
        "adx",
        "atr",
        "Volume",
    ]].copy()
    target = df["Close"].shift(-horizon)
    full = pd.concat([features, target.rename("target")], axis=1).dropna()
    X = full.drop(columns=["target"])
    y = full["target"]
    return X, y


def train_random_forest(X: pd.DataFrame, y: pd.Series) -> RandomForestRegressor:
    model = RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1)
    model.fit(X, y)
    return model


def evaluate_regression(model: RandomForestRegressor, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    preds = model.predict(X_test)
    return {
        "mae": mean_absolute_error(y_test, preds),
        "rmse": mean_squared_error(y_test, preds, squared=False),
    }


def forecast_next(model: RandomForestRegressor, latest_features: pd.DataFrame, horizon: int = 1) -> list[float]:
    """Iteratively forecast multiple days by feeding predictions back into features."""
    preds: list[float] = []
    current_features = latest_features.copy()
    for _ in range(horizon):
        next_price = float(model.predict(current_features)[0])
        preds.append(next_price)
        current_features = current_features.copy()
        current_features["Close"] = next_price
    return preds


def lstm_demo(close: pd.Series, window: int = 60, epochs: int = 5) -> keras.Model | None:
    """Minimal LSTM example to predict next-day price. Returns None if TF missing."""
    if keras is None:
        print("TensorFlow not installed; skipping LSTM demo.")
        return None
    values = close.values.reshape(-1, 1)
    X_list, y_list = [], []
    for i in range(window, len(values)):
        X_list.append(values[i - window : i])
        y_list.append(values[i])
    X_arr = np.array(X_list)
    y_arr = np.array(y_list)

    model = keras.Sequential([
        keras.layers.Input(shape=(window, 1)),
        keras.layers.LSTM(64, return_sequences=True),
        keras.layers.LSTM(32),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X_arr, y_arr, epochs=epochs, batch_size=32, verbose=0)
    return model


def run_pipeline(symbol: str = "BTC-USD", start: str = "2020-01-01", end: str | None = None, horizon: int = 7) -> None:
    end = end or dt.date.today().isoformat()
    print(f"Downloading {symbol} from {start} to {end}...")
    raw = fetch_price_data(symbol, start, end)

    print("Adding indicators...")
    feats = add_indicators(raw)
    feats["trend"] = classify_trend(feats)

    latest = feats.dropna().iloc[-1]
    snapshot = TrendSnapshot(
        symbol=symbol,
        as_of=latest.name,
        ema20=float(latest["ema20"]),
        ema50=float(latest["ema50"]),
        adx=float(latest["adx"]),
        trend_label=str(latest["trend"]),
    )
    print("Trend snapshot:", snapshot.to_dict())

    supports, resistances = support_resistance(feats["Close"].dropna())
    fib_targets = fibonacci_targets(feats["Close"].dropna())
    if supports:
        last_support = supports[-1][1]
    else:
        last_support = float(feats["Close"].min())
    if resistances:
        last_resistance = resistances[-1][1]
    else:
        last_resistance = float(feats["Close"].max())
    targets = TargetLevels(
        tp1=fib_targets.tp1,
        tp2=fib_targets.tp2,
        tp3=fib_targets.tp3,
        support=last_support,
        resistance=last_resistance,
    )
    print("Targets:", targets.to_dict())

    print("Preparing ML dataset...")
    X, y = prepare_ml_dataset(feats)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    print("Training RandomForestRegressor...")
    rf_model = train_random_forest(X_train, y_train)
    metrics = evaluate_regression(rf_model, X_test, y_test)
    print("Evaluation:", metrics)

    latest_features = X.iloc[[-1]]
    horizon_preds = forecast_next(rf_model, latest_features, horizon=horizon)
    for i, price in enumerate(horizon_preds, 1):
        print(f"Day {i} forecast: {price:,.2f}")

    # Run optional LSTM demonstration if TensorFlow is installed
    lstm_demo(feats["Close"].dropna())


if __name__ == "__main__":
    run_pipeline()
