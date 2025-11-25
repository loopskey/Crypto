# Crypto

Crypto price prediction toolkit with Python and AI.

## Features
- Historical OHLCV download via Yahoo Finance (`yfinance`).
- Technical indicator engineering (RSI, MACD, EMA, Bollinger Bands, ADX, ATR, Momentum, ROC).
- Trend classification (bullish/bearish + ADX strength) and Fibonacci/ATR-inspired targets.
- Random Forest regression baseline for next-day price forecasts plus iterative multi-day horizon.
- Optional LSTM demo (runs only if TensorFlow is installed).

## Quickstart
```bash
pip install -r requirements.txt
python src/crypto_pipeline.py
```

By default the pipeline fetches `BTC-USD` from 2020-01-01 to today, prints a trend snapshot,
support/resistance-derived targets, evaluates a RandomForest model, and produces 7-day forecasts.

### Customization
```
python src/crypto_pipeline.py  # default
python -m src.crypto_pipeline  # equivalent
```
Modify `run_pipeline()` arguments for:
- `symbol`: ticker such as `ETH-USD`.
- `start` / `end`: ISO date strings.
- `horizon`: number of future days to forecast.

## Notes
- The LSTM demo is skipped automatically if TensorFlow is not present.
- The script prints support/resistance points derived from rolling swing highs/lows and Fibonacci-based targets (TP1/TP2/TP3).
- Extend the feature set or swap models (e.g., LightGBM, Prophet) as desired.
