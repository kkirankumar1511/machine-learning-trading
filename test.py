import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np
import pandas as pd
import yfinance as yf
import talib
from keras import Input
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# ======================================
# 1) Heikin-Ashi Candle Calculation
# ======================================
def calculate_heikin_ashi(df: pd.DataFrame) -> pd.DataFrame:
    ha = pd.DataFrame(index=df.index)
    ha["HA_Close"] = (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4.0

    # HA_Open uses previous HA values; seed with (O0 + C0)/2
    ha_open = np.empty(len(df), dtype=float)
    ha_open[0] = (df["Open"].iloc[0] + df["Close"].iloc[0]) / 2.0
    for i in range(1, len(df)):
        ha_open[i] = (ha_open[i - 1] + ha["HA_Close"].iloc[i - 1]) / 2.0
    ha["HA_Open"] = ha_open

    ha["HA_High"] = pd.concat([df["High"], ha["HA_Open"], ha["HA_Close"]], axis=1).max(axis=1)
    ha["HA_Low"]  = pd.concat([df["Low"],  ha["HA_Open"], ha["HA_Close"]], axis=1).min(axis=1)
    return ha

# ======================================
# 2) Technical Indicators
# ======================================
def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df["EMA21"] = talib.EMA(df["Close"].values.flatten(), timeperiod=21)
    df["EMA50"] = talib.EMA(df["Close"].values.flatten(), timeperiod=50)
    df["RSI21"] = talib.RSI(df["Close"].values.flatten(), timeperiod=21)
    macd, signal, hist = talib.MACD(df["Close"].values.flatten(), fastperiod=12, slowperiod=26, signalperiod=9)
    df["MACD"] = macd
    df["Signal"] = signal
    return df

# ======================================
# 3) Target: Next 5-day Trend (1 up, 0 down/flat)
# ======================================
def create_target(df: pd.DataFrame, forecast_horizon: int = 5) -> pd.DataFrame:
    df["Future_Close"] = df["HA_Close"].shift(-forecast_horizon)
    df["Trend"] = (df["Future_Close"] > df["HA_Close"]).astype(int)
    return df

# ======================================
# 4) Data Preparation
# ======================================
def prepare_data(ticker="RELIANCE.NS", period="5y", interval="1d",
                 lookback=60, forecast_horizon=5):
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True, progress=False)
    raw = df.dropna().copy()
    ha = calculate_heikin_ashi(raw)
    #df = raw.join(ha)
    df['HA_Open'] = ha["HA_Open"]
    df['HA_High'] = ha["HA_High"]
    df['HA_Low'] = ha["HA_Low"]
    df['HA_Close'] = ha["HA_Close"]
    df = add_technical_indicators(df)
    df = create_target(df, forecast_horizon=forecast_horizon)
    df = df.dropna().copy()

    features = ["HA_Open","HA_High","HA_Low","HA_Close","RSI21","EMA21","EMA50","MACD","Signal"]
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[features])

    # Build sequences
    X, y = [], df["Trend"].to_numpy()
    for i in range(lookback, len(scaled)):
        X.append(scaled[i - lookback:i])
    X = np.array(X)
    y = y[lookback:]

    # Keep index alignment for diagnostics if needed
    idx = df.index[lookback:]
    return X, y, idx, scaler, df

# ======================================
# 5) Model
# ======================================
def build_model(input_shape):
    model = Sequential([
        Input(shape=input_shape),
        LSTM(128, return_sequences=True),
        Dropout(0.2),
        LSTM(64),
        Dense(16, activation="relu"),
        Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

# ======================================
# 6) Walk-forward split generator (expanding window)
#    n_splits: how many test chunks to evaluate
#    gap: optional embargo between train end and test start to avoid look-ahead leakage
# ======================================
def make_walk_forward_splits(n_samples: int, n_splits: int = 5, test_ratio: float = 0.1, gap: int = 0):
    """
    Yields (train_idx, test_idx) pairs with expanding train and rolling test windows.
    test_ratio is fraction of total samples per fold (kept >= 1 sample).
    """
    test_size = max(1, int(n_samples * test_ratio))
    # ensure we can place n_splits test windows
    total_test = n_splits * test_size
    if total_test + gap >= n_samples:
        # fallback to smaller test_size if data small
        test_size = max(1, (n_samples - gap) // (n_splits + 1))

    for k in range(n_splits):
        test_start = n_samples - (n_splits - k) * test_size
        test_end = test_start + test_size
        # Train is everything before gap prior to test_start
        train_end = max(0, test_start - gap)
        if train_end <= 0:
            continue
        train_idx = np.arange(0, train_end)
        test_idx = np.arange(test_start, min(test_end, n_samples))
        if len(test_idx) == 0 or len(train_idx) == 0:
            continue
        yield train_idx, test_idx

# ======================================
# 7) Train & evaluate one split
# ======================================
def train_on_split(X, y, train_idx, test_idx, epochs=100, batch_size=32, patience=10, verbose=0):
    X_train, y_train = X[train_idx], y[train_idx]
    X_test,  y_test  = X[test_idx],  y[test_idx]

    model = build_model((X_train.shape[1], X_train.shape[2]))
    early = EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs, batch_size=batch_size,
        callbacks=[early], verbose=verbose
    )

    # Evaluate
    y_prob = model.predict(X_test, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
    }
    return model, metrics, history

# ======================================
# 8) Orchestrator: with multi-split walk-forward CV
# ======================================
def train_and_evaluate(ticker="RELIANCE.NS",
                       period="2y",
                       interval="1d",
                       lookback=60,
                       forecast_horizon=5,
                       cv_splits=5,
                       gap=5,
                       test_ratio=0.15,
                       epochs=100,
                       batch_size=32,
                       patience=10,
                       use_walk_forward=True,
                       verbose=1):
    X, y, idx, scaler, df = prepare_data(
        ticker=ticker, period=period, interval=interval,
        lookback=lookback, forecast_horizon=forecast_horizon
    )

    if not use_walk_forward:
        # Simple hold-out (last 20%)
        split = int(0.8 * len(X))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        model = build_model((X_train.shape[1], X_train.shape[2]))
        early = EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
        hist = model.fit(X_train, y_train, validation_data=(X_test, y_test),
                         epochs=epochs, batch_size=batch_size,
                         callbacks=[early], verbose=verbose)
        loss, acc = model.evaluate(X_test, y_test, verbose=0)
        print(f"\nHold-out Accuracy: {acc:.4f}")
        return model, {"holdout_accuracy": acc}, hist

    # Walk-forward multi-split
    all_metrics = []
    histories = []
    best_models = []
    n_samples = len(X)

    print(f"Walk-forward CV: samples={n_samples}, splits={cv_splits}, test_ratio={test_ratio}, gap={gap}")
    for fold, (tr_idx, te_idx) in enumerate(make_walk_forward_splits(n_samples, cv_splits, test_ratio, gap), start=1):
        if verbose:
            tr_start, tr_end = tr_idx[0], tr_idx[-1]
            te_start, te_end = te_idx[0], te_idx[-1]
            print(f"\nFold {fold}: train[{tr_start}:{tr_end}] -> test[{te_start}:{te_end}] "
                  f"({len(tr_idx)} train, {len(te_idx)} test)")

        model, metrics, history = train_on_split(
            X, y, tr_idx, te_idx, epochs=epochs, batch_size=batch_size, patience=patience, verbose=max(0, verbose-1)
        )
        all_metrics.append(metrics)
        histories.append(history)
        best_models.append(model)

        print(f"  Accuracy={metrics['accuracy']:.4f} | F1={metrics['f1']:.4f} | "
              f"Precision={metrics['precision']:.4f} | Recall={metrics['recall']:.4f}")

    # Aggregate metrics
    mean_metrics = {k: float(np.mean([m[k] for m in all_metrics])) for k in all_metrics[0].keys()}
    std_metrics  = {k: float(np.std([m[k] for m in all_metrics]))  for k in all_metrics[0].keys()}
    print("\n=== Walk-forward CV Results ===")
    for k in mean_metrics:
        print(f"{k.capitalize():>9}: {mean_metrics[k]:.4f} ± {std_metrics[k]:.4f}")

    # Final refit on the largest training window (all but last test window with gap)
    # You can also choose to refit on ALL samples.
    final_train_end = max(0, n_samples - int(n_samples * test_ratio) - gap)
    final_model = build_model((X.shape[1], X.shape[2]))
    early = EarlyStopping(monitor="loss", patience=patience, restore_best_weights=True)
    final_model.fit(X[:final_train_end], y[:final_train_end],
                    epochs=max(epochs // 2, 30), batch_size=batch_size, callbacks=[early], verbose=verbose)
    print(f"\nFinal model trained on {final_train_end} samples (refit after CV).")

    return final_model, {"cv_mean": mean_metrics, "cv_std": std_metrics}, histories

# ======================================
# 9) Entry point
# ======================================
if __name__ == "__main__":
    # Example run: 5 folds, 5-day embargo, ~15% test per fold
    model, cv_report, histories = train_and_evaluate(
        ticker="RELIANCE.NS",
        period="2y",
        interval="1d",
        lookback=60,
        forecast_horizon=5,
        cv_splits=5,
        gap=5,
        test_ratio=0.1,
        epochs=120,
        batch_size=32,
        patience=12,
        use_walk_forward=True,
        verbose=1
    )
