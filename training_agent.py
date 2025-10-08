# ===== SPEED SWITCH (optional) =====
from datetime import datetime, timedelta, timezone
import os

from keras.src.layers import LSTM
from sklearn.utils import compute_class_weight

from config import load_config
from data_loader import fetch_recent_from_kite
from features import build_features, build_features_for_ha
from trade_eval import evaluate_trades_on_test, write_trade_csv
from trade_filter_criteria import filter_long_conditions
from utils import save_json, save_threshold, _date_str, _ensure_dir, save_model, save_scaler, artifacts_dir, \
    load_final_artifacts, ensure_datetime_index

FAST_MODE = True
MIXED_PRECISION = True  # set False if you run CPU-only and see warnings
import pandas as pd
pd.set_option('future.no_silent_downcasting', True)
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Use TF Keras (safer than keras.src.*)
import tensorflow as tf
from tensorflow.keras import Sequential, Input
from tensorflow.keras.layers import GRU, Dropout, Dense, LayerNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from sklearn.preprocessing import MinMaxScaler, StandardScaler , RobustScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, f1_score, \
    precision_recall_curve

# Optional mixed precision for big speedup on modern GPUs
if FAST_MODE and MIXED_PRECISION:
    try:
        from tensorflow.keras import mixed_precision
        mixed_precision.set_global_policy("mixed_float16")
    except Exception:
        pass  # harmless if not supported

def find_best_threshold_fbeta(y_true, y_prob, beta=0.9):
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    P, R, T = prec[1:], rec[1:], thr  # align
    b2 = beta * beta
    fbeta = (1 + b2) * P * R / np.clip(b2 * P + R, 1e-8, None)
    idx = int(np.nanargmax(fbeta))
    return float(T[idx]), float(P[idx]), float(R[idx]), float(fbeta[idx])


def create_classification_dataset(features, target, look_back=1):
    """
    features: np.array of shape (N, F)
    target: 1D array-like of length N  -> will be coerced to 1D
    returns: X: (N-look_back, look_back, F), y: (N-look_back,)
    """
    target = np.asarray(target).reshape(-1)  # <-- ensure 1D (fixes metric shape issues)
    dataX, dataY = [], []
    for i in range(len(features) - look_back):
        X_slice = features[i:(i + look_back)]
        dataX.append(X_slice)
        # y is the label at the END of the input window
        y_slice = target[i + look_back - 1]
        dataY.append(y_slice)
    return np.array(dataX), np.array(dataY, dtype=int)


def create_classification_model(look_back, n_features):
    """
    Faster, leaner model than LSTM:
    - GRU(48) -> LN -> Dropout -> GRU(24) -> Dense
    Works well + trains much faster.
    """
    model = Sequential([
        Input(shape=(look_back, n_features)),
        LSTM(24, return_sequences=True),
        LayerNormalization(),
        Dropout(0.1),
        LSTM(12),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid', dtype='float32')  # keep output in fp32 under mixed precision
    ])
    model.compile(
        loss='binary_crossentropy',
        optimizer=tf.keras.optimizers.Adam(learning_rate=2e-3, clipnorm=1.0),
        metrics=['accuracy']
    )
    return model

def create_classification_model_GRU(look_back, n_features):
    """
    Faster, leaner model than LSTM:
    - GRU(48) -> LN -> Dropout -> GRU(24) -> Dense
    Works well + trains much faster.
    """
    model = Sequential([
        Input(shape=(look_back, n_features)),
        GRU(48, return_sequences=True),
        LayerNormalization(),
        Dropout(0.2),
        GRU(24),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid', dtype='float32')  # keep output in fp32 under mixed precision
    ])
    model.compile(
        loss='binary_crossentropy',
        optimizer=tf.keras.optimizers.Adam(learning_rate=2e-3, clipnorm=1.0),
        metrics=['accuracy']
    )
    return model

def make_target_next_candle_for_ha(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    d = df.copy()
    d["Future_HA_close"] = d["HA_close"].shift(-horizon)
    d["Target"] = (d["Future_HA_close"] > d["HA_close"]).astype(int)
    # drop the tail rows with NaNs created by shift
    d = d.dropna(subset=["Future_HA_close"]).copy()
    return d

def make_target_move_horizon(df: pd.DataFrame, horizon: int = 5, min_move: float = 0.002):
    """
    Binary label: 1 if forward return over 'horizon' bars exceeds +min_move
    (e.g., +0.2%), else 0. This raises SNR vs. raw next-bar direction.
    """
    d = df.copy()
    d["future_close"] = d["close"].shift(-horizon) if "close" in d.columns else d["HA_close"].shift(-horizon)
    base = d["close"] if "close" in d.columns else d["HA_close"]
    fr = (d["future_close"] - base) / base
    d["Target"] = (fr > min_move).astype(int)
    d = d.dropna(subset=["future_close"])
    return d


def make_target_with_margin_for_ha(df: pd.DataFrame, horizon: int = 1, margin: float = 0.002):
    d = df.copy()
    d["Future_HA_close"] = d["HA_close"].shift(-horizon)
    rel = (d["Future_HA_close"] - d["HA_close"]) / d["HA_close"]
    d["Target"] = (rel > margin).astype(int)
    d = d.dropna(subset=["Future_HA_close"])
    return d

def make_target_majority_next_k_for_ha(df, k: int = 5, q: int | None = None):
    """
    Label 1 if at least q of the next k HA_close values are greater than current HA_close.
    Default q = ceil(k/2).
    Requires: HA_close column present.
    """
    if "HA_close" not in df.columns:
        raise ValueError("make_target_majority_next_k: requires 'HA_close' column.")
    if q is None:
        q = (k + 1) // 2

    d = df.copy()
    future_up_counts = 0
    for h in range(1, k + 1):
        future_up_counts = future_up_counts + (d["HA_close"].shift(-h) > d["HA_close"])
    d["Target"] = (future_up_counts >= q).astype(int)

    # drop the last k rows that have NaNs due to shifting
    d = d.iloc[:-k].copy()
    return d

def make_target_majority_next_k(df, k: int = 5, q: int | None = None):
    """
    Label 1 if at least q of the next k HA_close values are greater than current HA_close.
    Default q = ceil(k/2).
    Requires: HA_close column present.
    """
    if "close" not in df.columns:
        raise ValueError("make_target_majority_next_k: requires 'close' column.")
    if q is None:
        q = (k + 1) // 2

    d = df.copy()
    future_up_counts = 0
    for h in range(1, k + 1):
        future_up_counts = future_up_counts + (d["close"].shift(-h) > d["close"])
    d["Target"] = (future_up_counts >= q).astype(int)

    # drop the last k rows that have NaNs due to shifting
    d = d.iloc[:-k].copy()
    return d

def regime_mask(df: pd.DataFrame,
                min_rsi: float = 52,
                ema_fast: str = "ema20",
                ema_slow: str = "ema50",
                atr_col: str = "ATR14",
                min_vol_ratio: float = 0.0018):  # 18 bps
    ok = np.ones(len(df), dtype=bool)
    if "RSI21" in df: ok &= (df["RSI21"].values >= min_rsi)
    if ema_fast in df and ema_slow in df: ok &= (df[ema_fast].values > df[ema_slow].values)
    if atr_col in df and ("close" in df or "HA_close" in df):
        close_col = "close" if "close" in df else "HA_close"
        with np.errstate(divide='ignore', invalid='ignore'):
            vr = df[atr_col].values / df[close_col].values
        ok &= np.nan_to_num(vr, nan=0.0) >= min_vol_ratio
    return ok

def train_model_new(
    df,
    instrument,
    train_window_size: int = 500,
    test_window_size: int  = 100,
    look_back: int         = 90,
    val_frac: float        = 0.15,
    epochs: int            = 50,
    batch_size: int        = 64,
    patience: int          = 8,
    use_gru: bool          = True,
    timeframe: str         = "15m",
    out_root: str          = "artifacts",
    save_per_fold: bool    = False,
    candle_type: str = "candle"
):
    cfg = load_config()
    data_cfg = cfg.get('data', {})
    train_cfg = cfg.get('training', {})

    df = df.copy()
    df = ensure_datetime_index(df)
    # ---- Target: 3-of-next-5 up ----
    df = make_target_majority_next_k(df, k=5, q=3)
    #df = make_target_move_horizon(df,5,min_move=0.003)
    feature_columns = None
    # ---- Feature set ----
    if candle_type == 'ha':
        feature_columns = [
            'HA_open','HA_low','HA_high','HA_close',
            'rsi','RSI21','macd','macdsignal','macdhist','macdhist_slope',
            'ATR14','ema20','ema50','ha_body_ratio',
            'RSI21_diff','MACD_hist_slope','Close_over_EMA20','trend_strength',
            'ema20_slope', 'ema50_slope', 'RSI21_diff', 'macdhist_accel3', 'atr_ratio', 'ret_3', 'ret_5', 'ret_10'
        ]
    else:
        feature_columns = [
            'open', 'low', 'high', 'close',
            'rsi', 'RSI21', 'macd', 'macdsignal', 'macdhist', 'macdhist_slope',
            'ATR14', 'ema20', 'ema50', 'ha_body_ratio',
            'RSI21_diff', 'MACD_hist_slope', 'Close_over_EMA20', 'trend_strength',
            'ema20_slope', 'ema50_slope', 'RSI21_diff', 'macdhist_accel3', 'atr_ratio', 'ret_3', 'ret_5', 'ret_10'
        ]
    feature_columns = [c for c in feature_columns if c in df.columns]
    target_column = 'Target'

    # Clean
    df = df.dropna(subset=feature_columns + [target_column]).copy()

    print("Feature columns being used:", feature_columns)
    print(df[[target_column]].value_counts(normalize=True).rename("proportion"))

    # ---- Output dirs ----
    OUT_DIR = os.path.join(out_root, str(instrument).replace("/", "_"), timeframe,candle_type)
    _ensure_dir(OUT_DIR)

    all_predictions, all_actuals = [], []
    per_fold_meta = []
    tuned_thresholds = []
    all_trades_rows = []
    # ---- Walk-forward splits ----
    n_splits = (len(df) - train_window_size) // test_window_size
    print(f"\nNumber of walk-forward splits: {n_splits}")

    global scaler, model
    for i in range(n_splits):
        start_idx     = i * test_window_size
        train_end_idx = start_idx + train_window_size
        test_end_idx  = train_end_idx + test_window_size
        if test_end_idx > len(df):
            break

        tr_start = _date_str(df.index[start_idx])
        tr_end = _date_str(df.index[train_end_idx - 1])
        fold_id = f"fold_{i:03d}_{tr_start}_{tr_end}"
        if save_per_fold:
            FOLD_DIR = os.path.join(OUT_DIR, fold_id)
            _ensure_dir(FOLD_DIR)
            print(f"\n--- Split {i + 1}/{n_splits} [{fold_id}] ---")
        else:
            print(f"\n--- Split {i + 1}/{n_splits} ---")

        train_df = df.iloc[start_idx:train_end_idx]
        test_df  = df.iloc[train_end_idx:test_end_idx]

        # ---- Scale on train only ----
        scaler = RobustScaler()
        scaler.fit(train_df[feature_columns])

        # train & predict only when trend/volatility present
        train_mask = regime_mask(train_df, min_rsi=52, min_vol_ratio=0.0018)
        if train_mask.mean() < 0.2:  # don't starve training; relax if too strict
            train_mask = np.ones(len(train_df), dtype=bool)

        train_df = train_df.loc[train_mask]

        # Save scaler now (so checkpoint exists even if training stops)
        if save_per_fold:
            save_scaler(scaler, os.path.join(FOLD_DIR, "scaler.pkl"))

        X_train_scaled = scaler.transform(train_df[feature_columns])
        context_df = train_df.iloc[-look_back:]
        combined_test_df = pd.concat([context_df, test_df], axis=0)
        X_test_scaled = scaler.transform(combined_test_df[feature_columns])

        # Targets
        y_train_raw = train_df[target_column].values.reshape(-1)
        y_test_raw  = combined_test_df[target_column].values.reshape(-1)

        # Sequences
        trainX, trainY = create_classification_dataset(X_train_scaled, y_train_raw, look_back)
        testX,  testY  = create_classification_dataset(X_test_scaled,  y_test_raw,  look_back)

        if testX.shape[0] == 0 or trainX.shape[0] < 10:
            print("Warning: insufficient sequences in this split. Skipping.")
            continue

        # Temporal validation split
        val_size = max(1, int(len(trainX) * val_frac))
        Xtr_fit, Ytr_fit = trainX[:-val_size], trainY[:-val_size]
        Xval,    Yval    = trainX[-val_size:], trainY[-val_size:]

        # Model
        model = create_classification_model_GRU(look_back, len(feature_columns)) if use_gru \
                else create_classification_model(look_back, len(feature_columns))

        # Callbacks
        cbs = [
            EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=max(2, patience//2), min_lr=1e-5, verbose=0),
        ]

        # Class weights
        try:
            classes = np.array([0, 1])
            weights = compute_class_weight(class_weight='balanced', classes=classes, y=Ytr_fit)
            class_weights = {0: float(weights[0]), 1: float(weights[1])}
        except Exception as e:
            print("Class weight computation failed, using 1.0:", e)
            class_weights = {0: 1.0, 1: 1.0}

        # tf.data pipelines
        train_ds = tf.data.Dataset.from_tensor_slices((Xtr_fit, Ytr_fit)).cache().batch(batch_size).prefetch(tf.data.AUTOTUNE)
        val_ds   = tf.data.Dataset.from_tensor_slices((Xval,    Yval)).batch(batch_size).prefetch(tf.data.AUTOTUNE)
        test_ds  = tf.data.Dataset.from_tensor_slices((testX,   testY)).batch(batch_size).prefetch(tf.data.AUTOTUNE)

        # Train
        model.fit(train_ds,
                  validation_data=val_ds,
                  epochs=epochs,
                  callbacks=cbs,
                  class_weight=class_weights,
                  verbose=1)

        # Threshold (F_beta with slight precision bias)
        val_prob = model.predict(val_ds, verbose=0).ravel()
        best_thr, best_p, best_r, best_f = find_best_threshold_fbeta(Yval, val_prob, beta=0.9)
        tuned_thresholds.append(best_thr)
        print(f"  Selected threshold={best_thr:.3f}  (val P={best_p:.3f}, R={best_r:.3f}, Fβ(0.9)={best_f:.3f})")

        if save_per_fold:
            save_threshold(best_thr, os.path.join(FOLD_DIR, "threshold.txt"))

        # Predict test
        test_prob = model.predict(test_ds, verbose=0).ravel()
        test_pred = (test_prob >= best_thr).astype(int)

        # Apply filter: turn some 1s into 0s if trend is weak
        test_seq_end_idx = combined_test_df.index[look_back:]
        test_meta = combined_test_df.loc[test_seq_end_idx].copy()
        keep_mask = filter_long_conditions(test_meta, min_rsi=55.0, min_trend_strength=1.005)
        test_pred_filtered = test_pred.copy()
        test_pred_filtered[(test_pred_filtered == 1) & (~keep_mask)] = 0

        fold_out_dir = os.path.join(OUT_DIR, "trade_logs")
        summary_trade, trade_log_df, _ = evaluate_trades_on_test(
            combined_test_df=combined_test_df,
            test_seq_end_idx=test_seq_end_idx,
            preds=test_pred_filtered,
            out_dir=fold_out_dir,
            fold_id=fold_id,
            atr_mult_sl=1.5,
            r_mult_tp=2.0,
            max_holding_bars=12,
            entry_mode="breakout",
            breakout_buffer=0.0005,  # 5 bps above signal high
            use_breakeven=True,
            be_trigger_R=1.0,
            use_trailing_atr=True,
            trail_trigger_R=1.5,
            trail_atr_mult=1.0,
            single_position=True,
            square_off_time_ist="15:00",
            write_csv = False
        )
        if trade_log_df is not None and len(trade_log_df) > 0:
            trade_log_df = trade_log_df.copy()
            trade_log_df["fold_id"] = fold_id
            trade_log_df["instrument"] = instrument
            trade_log_df["timeframe"] = timeframe
            all_trades_rows.append(trade_log_df)
        print(f"  Trades -> n={summary_trade['n_trades']}  TP={summary_trade['tp']}  SL={summary_trade['sl']}  Exp={summary_trade['expired']}  Win={summary_trade['win_rate']:.3f}  avgR={summary_trade['avg_R']:.3f}")

        # Per-fold metrics
        fold_acc  = accuracy_score(testY, test_pred)
        fold_prec = precision_score(testY, test_pred, zero_division=0)
        fold_rec  = recall_score(testY, test_pred, zero_division=0)
        fold_f1   = f1_score(testY, test_pred, zero_division=0)
        print(f"  Fold metrics -> Acc={fold_acc:.3f} Prec={fold_prec:.3f} Rec={fold_rec:.3f} F1={fold_f1:.3f}")

        # Collect
        all_predictions.extend(test_pred.tolist())
        all_actuals.extend(testY.reshape(-1).tolist())

        # Save model
        if save_per_fold:
            save_model(model, os.path.join(FOLD_DIR, "model.keras"))

            # Save meta
            meta = {
                "instrument": instrument,
                "timeframe": timeframe,
                "fold_id": fold_id,
                "train_index": [int(start_idx), int(train_end_idx-1)],
                "test_index":  [int(train_end_idx), int(test_end_idx-1)],
                "train_dates": {"start": tr_start, "end": tr_end},
                "test_dates":  {
                    "start": _date_str(df.index[train_end_idx]),
                    "end":   _date_str(df.index[test_end_idx-1])
                },
                "look_back": look_back,
                "val_frac": val_frac,
                "epochs": epochs,
                "batch_size": batch_size,
                "patience": patience,
                "class_weights": class_weights,
                "features": feature_columns,
                "best_threshold": float(best_thr),
                "val_best_P": float(best_p),
                "val_best_R": float(best_r),
                "val_best_Fbeta_0p9": float(best_f),
                "fold_metrics": {
                    "accuracy": float(fold_acc),
                    "precision": float(fold_prec),
                    "recall": float(fold_rec),
                    "f1": float(fold_f1),
                }
            }
            save_json(meta, os.path.join(FOLD_DIR, "meta.json"))
            per_fold_meta.append(meta)

        # ---- Write ONE combined trades CSV ----

    write_trade_csv(all_trades_rows,OUT_DIR,instrument,timeframe)

    # ---- Aggregate CV metrics ----
    if len(all_actuals) == 0:
        print("No test samples collected. Increase data length or adjust windows.")
        return

    acc  = accuracy_score(all_actuals, all_predictions)
    prec = precision_score(all_actuals, all_predictions, zero_division=0)
    rec  = recall_score(all_actuals, all_predictions, zero_division=0)
    f1_  = f1_score(all_actuals, all_predictions, zero_division=0)

    print("\n=== Walk-Forward CV (fixed windows) ===")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1_:.4f}")

    median_thr = float(np.median(tuned_thresholds)) if tuned_thresholds else 0.5
    summary = {
        "instrument": instrument,
        "timeframe": timeframe,
        "n_folds": len(per_fold_meta),
        "overall_metrics": {"accuracy": float(acc), "precision": float(prec), "recall": float(rec), "f1": float(f1_)},
        "median_threshold": median_thr,
        "folds": per_fold_meta,
        "saved_at": datetime.utcnow().isoformat() + "Z"
    }
    save_json(summary, os.path.join(OUT_DIR, "summary.json"))
    print(f"\nSaved summary -> {os.path.join(OUT_DIR, 'summary.json')}")

    # ======================================================
    # Final retrain on the MOST RECENT train window & save
    # ======================================================
    # Use the last available full train window (just before the very last test window)
    final_train_end = len(df) - test_window_size
    if final_train_end < train_window_size:
        print("Not enough data for final retrain window; skipping final model save.")
        return

    final_start = final_train_end - train_window_size
    final_train_df = df.iloc[final_start:final_train_end].copy()

    # Fit scaler on final window
    final_scaler = RobustScaler()
    final_scaler.fit(final_train_df[feature_columns])
    save_scaler(final_scaler, os.path.join(OUT_DIR, "final_scaler.pkl"))

    X_final_scaled = final_scaler.transform(final_train_df[feature_columns])
    y_final_raw    = final_train_df[target_column].values.reshape(-1)

    # Build sequences + validation slice
    Xf, Yf = create_classification_dataset(X_final_scaled, y_final_raw, look_back)
    if len(Xf) < 10:
        print("Final retrain: insufficient sequences; skipping.")
        return

    val_size = max(1, int(len(Xf) * val_frac))
    Xf_fit, Yf_fit = Xf[:-val_size], Yf[:-val_size]
    Xf_val, Yf_val = Xf[-val_size:], Yf[-val_size:]

    # Model
    final_model = create_classification_model_GRU(look_back, len(feature_columns)) if use_gru \
                  else create_classification_model(look_back, len(feature_columns))

    # Class weights
    try:
        classes = np.array([0, 1])
        weights = compute_class_weight(class_weight='balanced', classes=classes, y=Yf_fit)
        class_weights_final = {0: float(weights[0]), 1: float(weights[1])}
    except Exception as e:
        print("Final class weight computation failed; using 1.0:", e)
        class_weights_final = {0: 1.0, 1: 1.0}

    # tf.data
    final_train_ds = tf.data.Dataset.from_tensor_slices((Xf_fit, Yf_fit)).cache().batch(batch_size).prefetch(tf.data.AUTOTUNE)
    final_val_ds   = tf.data.Dataset.from_tensor_slices((Xf_val, Yf_val)).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    # Callbacks
    final_cbs = [
        EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=max(2, patience//2), min_lr=1e-5, verbose=0),
    ]

    # Fit
    final_model.fit(final_train_ds, validation_data=final_val_ds, epochs=epochs,
                    callbacks=final_cbs, class_weight=class_weights_final, verbose=1)

    # Tune LOCAL threshold on this final window
    final_val_prob = final_model.predict(final_val_ds, verbose=0).ravel()
    final_thr_local, fp, fr, ff = find_best_threshold_fbeta(Yf_val, final_val_prob, beta=0.9)

    # Save final model & thresholds
    save_model(final_model, os.path.join(OUT_DIR, "final_model.keras"))
    save_threshold(median_thr,     os.path.join(OUT_DIR, "final_threshold_median.txt"))
    save_threshold(final_thr_local, os.path.join(OUT_DIR, "final_threshold_local.txt"))
    IST = timezone(timedelta(hours=5, minutes=30))
    final_meta = {
        "instrument": instrument,
        "timeframe": timeframe,
        "final_train_index": [int(final_start), int(final_train_end - 1)],
        "final_train_dates": {
            "start": _date_str(df.index[final_start]),
            "end":   _date_str(df.index[final_train_end - 1])
        },
        "look_back": look_back,
        "features": feature_columns,
        "class_weights": class_weights_final,
        "median_threshold_from_cv": median_thr,
        "local_threshold_on_final": float(final_thr_local),
        "local_val": {"precision": float(fp), "recall": float(fr), "Fbeta_0p9": float(ff)},
        "saved_at": datetime.now(IST).isoformat()
    }
    save_json(final_meta, os.path.join(OUT_DIR, "final_meta.json"))
    print(f"Saved final artifacts in {OUT_DIR}")



# ==========================
# Ensure artifacts per symbol (train-once if missing)
# ==========================
def ensure_artifacts_for_symbols(kite, instrument_tokens_map, symbols, look_back, interval, cfg, timeframe_label,candle_type):
    for sym in symbols:
        art_dir = artifacts_dir(sym, timeframe_label, root="artifacts", candle_type=candle_type)
        model, scaler, threshold = load_final_artifacts(art_dir)
        if model is not None and scaler is not None and threshold is not None:
            print(f"[ART] {sym}: artifacts found.")
            continue

        print(f"[ART] {sym}: training once to create artifacts...")
        token = instrument_tokens_map.get(sym)
        if token is None:
            print(f"  -> Missing token for {sym}, skipping.")
            continue

        raw = fetch_recent_from_kite(kite, token, days=max(90, cfg['training'].get('train_days', 180)), interval=interval)
        if raw is None or len(raw) < 2000:
            print(f"  -> Not enough history for {sym} (got {0 if raw is None else len(raw)} rows), skipping.")
            continue

        if candle_type == "ha":
            df = build_features_for_ha(raw)
        else:
            df = build_features(raw)

        df = ensure_datetime_index(df)

        train_model_new(
            df,
            instrument=sym,
            train_window_size=cfg['training'].get('train_window_size', 500),
            test_window_size=cfg['training'].get('test_window_size', 100),
            look_back=look_back,
            epochs=cfg['training'].get('epochs', 50),
            batch_size=cfg['training'].get('batch_size', 64),
            patience=cfg['training'].get('patience', 5),
            use_gru=True,
            timeframe=timeframe_label,
            out_root="artifacts",
            save_per_fold=False, # save_per_fold=False in your latest version if you added that flag
            candle_type = candle_type
        )


