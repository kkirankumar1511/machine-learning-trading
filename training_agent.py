# ===== SPEED SWITCH (optional) =====
from keras.src.layers import LSTM
from sklearn.utils import compute_class_weight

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

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, f1_score, \
    precision_recall_curve

# Optional mixed precision for big speedup on modern GPUs
if FAST_MODE and MIXED_PRECISION:
    try:
        from tensorflow.keras import mixed_precision
        mixed_precision.set_global_policy("mixed_float16")
    except Exception:
        pass  # harmless if not supported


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
        Dropout(0.1),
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

def make_target_with_margin(df: pd.DataFrame, horizon: int = 1, margin: float = 0.002):
    d = df.copy()
    d["Future_HA_close"] = d["HA_close"].shift(-horizon)
    rel = (d["Future_HA_close"] - d["HA_close"]) / d["HA_close"]
    d["Target"] = (rel > margin).astype(int)
    d = d.dropna(subset=["Future_HA_close"])
    return d

def make_target_majority_next_k(df, k: int = 5, q: int | None = None):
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


def train_model_new(df):
    df = df.copy()

    # ---- Build "3 of next 5 up" target on Heikin-Ashi ----
    # Assumes HA_close exists already.
    df = make_target_majority_next_k(df, k=5, q=3)

    # ---- Technical features you already compute elsewhere ----
    # If you call add_technical_indicators(df), do it BEFORE this function, or do it here:
    # df = add_technical_indicators(df)

    feature_columns = [
        'HA_open','HA_low','HA_high','HA_close',
        'rsi','RSI21','macd','macdsignal','macdhist','macdhist_slope',
        'ATR14', 'ema20', 'ema50', 'ha_body_ratio', 'RSI21_diff', 'MACD_hist_slope', 'Close_over_EMA20','trend_strength'
    ]
    feature_columns = [c for c in feature_columns if c in df.columns]  # keep only present cols
    target_column = 'Target'

    # Drop rows with any NA in features/target (avoid leakage by not filling post-target)
    df = df.dropna(subset=feature_columns + [target_column]).copy()

    print("Feature columns being used:", feature_columns)
    print(df[[target_column]].value_counts(normalize=True).rename("proportion"))

    # --- Walk-Forward Validation Parameters ---
    train_window_size = 1000
    test_window_size  = 200
    look_back = 90
    n_features = len(feature_columns)

    all_predictions = []
    all_actuals     = []

    n_splits = (len(df) - train_window_size) // test_window_size
    print(f"\nNumber of walk-forward splits: {n_splits}")

    for i in range(n_splits):
        start_idx     = i * test_window_size
        train_end_idx = start_idx + train_window_size
        test_end_idx  = train_end_idx + test_window_size
        if test_end_idx > len(df): break

        print(f"\n--- Split {i + 1}/{n_splits} ---")

        train_df = df.iloc[start_idx:train_end_idx]
        test_df  = df.iloc[train_end_idx:test_end_idx]

        # ---- Scale on train only ----
        feature_scaler = MinMaxScaler()
        feature_scaler.fit(train_df[feature_columns])

        X_train_scaled = feature_scaler.transform(train_df[feature_columns])

        # test needs look_back context from end of train
        context_df = train_df.iloc[-look_back:]
        combined_test_df = pd.concat([context_df, test_df], axis=0)
        X_test_scaled = feature_scaler.transform(combined_test_df[feature_columns])

        # Raw targets (1D)
        y_train_raw = train_df[target_column].values.reshape(-1)
        y_test_raw  = combined_test_df[target_column].values.reshape(-1)

        # ---- Build sequences ----
        trainX, trainY = create_classification_dataset(X_train_scaled, y_train_raw, look_back)
        testX,  testY  = create_classification_dataset(X_test_scaled,  y_test_raw,  look_back)

        if testX.shape[0] == 0:
            print("Warning: testX is empty. Skipping this split.")
            continue

        # ---- Temporal validation slice (last 15% of train sequences) ----
        val_frac = 0.15
        val_size = max(1, int(len(trainX) * val_frac))
        Xtr_fit, Ytr_fit = trainX[:-val_size], trainY[:-val_size]
        Xval,    Yval    = trainX[-val_size:], trainY[-val_size:]

        # ---- Build model (your existing LSTM definition is fine) ----
        model = create_classification_model_GRU(look_back, n_features)

        # ---- Class weights (balanced) ----
        try:
            classes = np.array([0, 1])
            weights = compute_class_weight(class_weight='balanced', classes=classes, y=Ytr_fit)
            class_weights = {0: float(weights[0]), 1: float(weights[1])}
        except Exception as e:
            print("Class weight computation failed, defaulting to 1.0:", e)
            class_weights = {0: 1.0, 1: 1.0}

        # ---- Train (you can set verbose=1 if you want logs) ----
        model.fit(
            Xtr_fit, Ytr_fit,
            validation_data=(Xval, Yval),
            epochs=60, batch_size=128, verbose=1,
        )

        # ---- Tune threshold on validation (maximize F1) ----
        val_prob = model.predict(Xval, verbose=0).ravel()
        prec, rec, thr = precision_recall_curve(Yval, val_prob)
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        if len(thr) == 0:
            best_thr = 0.5
            print("No valid thresholds from PR curve; using 0.50")
        else:
            best_thr = float(thr[np.nanargmax(f1)])
        print(f"  best_thr={best_thr:.3f}  (val F1={np.nanmax(f1):.3f})")

        # ---- Predict on test with tuned threshold ----
        test_prob = model.predict(testX, verbose=0).ravel()
        test_pred = (test_prob >= best_thr).astype(int)

        all_predictions.extend(test_pred.tolist())
        all_actuals.extend(testY.reshape(-1).tolist())

    print("\nWalk-forward validation finished.")

    if len(all_actuals) == 0:
        print("No test samples collected. Increase data length or adjust windows.")
        return

    # ---- Final metrics ----
    acc  = accuracy_score(all_actuals, all_predictions)
    prec = precision_score(all_actuals, all_predictions, zero_division=0)
    rec  = recall_score(all_actuals, all_predictions, zero_division=0)
    f1_  = f1_score(all_actuals, all_predictions, zero_division=0)

    print("\n--- Overall Classification Metrics ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1_:.4f}")

    # ---- Confusion Matrix ----
    cm = confusion_matrix(all_actuals, all_predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Down/Flat (0)', 'Up (1)'],
                yticklabels=['Down/Flat (0)', 'Up (1)'])
    plt.xlabel('Predicted'); plt.ylabel('True'); plt.title('Confusion Matrix (WFV, 3-of-5 Up)')
    plt.tight_layout(); plt.show()



def train_model(df):
    # --- Target ---
    df = make_target_with_margin(df)
    print(df["Target"].value_counts())
    print(df["Target"].value_counts(normalize=True))
    #df["Target"] = (df["HA_close"] > df["HA_open"]).astype(int)
    feature_columns = [
        'HA_open', 'HA_high', 'HA_low', 'HA_close',
        'RSI21', 'macd', 'macdsignal', 'macdhist', 'macdhist_slope',
        'ATR14', 'ema20', 'ema50', 'ha_body_ratio', 'RSI21_diff', 'MACD_hist_slope', 'Close_over_EMA20'
    ]
    target_column = 'Target'  # <-- keepas a column name (not list)
    # Basic sanity
    df = df.dropna(subset=feature_columns + [target_column])
    # --- Walk-Forward Validation Parameters ---
    train_window_size = 500
    test_window_size = 100
    look_back = 60
    n_features = len(feature_columns)

    # Results
    all_predictions = []
    all_actuals = []

    # Number of non-overlapping test windows possible
    n_splits = (len(df) - train_window_size) // test_window_size
    print(f"\nNumber of walk-forward splits: {n_splits}")

    for i in range(n_splits):
        start_idx = i * test_window_size
        train_end_idx = start_idx + train_window_size
        test_end_idx = train_end_idx + test_window_size
        if test_end_idx > len(df):
            break

        print(f"--- Split {i + 1}/{n_splits} ---")

        # Slice windows
        train_df = df.iloc[start_idx:train_end_idx]
        test_df = df.iloc[train_end_idx:test_end_idx]

        # --- Scaling (fit only on train!) ---
        feature_scaler = MinMaxScaler(feature_range=(0, 1))
        #feature_scaler = StandardScaler()
        feature_scaler.fit(train_df[feature_columns])

        scaled_train_features = feature_scaler.transform(train_df[feature_columns])

        # Provide look_back context for test
        context_df = train_df.iloc[-look_back:]
        combined_test_df = pd.concat([context_df, test_df], axis=0)

        scaled_combined_features = feature_scaler.transform(combined_test_df[feature_columns])

        # --- Build sequence datasets ---
        # target must be 1D for our helper
        train_target = train_df[target_column].values.reshape(-1)
        test_target = combined_test_df[target_column].values.reshape(-1)

        trainX, trainY = create_classification_dataset(
            scaled_train_features, train_target, look_back
        )
        testX, testY = create_classification_dataset(
            scaled_combined_features, test_target, look_back
        )

        if testX.shape[0] == 0:
            print("Warning: testX is empty. Skipping this split.")
            continue

        # --- Build & train model (fast) ---
        model = create_classification_model(look_back, n_features)

        # tf.data pipelines for speed
        batch = 128 if FAST_MODE else 64
        epochs = 60 if FAST_MODE else 100
        patience = 6 if FAST_MODE else 12

        train_ds = tf.data.Dataset.from_tensor_slices((trainX, trainY)).cache().batch(batch).prefetch(tf.data.AUTOTUNE)
        val_ds = tf.data.Dataset.from_tensor_slices((testX, testY)).batch(batch).prefetch(tf.data.AUTOTUNE)

        callbacks = [
            EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=max(2, patience // 2), min_lr=1e-5, verbose=0)
        ]

        model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=1)

        # --- Predict on test window ---
        probabilities = model.predict(val_ds, verbose=0).ravel()
        predictions = (probabilities >= 0.5).astype(int)

        all_predictions.extend(predictions.tolist())
        all_actuals.extend(testY.reshape(-1).tolist())

    print("\nWalk-forward validation finished.")

    # --- Metrics ---
    if len(all_actuals) == 0:
        print("No test samples collected. Increase data length or adjust window sizes.")
        return

    accuracy = accuracy_score(all_actuals, all_predictions)
    precision = precision_score(all_actuals, all_predictions, zero_division=0)
    recall = recall_score(all_actuals, all_predictions, zero_division=0)

    print("\n--- Overall Classification Metrics ---")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")

    # --- Confusion Matrix ---
    cm = confusion_matrix(all_actuals, all_predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Not Higher (0)', 'Higher (1)'],
                yticklabels=['Not Higher (0)', 'Higher (1)'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.show()
