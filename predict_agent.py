import numpy as np
import pandas as pd


def latest_prediction(model, scaler, df_feat: pd.DataFrame, look_back: int, threshold: float,candle_type:str):

    # ---- Feature set ----
    if candle_type == 'ha':
        feature_columns = [
            'HA_open', 'HA_low', 'HA_high', 'HA_close',
            'rsi', 'RSI21', 'macd', 'macdsignal', 'macdhist', 'macdhist_slope',
            'ATR14', 'ema20', 'ema50', 'ha_body_ratio',
            'RSI21_diff', 'MACD_hist_slope', 'Close_over_EMA20', 'trend_strength',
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

    df_feat = df_feat.dropna(subset=feature_columns).copy()
    if len(df_feat) < look_back + 1:
        return None, None, None

    X_all = scaler.transform(df_feat[feature_columns].values)
    X_seq = X_all[-look_back:]                  # last window
    X_seq = np.expand_dims(X_seq, axis=0)       # (1, look_back, F)

    prob_up = float(model.predict(X_seq, verbose=0).ravel()[0])
    pred = int(prob_up >= threshold)
    last_price = float(df_feat["HA_close"].iloc[-1])
    return pred, prob_up, last_price