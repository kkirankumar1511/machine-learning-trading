import numpy as np

def filter_long_conditions(df_window,
                           rsi_col='RSI21', ema20='ema20', ema50='ema50',
                           macd_hist='macdhist', macd_hist_slope='MACD_hist_slope',
                           min_rsi=55.0, min_trend_strength=1.005):
    ok = np.ones(len(df_window), dtype=bool)
    if rsi_col in df_window:
        ok &= (df_window[rsi_col].values >= min_rsi)
    if ema20 in df_window and ema50 in df_window:
        ok &= (df_window[ema20].values > df_window[ema50].values)
        # optional extra: ema20/ema50 ratio
        with np.errstate(divide='ignore', invalid='ignore'):
            ts = df_window[ema20].values / df_window[ema50].values
        ok &= np.nan_to_num(ts, nan=1.0) >= min_trend_strength
    if macd_hist_slope in df_window:
        ok &= (df_window[macd_hist_slope].values >= 0)
    return ok