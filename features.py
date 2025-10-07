import talib
import numpy as np
def add_technical_indicators(df):
    df = df.copy()

    # === Core Momentum / Trend ===
    df['rsi']   = talib.RSI(df['HA_close'], timeperiod=14)
    df['RSI21'] = talib.RSI(df['HA_close'], timeperiod=21)     # extra RSI for smoother trend

    df['ema20'] = talib.EMA(df['HA_close'], timeperiod=20)
    df['ema50'] = talib.EMA(df['HA_close'], timeperiod=50)

    macd, macdsignal, macdhist = talib.MACD(
        df['HA_close'], fastperiod=12, slowperiod=26, signalperiod=9
    )
    df['macd']        = macd
    df['macdsignal']  = macdsignal
    df['macdhist']    = macdhist

    # === MACD histogram slope (captures acceleration / momentum change) ===
    # simple delta slope over N bars
    slope_window = 5
    df['macdhist_slope'] = (df['macdhist'] - df['macdhist'].shift(slope_window)) / float(slope_window)

    # === Binary flags (helpful for classifiers) ===
    df['rsi_above_60']     = (df['rsi'] > 60).astype(int)
    df['price_above_ema20'] = (df['HA_close'] > df['ema20']).astype(int)
    df['price_above_ema50'] = (df['HA_close'] > df['ema50']).astype(int)

    # === Volatility (ATR) ===
    df['ATR14'] = talib.ATR(
        high=df['HA_high'],
        low=df['HA_low'],
        close=df['HA_close'],
        timeperiod=14
    )

    # === Candle body / range strength (optional but useful) ===
    df['ha_body_ratio'] = abs(df['HA_close'] - df['HA_open']) / (df['HA_high'] - df['HA_low']).replace(0, np.nan)

    df["RSI21_diff"] = df["RSI21"].diff()
    df["MACD_hist_slope"] = df["macdhist"].diff()
    df["Close_over_EMA20"] = df["HA_close"] / df["ema20"]
    df["trend_strength"] = df["ema20"] / df["ema50"]
    # === Clean NaNs / inf ===
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.bfill(inplace=True)
    df.ffill(inplace=True)
    df = df.infer_objects(copy=False)  # silence pandas FutureWarning

    return df
