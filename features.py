import pandas as pd
import talib
import numpy as np

def calculate_heikin_ashi(df):
    heikin_ashi_df = pd.DataFrame(index=df.index.values, columns=['open', 'high', 'low', 'close'])
    heikin_ashi_df['close'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4
    for i in range(len(df)):
        if i == 0:
            heikin_ashi_df.iat[0, 0] = df['open'].iloc[0]
        else:
            heikin_ashi_df.iat[i, 0] = (heikin_ashi_df.iat[i - 1, 0] + heikin_ashi_df.iat[i - 1, 3]) / 2
    heikin_ashi_df['high'] = heikin_ashi_df.loc[:, ['open', 'close']].join(df['high']).max(axis=1)
    heikin_ashi_df['low'] = heikin_ashi_df.loc[:, ['open', 'close']].join(df['low']).min(axis=1)
    df['HA_open'] =  heikin_ashi_df['open']
    df['HA_high'] = heikin_ashi_df['high']
    df['HA_low'] =  heikin_ashi_df['low']
    df['HA_close'] = heikin_ashi_df['close']
    return df

def add_technical_indicators(df):
    df = df.copy()

    # === Core Momentum / Trend ===
    df['rsi']   = talib.RSI(df['close'], timeperiod=14)
    df['RSI21'] = talib.RSI(df['close'], timeperiod=21)     # extra RSI for smoother trend

    df['ema20'] = talib.EMA(df['close'], timeperiod=20)
    df['ema50'] = talib.EMA(df['close'], timeperiod=50)

    macd, macdsignal, macdhist = talib.MACD(
        df['close'], fastperiod=12, slowperiod=26, signalperiod=9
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
    df['price_above_ema20'] = (df['close'] > df['ema20']).astype(int)
    df['price_above_ema50'] = (df['close'] > df['ema50']).astype(int)

    # === Volatility (ATR) ===
    df['ATR14'] = talib.ATR(
        high=df['high'],
        low=df['low'],
        close=df['close'],
        timeperiod=14
    )

    # === Candle body / range strength (optional but useful) ===
    df['ha_body_ratio'] = abs(df['close'] - df['open']) / (df['high'] - df['low']).replace(0, np.nan)

    #df["RSI21_diff"] = df["RSI21"].diff()
    #df["MACD_hist_slope"] = df["macdhist"].diff()
    #df["Close_over_EMA20"] = df["HA_close"] / df["ema20"]
    #df["trend_strength"] = df["ema20"] / df["ema50"]
    # === Clean NaNs / inf ===
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.bfill(inplace=True)
    df.ffill(inplace=True)
    df = df.infer_objects(copy=False)  # silence pandas FutureWarning

    return df


def add_technical_indicators_for_ha(df):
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

    #df["RSI21_diff"] = df["RSI21"].diff()
    #df["MACD_hist_slope"] = df["macdhist"].diff()
    #df["Close_over_EMA20"] = df["HA_close"] / df["ema20"]
    #df["trend_strength"] = df["ema20"] / df["ema50"]
    # === Clean NaNs / inf ===
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.bfill(inplace=True)
    df.ffill(inplace=True)
    df = df.infer_objects(copy=False)  # silence pandas FutureWarning

    return df

def build_features_for_ha(df_ohlc: pd.DataFrame) -> pd.DataFrame:
    """
    1) Heikin-Ashi from OHLC
    2) TA indicators (must output the same feature set you trained with)
    """
    ha = calculate_heikin_ashi(df_ohlc)
    ha = add_technical_indicators_for_ha(ha)
    # Optional extras if your feature function doesn’t add them already
    if "RSI21" in ha.columns and "RSI21_diff" not in ha.columns:
        ha["RSI21_diff"] = ha["RSI21"].diff()
    if "macdhist" in ha.columns and "MACD_hist_slope" not in ha.columns:
        ha["MACD_hist_slope"] = ha["macdhist"].diff()
    if "ema20" in ha.columns and "Close_over_EMA20" not in ha.columns:
        ha["Close_over_EMA20"] = ha["HA_close"] / ha["ema20"]
    if "ema20" in ha.columns and "ema50" in ha.columns and "trend_strength" not in ha.columns:
        ha["trend_strength"] = ha["ema20"] / ha["ema50"]
    return ha

def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    price = d["close"] if "close" in d.columns else d["HA_close"]

    # EMAs / RSI deltas
    for col in ["ema20","ema50","RSI21","macdhist"]:
        if col in d:
            d[f"{col}_slope"] = d[col].pct_change()
            d[f"{col}_diff"]  = d[col].diff()

    # MACD hist accel
    if "macdhist" in d:
        d["macdhist_accel3"] = d["macdhist"].diff(3)

    # Volatility context
    if "ATR14" in d:
        with np.errstate(divide='ignore', invalid='ignore'):
            d["atr_ratio"] = d["ATR14"] / price
            d["ha_body_norm"] = d.get("ha_body_ratio", 0) / d["atr_ratio"].replace(0, np.nan)

    # Price momentum
    d["ret_3"]  = price.pct_change(3)
    d["ret_5"]  = price.pct_change(5)
    d["ret_10"] = price.pct_change(10)

    return d



def build_features(df_ohlc: pd.DataFrame) -> pd.DataFrame:
    """
    1) Heikin-Ashi from OHLC
    2) TA indicators (must output the same feature set you trained with)
    """
    df = add_technical_indicators(df_ohlc)
    df = add_derived_features(df)
    close_price = df_ohlc["close"] if "close" in df_ohlc.columns else df_ohlc["HA_close"]
    # Optional extras if your feature function doesn’t add them already
    if "RSI21" in df.columns and "RSI21_diff" not in df.columns:
        df["RSI21_diff"] = df["RSI21"].diff()
    if "macdhist" in df.columns and "MACD_hist_slope" not in df.columns:
        df["MACD_hist_slope"] = df["macdhist"].diff()
    if "ema20" in df.columns and "Close_over_EMA20" not in df.columns:
        df["Close_over_EMA20"] = df['close'] / df["ema20"]
    if "ema20" in df.columns and "ema50" in df.columns and "trend_strength" not in df.columns:
        df["trend_strength"] = df["ema20"] / df["ema50"]
    return df

