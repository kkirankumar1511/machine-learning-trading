# live_trade_15m.py
import time, os, pickle, json, math, warnings
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pytz

import yfinance as yf  # replace with broker data feed for real-time
import tensorflow as tf

from features import add_technical_indicators

# ==== IMPORT YOUR PIPELINE PIECES ====
# from your_module import add_technical_indicators, create_classification_dataset
# Make sure add_technical_indicators builds: RSI21, macd/signal/hist, macdhist_slope, ATR14, ha_body_ratio, etc.

IST = pytz.timezone("Asia/Kolkata")

# --- Config ---
TICKER = "RELIANCE.NS"         # change per symbol
INTERVAL = "15m"
LOOK_BACK = 60
FEATURES = [
    'HA_open','HA_low','HA_high','HA_close',
    'rsi','RSI21','macd','macdsignal','macdhist','macdhist_slope',
    'ATR14','ema20','ema50','ha_body_ratio',
    'RSI21_diff','MACD_hist_slope','Close_over_EMA20','trend_strength'
]
MODEL_PATH  = f"models/{TICKER}_15m_model.keras"
SCALER_PATH = f"models/{TICKER}_scaler.pkl"
THRESH_PATH = f"models/{TICKER}_threshold.txt"

# Trading hours (NSE) – adjust for your venue
MARKET_OPEN  = (9, 15)   # 09:15 IST
MARKET_CLOSE = (15, 30)  # 15:30 IST

# Risk settings (paper defaults)
EQUITY_RS = 100000.0          # notional account size
RISK_PCT = 0.005              # risk 0.5% per trade
ATR_MULT_SL = 1.5             # stop = 1.5 * ATR
R_MULT_TP  = 2.0              # take-profit = 2R
ALLOW_MULTIPLE_POS = False    # one position at a time
SYMBOL_LOT_SIZE = 1           # set as per instrument

# --- Simple in-memory position state (replace with broker positions) ---
position_open = False
position_entry = None
position_qty = 0
position_sl = None
position_tp = None

def now_ist():
    return datetime.now(tz=IST)


def market_is_open(ts=None):
    """NSE schedule: 09:15–15:30 IST (Mon–Fri)."""
    ts = ts or now_ist()
    if ts.weekday() >= 5:  # Sat/Sun
        return False
    h, m = ts.hour, ts.minute
    open_ok  = (h > 9) or (h == 9 and m >= 15)
    close_ok = (h < 15) or (h == 15 and m < 30)
    return open_ok and close_ok

def wait_for_next_close(last_seen_close=None, interval=15):
    """
    Sleep until a *new* 15m candle is closed (minute ∈ {0,15,30,45}).
    Avoids intra-bar peeking.
    """
    while True:
        ts = now_ist()
        if not market_is_open(ts):
            # sleep until next open
            open_today = ts.replace(hour=9, minute=15, second=0, microsecond=0)
            if ts >= open_today:
                # move to next business day
                nxt = ts + timedelta(days=1)
                while nxt.weekday() >= 5:
                    nxt += timedelta(days=1)
                wake = nxt.replace(hour=9, minute=15, second=0, microsecond=0)
            else:
                wake = open_today
            sleep_s = max(5, (wake - ts).total_seconds())
            print(f"[{ts.strftime('%H:%M:%S')}] Market closed. Sleeping {int(sleep_s)}s until open…")
            time.sleep(min(sleep_s, 300))
            continue

        # a few seconds after the boundary to be safe
        if ts.minute % interval == 0 and ts.second >= 5:
            close_mark = ts.replace(second=0, microsecond=0)
            if last_seen_close is None or close_mark != last_seen_close:
                return close_mark
        time.sleep(2)


def fetch_history(ticker, period="90d", interval="15m"):
    # yfinance is delayed; for true real-time, replace with broker feed
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True, progress=False)
    df = df.dropna()
    # Ensure expected columns for your feature builder (Open/High/Low/Close/Volume)
    return df

def latest_signal(model, scaler, df_feat, threshold):
    # keep only needed features
    cols = [c for c in FEATURES if c in df_feat.columns]
    df_feat = df_feat.dropna(subset=cols)
    if len(df_feat) < LOOK_BACK + 1:
        return None, None  # not enough data
    X_block = df_feat[cols].values[-LOOK_BACK:]            # last window
    X_scaled = scaler.transform(df_feat[cols].values)      # scale full
    X_last_seq = X_scaled[-LOOK_BACK:]                     # last sequence post-scale
    X_last_seq = np.expand_dims(X_last_seq, axis=0)        # (1, look_back, F)

    prob_up = float(model.predict(X_last_seq, verbose=0).ravel()[0])
    pred = int(prob_up >= threshold)
    return pred, prob_up

def position_sizing(df_feat):
    # ATR-based dollar stop distance
    atr = df_feat["ATR14"].iloc[-1] if "ATR14" in df_feat else np.nan
    last = df_feat["HA_close"].iloc[-1]
    if np.isnan(atr) or atr <= 0:
        # fallback: 1% stop
        stop_dist = 0.01 * last
    else:
        stop_dist = ATR_MULT_SL * atr
    risk_amount = EQUITY_RS * RISK_PCT
    qty = max(SYMBOL_LOT_SIZE, int(risk_amount // stop_dist))
    sl = last - stop_dist
    tp = last + R_MULT_TP * stop_dist
    return qty, sl, tp

# === Broker stubs (replace with actual API) ===
def place_market_buy(ticker, qty, sl, tp):
    print(f"[BROKER] BUY {ticker} x{qty} @MKT | SL={sl:.2f} | TP={tp:.2f}")
    # return an order/position id from broker
    return "SIM-ORDER-ID"

def flatten_position(ticker):
    print(f"[BROKER] FLATTEN {ticker} @MKT")
    return True

def manage_open_position(df_feat):
    """
    Simple bracket exit check on each new bar close:
    If HA_close hits SL or TP, close.
    In real life you’d place actual SL/TP orders at entry.
    """
    global position_open, position_entry, position_qty, position_sl, position_tp
    if not position_open:
        return
    last = df_feat["HA_close"].iloc[-1]
    if last <= position_sl:
        print(f"[EXIT] Stop hit at {last:.2f}")
        flatten_position(TICKER)
        position_open = False
    elif last >= position_tp:
        print(f"[EXIT] Target hit at {last:.2f}")
        flatten_position(TICKER)
        position_open = False
