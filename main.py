import os

from live_trade_15m_kite_paper import wait_for_next_close
from predict_agent import latest_prediction

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from datetime import datetime, timedelta
from pathlib import Path
import time
import pytz
import numpy as np
import pandas as pd


from data_loader import get_kite_client, csv_loader
from config import load_config
from data_loader import load_from_kite
from instrument_token import InstrumentTokenManager
from utils import get_instrument_token, artifacts_dir, load_final_artifacts
from features import add_technical_indicators, build_features, build_features_for_ha
from training_agent import train_model_new  # your upgraded function that saves final artifacts

# ---------- Live predict helpers ----------

IST = pytz.timezone("Asia/Kolkata")

def now_ist():
    return datetime.now(tz=IST)

def fetch_recent_from_kite(kite, instrument_token: int, days: int = 120, interval: str = "15minute"):
    """
    Pull enough history to compute indicators (120d default).
    """
    end_dt   = now_ist()
    start_dt = end_dt - timedelta(days=days)
    # Your loader expects strings 'YYYY-MM-DD'
    df = load_from_kite(
        kite, instrument_token,
        start_dt.strftime("%Y-%m-%d"),
        end_dt.strftime("%Y-%m-%d"),
        interval=interval
    )
    return df


# ============= MAIN =============
if __name__ == "__main__":
    cfg = load_config()

    # ----- Instruments mapping / tokens -----
    instrument_token_manager = InstrumentTokenManager()
    if cfg['data'].get('load_instrument', False):
        instrument_token_manager.set_instrument_tokens()
    kite_cfg = cfg['kite']
    kite = get_kite_client(kite_cfg['api_key'], kite_cfg['access_token'])
    instrumentDf = csv_loader(cfg['data']['local_csv'])

    # === Choose the trading symbol (Kite name, e.g., "BAJFINANCE") ===
    SYMBOL = "INDIGO"

    instrument_token_list = instrument_token_manager.get_instrument_tokens()
    if instrument_token_list is None:
        print("Instrument tokens not loaded.")
        raise SystemExit(1)

    instrument_token = get_instrument_token(instrument_token_list, SYMBOL)
    if instrument_token is None:
        print(f"Could not find instrument token for {SYMBOL}")
        raise SystemExit(1)

    # ----- Consistent params (match your training_agent) -----
    TIMEFRAME_STR   = 5           # for artifact folder naming
    KITE_INTERVAL   = "5minute"      # Kite API interval name

    LOOK_BACK       = cfg.get('training', {}).get('look_back', 90)  # keep in sync with training
    candle_type = cfg['data'].get("candle_type", "candle")
    # ----- Ensure artifacts exist; if not, TRAIN ONCE and save final model/scaler/threshold -----
    art_dir = artifacts_dir(SYMBOL, f'{TIMEFRAME_STR}m', root="artifacts",candle_type=candle_type)
    model, scaler, threshold = load_final_artifacts(art_dir)

    if model is None or scaler is None or threshold is None:
        print("Final artifacts not found -> training once...")
        # Pull a decent history window for training
        raw = fetch_recent_from_kite(kite, instrument_token, days=90, interval=KITE_INTERVAL)
        if raw is None or len(raw) < 2000:
            print("Not enough history from Kite to train. Aborting.")
            raise SystemExit(1)

        # Build HA + indicators
        if candle_type == "ha":
            df = build_features_for_ha(raw)
        else:
            df = build_features(raw)
        # Train & save final artifacts (your train_model_new already saves them)
        # If your signature accepts instrument/timeframe/out_root, pass them; otherwise it will use its defaults.
        try:
            # Preferred signature (instrument-aware)
            train_model_new(
                df,
                instrument=SYMBOL,
                train_window_size=cfg['training'].get('train_window_size', 500),
                test_window_size=cfg['training'].get('test_window_size', 100),
                look_back=LOOK_BACK,
                epochs=cfg['training'].get('epochs', 50),
                batch_size=cfg['training'].get('batch_size', 64),
                patience=cfg['training'].get('patience', 8),
                use_gru=True,
                timeframe=f'{TIMEFRAME_STR}m',
                out_root="artifacts",
                candle_type = candle_type
            )
        except TypeError:
            # Backward-compat signature from older file (no instrument param)
            print("error occurred during training the data")

        # Reload artifacts
        model, scaler, threshold = load_final_artifacts(art_dir)

    if model is None or scaler is None:
        print("Failed to load trained artifacts.")
        raise SystemExit(1)

    print(f"Loaded final artifacts for {SYMBOL}: threshold={threshold:.3f}, look_back={LOOK_BACK}")

    # ----- LIVE LOOP (predict on each closed 15m candle) -----
    last_close = None
    print(f"\nStarting live {TIMEFRAME_STR} prediction loop (paper)…\n")
    while True:
        # 1) Wait for next close
        last_close = wait_for_next_close(last_close,TIMEFRAME_STR)
        # 2) Fetch recent data (enough for indicators + look_back)
        raw = fetch_recent_from_kite(kite, instrument_token, days=10, interval=KITE_INTERVAL)
        if raw is None or len(raw) == 0:
            print("No data returned from Kite; retrying.")
            time.sleep(5)
            continue
        # 3) Build features consistently with training
        feat_df = build_features(raw)
        # 4) Predict
        pred, prob_up, last_price = latest_prediction(model, scaler, feat_df, LOOK_BACK, threshold)
        if pred is None:
            print("Not enough rows after feature calc; waiting next bar.")
            time.sleep(2)
            continue
        print(pred)
        ts_str = last_close.strftime("%Y-%m-%d %H:%M")
        decision = "BUY" if pred == 1 else "NO-TRADE"
        print(f"[{ts_str} IST] {SYMBOL}  Prob(UP)={prob_up:.3f}  thr={threshold:.3f}  => {decision}  last={last_price:.2f}")

        # 5) (Optional) Here’s where you’d call your paper/real order functions
        # if pred == 1:
        #     place_paper_buy(SYMBOL, qty, sl, tp)  # integrate later

        # Small pause to avoid tight spin loops
        time.sleep(2)
