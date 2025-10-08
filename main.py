import os

from broker_kite import PaperPosition, atr_sizing, manage_exit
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


from data_loader import get_kite_client, csv_loader, fetch_recent_from_kite
from config import load_config
from data_loader import load_from_kite
from instrument_token import InstrumentTokenManager
from utils import get_instrument_token, artifacts_dir, load_final_artifacts
from features import add_technical_indicators, build_features, build_features_for_ha
from training_agent import train_model_new, ensure_artifacts_for_symbols  # your upgraded function that saves final artifacts

# ---------- Live predict helpers ----------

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
    SYMBOLS = instrumentDf['Symbol']

    instrument_token_list = instrument_token_manager.get_instrument_tokens()
    instrument_tokens_map = {sym: get_instrument_token(instrument_token_list, sym) for sym in SYMBOLS}

    # ----- Consistent params (match your training_agent) -----
    TIMEFRAME_STR   = cfg.get('training', {}).get('timeframe', "15m")           # for selected TIMEFRAME
    KITE_INTERVAL   = cfg.get('training', {}).get('interval', "15minute")       # Kite API interval name
    LOOK_BACK       = cfg.get('training', {}).get('look_back', 90)  # keep in sync with training
    candle_type = cfg['data'].get("candle_type", "candle")
    ensure_artifacts_for_symbols(kite, instrument_tokens_map, SYMBOLS, LOOK_BACK, KITE_INTERVAL, cfg, TIMEFRAME_STR,candle_type)

    # Pre-load artifacts in memory (faster in the loop)
    per_symbol = {}
    for sym in SYMBOLS:
        art_dir = artifacts_dir(sym, TIMEFRAME_STR, root="artifacts",candle_type=candle_type)
        model, scaler, threshold = load_final_artifacts(art_dir)
        if model is None or scaler is None or threshold is None:
            print(f"[WARN] {sym}: missing artifacts; will skip in loop.")
            continue
        per_symbol[sym] = {
            "model": model,
            "scaler": scaler,
            "threshold": threshold,
            "pos": PaperPosition()
        }

    if not per_symbol:
        print("No symbols with loaded artifacts. Exiting.")
        raise SystemExit(1)

    # Live loop — on each bar close, scan all symbols
    last_close = None
    print(f"\nStarting LIVE loop for {len(per_symbol)} symbols at interval={KITE_INTERVAL}…\n")
    while True:
        last_close = wait_for_next_close(
            last_close)  # works for both 5m/15m if boundaries align; adjust if you have a separate 5m waiter

        ts_str = last_close.strftime("%Y-%m-%d %H:%M")
        # Iterate all symbols each bar
        for sym, stuff in per_symbol.items():
            token = instrument_tokens_map.get(sym)
            if token is None:
                continue

            # Fetch enough history for features + lookback
            raw = fetch_recent_from_kite(kite, token, days=30, interval=KITE_INTERVAL)
            if raw is None or len(raw) < LOOK_BACK + 100:
                print(f"[{ts_str}] {sym}: insufficient rows.")
                continue
            if candle_type == "ha":
                feat_df = build_features_for_ha(raw)
            else:
                feat_df = build_features(raw)

            pred, prob_up, last_price = latest_prediction(
                stuff["model"], stuff["scaler"], feat_df, LOOK_BACK, stuff["threshold"]
            )
            if pred is None:
                print(f"[{ts_str}] {sym}: not enough rows after features.")
                continue

            # Manage exits first
            atr_val = float(feat_df["ATR14"].iloc[-1]) if "ATR14" in feat_df.columns else np.nan
            if stuff["pos"].is_open:
                closed = manage_exit(stuff["pos"], last_price, sym)
                if closed:
                    # Position is closed; fall through to consider re-entry next lines
                    pass

            decision = "BUY" if pred == 1 else "NO-TRADE"
            print(
                f"[{ts_str} IST] {sym}  Prob(UP)={prob_up:.3f} thr={stuff['threshold']:.3f} => {decision}  last={last_price:.2f}")

            # Entry rule (paper): BUY on 1, one position at a time
            if pred == 1 and (not stuff["pos"].is_open):
                qty, sl, tp = atr_sizing(last_price, atr_val,
                                         equity_rs=cfg.get("risk", {}).get("equity_rs", 100000.0),
                                         risk_pct=cfg.get("risk", {}).get("risk_pct", 0.005),
                                         atr_mult_sl=cfg.get("risk", {}).get("atr_mult_sl", 1.5),
                                         r_mult_tp=cfg.get("risk", {}).get("r_mult_tp", 2.0),
                                         lot_size=cfg.get("risk", {}).get("lot_size", 1))
                stuff["pos"].is_open = True
                stuff["pos"].entry = last_price
                stuff["pos"].qty = qty
                stuff["pos"].sl = sl
                stuff["pos"].tp = tp
                stuff["pos"].open_time = ts_str
                print(f"[PAPER] BUY {sym} x{qty} @ {last_price:.2f} | SL={sl:.2f} TP={tp:.2f}")

        # Small pause to avoid tight spin
        time.sleep(2)
