# trade_eval.py  (replacement for evaluate_trades_on_test)
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from datetime import time as dtime, timezone, timedelta, datetime
import pytz

from config import load_config

IST_TZ = pytz.timezone("Asia/Kolkata")

def _detect_price_columns(df: pd.DataFrame):
    ha = {"close": "HA_close", "high": "HA_high", "low": "HA_low"}
    ohlc = {"close": "Close", "high": "High", "low": "Low"}
    if all(c in df.columns for c in ha.values()):
        return ha["close"], ha["high"], ha["low"]
    if all(c in df.columns for c in ohlc.values()):
        return ohlc["close"], ohlc["high"], ohlc["low"]
    # try lowercase fallback
    lowers = {c.lower(): c for c in df.columns}
    if all(k in lowers for k in ["close","high","low"]):
        return lowers["close"], lowers["high"], lowers["low"]
    raise ValueError("Need HA_* or (Close, High, Low) columns.")

def _to_ist_str(ts):
    if isinstance(ts, pd.Timestamp):
        t = ts
        if t.tzinfo is None:
            t = t.tz_localize(IST_TZ)
        else:
            t = t.tz_convert(IST_TZ)
        return t.strftime("%Y-%m-%d %H:%M:%S %Z")
    try:
        t = pd.to_datetime(ts, errors="coerce")
        if pd.isna(t): return str(ts)
        t = t.tz_localize(IST_TZ) if t.tzinfo is None else t.tz_convert(IST_TZ)
        return t.strftime("%Y-%m-%d %H:%M:%S %Z")
    except Exception:
        return str(ts)

def _get_ts_series(df: pd.DataFrame, ts_col: str | None):
    """Return a tz-naive DatetimeIndex and a tz-aware IST series for human logs."""
    if ts_col and ts_col in df.columns:
        ts = pd.to_datetime(df[ts_col], errors="coerce", utc=True)
        ts_ist = ts.dt.tz_convert(IST_TZ)
        # modeling uses tz-naive
        idx = ts_ist.tz_localize(None)
        return idx, ts_ist
    # else use index
    if pd.api.types.is_datetime64_any_dtype(df.index):
        idx = pd.DatetimeIndex(df.index)
        ts_ist = (idx.tz_localize(IST_TZ) if idx.tz is None else idx.tz_convert(IST_TZ))
        return idx.tz_localize(None), ts_ist
    # fallback: numeric — make a synthetic timeline (no timezone info)
    raise ValueError("Evaluator needs a datetime index or a datetime column (ts_col).")

def annotate_portfolio_values(
    trades_df: pd.DataFrame,
    starting_equity: float = 100_000.0,
    risk_pct: float = 0.005,
    lot_size: int = 1,
) -> pd.DataFrame:
    """
    Adds per-trade portfolio columns:
      - equity_before: equity just before taking the trade
      - risk_amount: equity_before * risk_pct
      - qty_est: integer qty such that qty_est * stop_dist ≈ risk_amount (lower bounded by lot_size)
      - pnl_R: trade R-multiple (already present as 'R'; copied for clarity)
      - pnl_abs: pnl_R * risk_amount
      - equity_after: equity_before + pnl_abs
      - cum_return: equity_after / starting_equity - 1
    Assumes one position at a time (your evaluator enforces it).
    """
    if trades_df is None or trades_df.empty:
        # still add blank columns so schema is consistent
        for col in ["equity_before", "risk_amount", "qty_est", "pnl_R", "pnl_abs", "equity_after", "cum_return"]:
            trades_df[col] = []
        return trades_df

    # Work on a copy sorted by entry time
    df = trades_df.sort_values("entry_time").reset_index(drop=True).copy()

    equity = float(starting_equity)
    equities_before, equities_after = [], []
    risk_amounts, qtys, pnl_abs_list, pnl_R_list = [], [], [], []

    for i, row in df.iterrows():
        stop_dist = float(row.get("stop_dist", np.nan))
        r_mult    = float(row.get("R", 0.0))
        equity_before = equity

        # If stop_dist is missing/invalid, fall back to fixed notional risk
        if np.isnan(stop_dist) or stop_dist <= 0:
            risk_amount = equity_before * risk_pct
            qty_est = lot_size
        else:
            risk_amount = equity_before * risk_pct
            qty_est = max(lot_size, int(risk_amount // stop_dist))  # integer sizing, conservative

            # Recompute risk_amount from integer qty so pnl math is internally consistent
            risk_amount = qty_est * stop_dist

        pnl_abs = r_mult * risk_amount
        equity_after = equity_before + pnl_abs

        equities_before.append(round(equity_before, 2))
        equities_after.append(round(equity_after, 2))
        risk_amounts.append(round(risk_amount, 2))
        qtys.append(int(qty_est))
        pnl_abs_list.append(round(pnl_abs, 2))
        pnl_R_list.append(r_mult)

        equity = equity_after  # step forward

    df["equity_before"] = equities_before
    df["risk_amount"]   = risk_amounts
    df["qty_est"]       = qtys
    df["pnl_R"]         = pnl_R_list
    df["pnl_abs"]       = pnl_abs_list
    df["equity_after"]  = equities_after
    df["cum_return"]    = (df["equity_after"] / starting_equity) - 1.0

    return df


def evaluate_trades_on_test(
    combined_test_df: pd.DataFrame,
    test_seq_end_idx,                 # labels aligning with testX/testY
    preds: np.ndarray,                # 0/1
    out_dir: str,
    fold_id: str,
    atr_col: str = "ATR14",
    atr_mult_sl: float = 1.5,
    r_mult_tp: float = 2.0,
    max_holding_bars: int = 12,
    sl_first_if_same_bar: bool = True,
    ts_col: str | None = None,
    # entry/management
    entry_mode: str = "breakout",     # "close" or "breakout"
    breakout_buffer: float = 0.0005,  # 5 bps above signal high
    use_breakeven: bool = True,
    be_trigger_R: float = 1.0,
    use_trailing_atr: bool = True,
    trail_trigger_R: float = 1.5,
    trail_atr_mult: float = 1.0,
    # NEW: position policy
    single_position: bool = True,     # enforce 1 active position at a time
    square_off_time_ist: str = "15:00",  # force exit at/before 15:00 IST same day
    write_csv:bool = False
):
    """
    Single-position evaluator:
      - processes signals chronologically;
      - if a trade is open, it won't open another until the first exits;
      - exits at TP/SL/management or square-off (15:00 IST same day).
    """
    price_col, high_col, low_col = _detect_price_columns(combined_test_df)

    # timestamps
    idx_naive, ts_ist = _get_ts_series(combined_test_df, ts_col)
    df = combined_test_df.copy()
    df.index = idx_naive  # tz-naive for arithmetic
    preds = np.asarray(preds, dtype=int).ravel()

    # map labels to absolute positions
    pos_arr = df.index.get_indexer(test_seq_end_idx)
    if (pos_arr < 0).any():
        raise ValueError("Some test_seq_end_idx not found in combined_test_df.index")

    # parse square-off time
    hh, mm = map(int, square_off_time_ist.split(":"))
    square_off_t = dtime(hour=hh, minute=mm)

    rows = []
    cursor = 0  # earliest bar index where we can consider a new entry
    for i, sig_pos in enumerate(pos_arr):
        if preds[i] != 1:
            continue
        if single_position and sig_pos < cursor:
            # still inside an open trade's interval; skip this signal
            continue

        # ---------- build signal context ----------
        sig_ts_naive = df.index[sig_pos]
        sig_ts_ist   = ts_ist[sig_pos]
        sig_date_ist = sig_ts_ist.date()

        # determine square-off absolute position for THIS entry day
        # find first bar on or after 15:00 IST same day; if none, use last bar of that day
        so_pos = None
        for k in range(sig_pos, len(df)):
            k_date = ts_ist[k].date()
            k_time = ts_ist[k].timetz()
            if k_date != sig_date_ist:
                break  # next day; stop scanning
            if k_time >= dtime(hour=hh, minute=mm, tzinfo=IST_TZ):
                so_pos = k
                break
        if so_pos is None:
            # last bar of the same day
            last_same_day = sig_pos
            for k in range(sig_pos, len(df)):
                if ts_ist[k].date() == sig_date_ist:
                    last_same_day = k
                else:
                    break
            so_pos = last_same_day

        # ---------- entry logic ----------
        # default: "close" = fill at signal bar close
        entry_pos = sig_pos
        entry_px  = float(df[price_col].iloc[sig_pos])
        sig_high  = float(df[high_col].iloc[sig_pos])

        if entry_mode == "breakout":
            if sig_pos + 1 >= len(df):
                continue
            trigger = sig_high * (1.0 + breakout_buffer)
            nb_high = float(df[high_col].iloc[sig_pos + 1])
            # only enter if breakout occurs on next bar, capped by square-off
            if (sig_pos + 1) > so_pos or nb_high < trigger:
                # either no time to enter before square-off, or no breakout -> skip
                continue
            entry_pos = sig_pos + 1
            entry_px  = trigger  # conservative fill near trigger

        # position sizing context
        atr_val   = float(df[atr_col].iloc[entry_pos]) if atr_col in df.columns else np.nan
        stop_dist = (atr_mult_sl * atr_val) if (not np.isnan(atr_val) and atr_val > 0) else 0.01 * entry_px
        sl_px     = entry_px - stop_dist
        tp_px     = entry_px + r_mult_tp * stop_dist

        # ---------- simulate forward until exit (TP/SL) or square-off ----------
        exit_reason = "SquareOff"
        exit_pos = so_pos
        exit_px  = float(df[price_col].iloc[exit_pos])
        be_active = False
        trail_active = False
        best_price = entry_px

        # earliest we can scan forward; also respect max_holding_bars cap
        max_pos = min(entry_pos + max_holding_bars, so_pos)

        for k in range(entry_pos + 1, max_pos + 1):
            bar_high = float(df[high_col].iloc[k])
            bar_low  = float(df[low_col].iloc[k])

            # management
            best_price = max(best_price, bar_high)

            if use_breakeven and not be_active:
                if (best_price - entry_px) >= be_trigger_R * stop_dist:
                    sl_px = entry_px
                    be_active = True

            if use_trailing_atr and not trail_active:
                if (best_price - entry_px) >= trail_trigger_R * stop_dist:
                    trail_active = True

            if trail_active and not np.isnan(atr_val) and atr_val > 0:
                trail_sl = best_price - trail_atr_mult * atr_val
                sl_px = max(sl_px, trail_sl)

            hit_tp = bar_high >= tp_px
            hit_sl = bar_low  <= sl_px

            if hit_tp and hit_sl:
                exit_reason = "SL" if sl_first_if_same_bar else "TP"
                exit_px = sl_px if sl_first_if_same_bar else tp_px
                exit_pos = k
                break
            elif hit_tp:
                exit_reason = "TP"
                exit_px = tp_px
                exit_pos = k
                break
            elif hit_sl:
                exit_reason = "SL"
                exit_px = sl_px
                exit_pos = k
                break
        # if we didn’t break, exit remains SquareOff at exit_pos=so_pos

        # ---------- record trade ----------
        sig_ts_obj   = df.index[sig_pos]
        entry_ts_obj = df.index[entry_pos]
        exit_ts_obj  = df.index[exit_pos]
        R = (exit_px - entry_px) / max(stop_dist, 1e-12)

        rows.append({
            "signal_time": sig_ts_obj,
            "signal_time_ist": _to_ist_str(ts_ist[sig_pos]),
            "entry_time": entry_ts_obj,
            "entry_time_ist": _to_ist_str(ts_ist[entry_pos]),
            "exit_time": exit_ts_obj,
            "exit_time_ist": _to_ist_str(ts_ist[exit_pos]),
            "holding_duration_min": (exit_ts_obj - entry_ts_obj).total_seconds() / 60.0,

            "entry_price": round(entry_px, 4),
            "exit_price": round(exit_px, 4),
            "atr": round(atr_val, 6) if not np.isnan(atr_val) else None,
            "stop_dist": round(stop_dist, 6),
            "sl": round(sl_px, 4),
            "tp": round(tp_px, 4),

            "be_active": be_active,
            "trail_active": trail_active,
            "outcome": exit_reason,     # TP / SL / SquareOff
            "R": round(R, 4),
        })

        # move cursor past this trade’s exit so no overlapping positions
        cursor = exit_pos + 1

    # --------- summarize & write CSV ----------
    trades = pd.DataFrame(rows)

    csv_path = None
    if trades.empty:
        cols = ["signal_time", "signal_time_ist", "entry_time", "entry_time_ist", "exit_time", "exit_time_ist",
                "holding_duration_min", "entry_price", "exit_price", "atr", "stop_dist", "sl", "tp",
                "be_active", "trail_active", "outcome", "R", "fold_id", "instrument", "timeframe"]
        trades = pd.DataFrame(columns=cols)
    else:
        # ensure cols exist before returning
        for c in ["fold_id", "instrument", "timeframe"]:
            if c not in trades.columns:
                trades[c] = None

    if write_csv:
        from pathlib import Path
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        csv_path = str(Path(out_dir) / f"{fold_id}_trade_log.csv")
        trades.to_csv(csv_path, index=False)
        print(f"[TRADELOG] Saved {len(trades)} rows -> {csv_path}")

    tp = int((trades["outcome"] == "TP").sum())
    sl = int((trades["outcome"] == "SL").sum())
    exp = int((trades["outcome"] == "SquareOff").sum())
    win = tp / max(len(trades), 1)
    avgR = float(trades["R"].mean())
    medR = float(trades["R"].median())
    summary = {"n_trades": int(len(trades)), "tp": tp, "sl": sl, "expired": exp,
               "win_rate": round(win, 4), "avg_R": round(avgR, 4), "median_R": round(medR, 4)}
    return summary, trades, csv_path


def write_trade_csv(all_trades_rows,OUT_DIR,instrument,timeframe:str="15m"):
    cfg = load_config()
    # ---- Write ONE combined trades CSV ----
    if all_trades_rows:
        all_trades = pd.concat(all_trades_rows, ignore_index=True)

        # >>> NEW: annotate portfolio values <<<
        # (pull defaults from cfg if present; otherwise use sensible defaults)
        risk_cfg = cfg.get("risk", {})
        starting_equity = float(risk_cfg.get("starting_equity_rs", 100000.0))
        risk_pct = float(risk_cfg.get("risk_pct", 0.005))
        lot_size = int(risk_cfg.get("lot_size", 1))

        # Ensure proper order by time before simulating equity
        if "entry_time" in all_trades.columns:
            all_trades["entry_time"] = pd.to_datetime(all_trades["entry_time"], errors="coerce")
            all_trades = all_trades.sort_values("entry_time").reset_index(drop=True)

        all_trades = annotate_portfolio_values(
            all_trades,
            starting_equity=starting_equity,
            risk_pct=risk_pct,
            lot_size=lot_size,
        )
        one_csv = os.path.join(OUT_DIR, f"trades_all_{instrument}_{timeframe}.csv")
        all_trades.to_csv(one_csv, index=False)
        print(f"[TRADELOG] Combined {len(all_trades)} trades -> {one_csv}")

        # (Optional) quick summary to console
        final_equity = float(all_trades["equity_after"].iloc[-1]) if len(all_trades) else starting_equity
        print(f"[PORTFOLIO] start={starting_equity:.2f}  end={final_equity:.2f}  "
              f"return={(final_equity / starting_equity - 1):.2%}")
    else:
        print("[TRADELOG] No trades generated across folds; no combined CSV written.")
