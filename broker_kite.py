# broker_kite.py
from dataclasses import dataclass
import uuid
import time

class PaperPosition:
    def __init__(self):
        self.is_open = False
        self.entry   = None
        self.qty     = 0
        self.sl      = None
        self.tp      = None
        self.open_time = None

def atr_sizing(last_price: float, atr: float, equity_rs=100000.0, risk_pct=0.005, atr_mult_sl=1.5, r_mult_tp=2.0, lot_size=1):
    if atr is None or np.isnan(atr) or atr <= 0:
        stop_dist = 0.01 * last_price
    else:
        stop_dist = atr_mult_sl * atr
    risk_amount = equity_rs * risk_pct
    qty = max(lot_size, int(risk_amount // stop_dist))
    sl = last_price - stop_dist
    tp = last_price + r_mult_tp * stop_dist
    return qty, sl, tp

def manage_exit(pos: PaperPosition, last_price: float, sym: str):
    if not pos.is_open:
        return False
    if last_price <= pos.sl:
        print(f"[EXIT] {sym}: Stop hit @ {last_price:.2f} (SL {pos.sl:.2f})")
        pos.is_open = False
        return True
    if last_price >= pos.tp:
        print(f"[EXIT] {sym}: Target hit @ {last_price:.2f} (TP {pos.tp:.2f})")
        pos.is_open = False
        return True
    return False