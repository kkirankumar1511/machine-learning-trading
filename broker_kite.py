# broker_kite.py
from dataclasses import dataclass
import uuid
import time

@dataclass
class Order:
    order_id: str
    symbol: str
    side: str
    qty: int
    entry: float
    sl: float
    tp: float
    status: str = "OPEN"

class BaseBroker:
    def place_market_buy(self, symbol: str, qty: int, sl: float, tp: float) -> Order:
        raise NotImplementedError
    def flatten_position(self, symbol: str) -> bool:
        raise NotImplementedError
    def has_open_position(self, symbol: str) -> bool:
        raise NotImplementedError
    def get_open_position(self, symbol: str) -> Order | None:
        raise NotImplementedError

class PaperKiteBroker(BaseBroker):
    """
    Zerodha-like paper broker:
    - keeps a single long position per symbol in memory
    - logs actions; no real orders sent
    """
    def __init__(self):
        self.positions: dict[str, Order] = {}

    def place_market_buy(self, symbol: str, qty: int, sl: float, tp: float) -> Order:
        if symbol in self.positions and self.positions[symbol].status == "OPEN":
            print(f"[PAPER] Position already open for {symbol}. Skipping buy.")
            return self.positions[symbol]
        oid = f"SIM-{uuid.uuid4().hex[:10].upper()}"
        # entry price is set by caller (last HA_close); broker just records it
        entry = None  # filled by caller after creating Order
        order = Order(order_id=oid, symbol=symbol, side="BUY", qty=qty, entry=0.0, sl=sl, tp=tp)
        self.positions[symbol] = order
        print(f"[PAPER] BUY {symbol} x{qty} @MKT | SL={sl:.2f} | TP={tp:.2f} | id={oid}")
        return order

    def update_entry_price(self, symbol: str, price: float):
        if symbol in self.positions:
            self.positions[symbol].entry = float(price)

    def flatten_position(self, symbol: str) -> bool:
        if symbol in self.positions and self.positions[symbol].status == "OPEN":
            self.positions[symbol].status = "CLOSED"
            print(f"[PAPER] FLATTEN {symbol} (id={self.positions[symbol].order_id})")
            return True
        print(f"[PAPER] No open position to flatten for {symbol}")
        return False

    def has_open_position(self, symbol: str) -> bool:
        return symbol in self.positions and self.positions[symbol].status == "OPEN"

    def get_open_position(self, symbol: str) -> Order | None:
        return self.positions.get(symbol, None)


# class KiteRealBroker(BaseBroker):
#     def __init__(self, api_key: str, access_token: str):
#         self.kite = KiteConnect(api_key=api_key)
#         self.kite.set_access_token(access_token)
#
#     def place_market_buy(self, symbol: str, qty: int, sl: float, tp: float) -> Order:
#         # Example: NSE equity; adjust exchange/product/variety as needed.
#         # order_id = self.kite.place_order(
#         #     variety=self.kite.VARIETY_REGULAR,
#         #     exchange="NSE",
#         #     tradingsymbol=symbol,  # e.g., "RELIANCE"
#         #     transaction_type=self.kite.TRANSACTION_TYPE_BUY,
#         #     quantity=qty,
#         #     order_type=self.kite.ORDER_TYPE_MARKET,
#         #     product=self.kite.PRODUCT_MIS,  # intraday
#         # )
#         # For safety, we won’t place real orders here.
#         raise NotImplementedError("Real Kite trading is disabled in this template.")
#
#     def flatten_position(self, symbol: str) -> bool:
#         # Fetch positions -> place sell order for open qty
#         raise NotImplementedError
#
#     def has_open_position(self, symbol: str) -> bool:
#         raise NotImplementedError
#
#     def get_open_position(self, symbol: str) -> Order | None:
#         raise NotImplementedError