from datetime import datetime, timedelta

import pandas as pd
import pytz
from kiteconnect import KiteConnect

IST = pytz.timezone("Asia/Kolkata")

def now_ist():
    return datetime.now(tz=IST)

def load_from_kite(kite: KiteConnect, instrument_token: int, from_date: str, to_date: str, interval: str = "day"):
    """
    from_date and to_date in 'YYYY-MM-DD' strings
    """
   # print(kite.profile())
    data = kite.historical_data(instrument_token, from_date, to_date, interval)
    df = pd.DataFrame(data)
    # API returns 'date','open','high','low','close','volume'
    df['date'] = pd.to_datetime(df['date'])
   # df = add_technical_indicators(df)
    return df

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


def get_kite_client(api_key, access_token):
    # 1. Create the checksum
    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(access_token)
    return kite

def get_instrument_tokens(kite: KiteConnect):
    instruments = kite.instruments()
    df = pd.DataFrame(instruments)
    return df

def csv_loader(path):
    df = pd.read_csv(path)
    return df


