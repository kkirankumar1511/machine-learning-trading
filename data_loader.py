import pandas as pd
from kiteconnect import KiteConnect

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

def get_kite_client(api_key, access_token):
    # 1. Create the checksum
    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(access_token)
    return kite

def get_instrument_tokens(kite: KiteConnect):
    instruments = kite.instruments()
    df = pd.DataFrame(instruments)
    return df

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


