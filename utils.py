def get_instrument_token(instrument_token_list, instrument):
    token = instrument_token_list[(instrument_token_list['tradingsymbol'] == instrument) & (
            instrument_token_list['exchange'] == "NSE")]['instrument_token'].values[0]
    return token