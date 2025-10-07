import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
from data_loader import get_kite_client
from config import load_config
from data_loader import load_from_kite, calculate_heikin_ashi
from instrument_token import InstrumentTokenManager
from utils import get_instrument_token
from features import add_technical_indicators
from training_agent import train_model_new
instrument_token_manager = InstrumentTokenManager()


if __name__ == "__main__":
    cfg = load_config()
    if cfg['data']['load_instrument']:
        instrument_token_manager.set_instrument_tokens()

    kite_cfg = cfg['kite']
    kite = get_kite_client(kite_cfg['api_key'], kite_cfg['access_token'])
    instrument_token_list = instrument_token_manager.get_instrument_tokens()

    if instrument_token_list is not None:
        instrument_token = get_instrument_token(instrument_token_list, "BAJFINANCE")
        ohcl_df = load_from_kite(kite, instrument_token, '2025-07-06', '2025-10-07', interval="15minute")
        ha_df = calculate_heikin_ashi(ohcl_df)
        ha_df = add_technical_indicators(ha_df)
        train_model_new(ha_df)
    else:
        print("instrument token is not loaded")


