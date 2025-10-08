import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import pickle
import joblib


def get_instrument_token(instrument_token_list, instrument):
    token = instrument_token_list[(instrument_token_list['tradingsymbol'] == instrument) & (
            instrument_token_list['exchange'] == "NSE")]['instrument_token'].values[0]
    return token

def _ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)

def _date_str(idx_value) -> str:
    """
    Safely convert datetime / pandas Timestamp / numeric index to date string.
    """
    import pandas as pd, datetime
    if isinstance(idx_value, (int, float)):
        # Likely a numeric index → just return as string
        return str(idx_value)
    if isinstance(idx_value, (datetime.datetime, datetime.date)):
        return idx_value.strftime("%Y-%m-%d")
    if isinstance(idx_value, pd.Timestamp):
        return idx_value.to_pydatetime().strftime("%Y-%m-%d")
    # Fallback
    try:
        return str(idx_value)
    except Exception:
        return "NA"


def save_threshold(thr: float, path: str):
    _ensure_dir(str(Path(path).parent))
    with open(path, "w") as f:
        f.write(f"{float(thr):.10f}")

def save_json(obj: dict, path: str):
    _ensure_dir(str(Path(path).parent))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)

def save_model(model, filepath):
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    model.save(filepath)
    print(f"Model saved to {filepath}")

def save_scaler(scaler, filepath):
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "wb") as f:
        pickle.dump(scaler, f)
    print(f"Scaler saved to {filepath}")

def artifacts_dir(instrument: str, timeframe: str = "15m", root: str = "artifacts", candle_type: str = "candle") -> Path:
    return Path(root) / instrument.replace("/", "_") / timeframe / candle_type

def load_final_artifacts(art_dir: Path):
    """
    Load final model, scaler and threshold.
    Prefers local final threshold; falls back to median from CV; then to 0.5.
    """
    model_p   = art_dir / "final_model.keras"
    scaler_p  = art_dir / "final_scaler.pkl"
    thr_local = art_dir / "final_threshold_local.txt"
    thr_med   = art_dir / "final_threshold_median.txt"
    summary_p = art_dir / "summary.json"

    if not model_p.exists() or not scaler_p.exists():
        return None, None, None

    model = tf.keras.models.load_model(model_p, compile=False)
    with open(scaler_p, "rb") as f:
        scaler = pickle.load(f)

    threshold = None
    if thr_local.exists():
        threshold = float(thr_local.read_text().strip())
    elif thr_med.exists():
        threshold = float(thr_med.read_text().strip())
    elif summary_p.exists():
        import json
        s = json.loads(summary_p.read_text())
        threshold = float(s.get("median_threshold", 0.5))
    else:
        threshold = 0.5

    return model, scaler, threshold

def ensure_datetime_index(df: pd.DataFrame,
                          prefer_tz: str | None = "Asia/Kolkata",
                          epoch_index_unit: str | None = None) -> pd.DataFrame:
    """
    Ensure df has a tz-naive DatetimeIndex suitable for numpy/sklearn.
    - If index already datetime: convert to prefer_tz (if tz-aware or if utc), then drop tz.
    - Else try a datetime-like column: ['datetime','date','timestamp',...]
    - Else try integer epoch index (ns/us/ms/s) (auto or forced via epoch_index_unit).
    - Returns df with sorted, tz-naive DatetimeIndex.
    """
    d = df.copy()

    # 1) Index already datetime-like?
    if pd.api.types.is_datetime64_any_dtype(d.index):
        idx = pd.DatetimeIndex(d.index)
        # If tz-aware, convert to prefer_tz then remove tz; if tz-naive, just keep as-is
        if idx.tz is not None:
            if prefer_tz is not None:
                idx = idx.tz_convert(prefer_tz)
            else:
                idx = idx.tz_convert("UTC")
            idx = idx.tz_localize(None)  # <- make tz-naive for sklearn/numpy
        d.index = idx
        return d.sort_index()

    # 2) Look for a datetime column
    cand_cols = ["datetime", "date", "timestamp", "Datetime", "Date", "Timestamp"]
    for c in cand_cols:
        if c in d.columns:
            ts = pd.to_datetime(d[c], errors="coerce", utc=True)  # parse as UTC first
            # If you prefer IST internally, convert then drop tz:
            if prefer_tz is not None:
                ts = ts.dt.tz_convert(prefer_tz)
            # Drop tz so numpy/sklearn won't choke
            ts = ts.dt.tz_localize(None)
            d = d.loc[ts.notna()].copy()
            d.index = ts[ts.notna()]
            d = d.drop(columns=[c])
            return d.sort_index()

    # 3) Try integer epoch index (auto-detect unit)
    if pd.api.types.is_integer_dtype(d.index):
        vals = d.index.values.astype("int64")
        unit_order = (
            [epoch_index_unit] if epoch_index_unit in {"ns","us","ms","s"} else ["ns","us","ms","s"]
        )
        for unit in unit_order:
            try:
                ts = pd.to_datetime(vals, unit=unit, errors="coerce", utc=True)
                if ts.notna().any():
                    if prefer_tz is not None:
                        ts = ts.tz_convert(prefer_tz)
                    ts = ts.tz_localize(None)
                    d.index = ts
                    return d.sort_index()
            except Exception:
                continue

    raise ValueError(
        "ensure_datetime_index: could not create a DatetimeIndex. "
        "Provide a datetime column or an epoch index (ns/us/ms/s)."
    )
