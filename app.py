from datetime import datetime
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import requests
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
SENT_ALERTS_FILE = Path("sent_alerts.json")

SYMBOLS = [
    "RELIANCE.NS", "HDFCBANK.NS", "BHARTIARTL.NS", "ICICIBANK.NS", "SBIN.NS",
    "TCS.NS", "BAJFINANCE.NS", "LT.NS", "SUNPHARMA.NS", "KOTAKBANK.NS",
    "HINDUNILVR.NS", "INFY.NS", "AXISBANK.NS", "TITAN.NS", "ADANIPORTS.NS",
    "M&M.NS", "MARUTI.NS", "HCLTECH.NS", "ITC.NS", "NTPC.NS",
]

TIMEFRAME_MAP = {
    "1D": ("1d", None, "max"),
    "1h": ("60m", None, "730d"),
    "15m": ("15m", None, "60d"),
}

NEAR_CMP_PCT = float(os.getenv("ALERT_NEAR_CMP_PCT", "1.5"))
IMPULSE_MIN_ATR = float(os.getenv("IMPULSE_MIN_ATR", "0.80"))
LEG_OUT_MIN_ATR = float(os.getenv("LEG_OUT_MIN_ATR", "1.35"))
LEG_OUT_BODY_RATIO = float(os.getenv("LEG_OUT_BODY_RATIO", "0.65"))
LEG_OUT_VS_LEG_IN = float(os.getenv("LEG_OUT_VS_LEG_IN", "1.15"))
MAX_ZONE_WIDTH_PCT = float(os.getenv("MAX_ZONE_WIDTH_PCT", "4.5"))


def load_sent_alerts() -> set[str]:
  if not SENT_ALERTS_FILE.exists():
    return set()
  try:
    data = json.loads(SENT_ALERTS_FILE.read_text(encoding="utf-8"))
    if isinstance(data, list):
      return set(str(x) for x in data)
    if isinstance(data, dict) and isinstance(data.get("sent"), list):
      return set(str(x) for x in data["sent"])
  except Exception:
    pass
  return set()


def save_sent_alerts(sent: set[str]) -> None:
  SENT_ALERTS_FILE.write_text(
      json.dumps(sorted(sent), indent=2, ensure_ascii=False),
      encoding="utf-8",
  )


def fetch_ohlc(symbol: str, tf_label: str) -> pd.DataFrame:
  yf_interval, resample_rule, period = TIMEFRAME_MAP[tf_label]
  try:
    df = yf.download(
        symbol,
        period=period,
        interval=yf_interval,
        progress=False,
        auto_adjust=False,
        threads=False,
    )
    if (df is None or df.empty or len(df) < 120) and yf_interval == "1d":
      tkr_df = yf.Ticker(symbol).history(period="max", interval="1d", auto_adjust=False)
      if tkr_df is not None and not tkr_df.empty and len(tkr_df) > len(df if df is not None else []):
        df = tkr_df
  except Exception:
    return pd.DataFrame()

  if df is None or df.empty:
    return pd.DataFrame()
  if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
  needed = [c for c in ["Open", "High", "Low", "Close"] if c in df.columns]
  if len(needed) < 4:
    return pd.DataFrame()
  df = df.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
  if df.index.tzinfo is not None:
    df.index = df.index.tz_convert(IST)
  if resample_rule:
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    df = df.resample(resample_rule, origin="start_day").agg(agg).dropna(subset=["Open", "High", "Low", "Close"])
  return df


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
  tr = pd.concat(
      [
          df["High"] - df["Low"],
          (df["High"] - df["Close"].shift(1)).abs(),
          (df["Low"] - df["Close"].shift(1)).abs(),
      ],
      axis=1,
  ).max(axis=1)
  return tr.rolling(period).mean()


def _is_zone_fresh(
    df: pd.DataFrame,
    start_idx: int,
    zone_type: str,
    proximal: float,
    distal: float,
    cur_price: float,
) -> bool:
  future = df.iloc[start_idx + 1 :]
  if future.empty:
    return True
  tol = max(abs(proximal) * 1e-4, 1e-6)
  if zone_type == "Supply":
    return (not bool((future["High"] >= (proximal - tol)).any())) and (cur_price < (distal - tol))
  return (not bool((future["Low"] <= (proximal + tol)).any())) and (cur_price > (distal + tol))
