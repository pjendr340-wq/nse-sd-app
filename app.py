from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
import streamlit as st
import yfinance as yf


def _body_ratio(row) -> float:
  rng = float(row["High"] - row["Low"])
  if rng <= 0:
    return 0.0
  return abs(float(row["Close"] - row["Open"])) / rng


def _is_green(row) -> bool:
  return float(row["Close"]) > float(row["Open"])


def _is_red(row) -> bool:
  return float(row["Close"]) < float(row["Open"])


def detect_four_sd_patterns(
    df: pd.DataFrame,
    impulse_body_ratio: float = 0.55,
    require_engulf_range: bool = False,
    lookback_candles: int = 50,
) -> list[dict]:
  signals = []
  if df is None or len(df) < 4:
    return signals

  start_idx = max(2, len(df) - lookback_candles)

  for i in range(start_idx, len(df)):
    c1, c2, c3 = df.iloc[i - 2], df.iloc[i - 1], df.iloc[i]

    c1_h, c1_l = float(c1["High"]), float(c1["Low"])
    c2_h, c2_l = float(c2["High"]), float(c2["Low"])
    c3_h, c3_l = float(c3["High"]), float(c3["Low"])

    c1_rng = c1_h - c1_l
    c2_rng = c2_h - c2_l
    c3_rng = c3_h - c3_l

    if c1_rng <= 0 or c2_rng <= 0 or c3_rng <= 0:
      continue

    # मधली कॅन्डल पहिल्यापेक्षा बारीक, तिसरी पहिल्यापेक्षा मोठी
    c2_smaller = c2_rng < c1_rng
    c3_larger = c3_rng > c1_rng
    if require_engulf_range:
      c3_larger = c3_larger and (c3_h >= c1_h) and (c3_l <= c1_l)

    if not (c2_smaller and c3_larger):
      continue

    c1_imp = _body_ratio(c1) >= impulse_body_ratio
    c3_imp = _body_ratio(c3) >= impulse_body_ratio

    ts = df.index[i]
    ts_str = ts.strftime("%Y-%m-%d %H:%M") if hasattr(ts, "strftime") else str(ts)

    # 1. RBD (Supply Reversal): Green -> Red (small) -> Strong Red (large)
    if (
        _is_green(c1)
        and _is_red(c2)
        and _is_red(c3)
        and c3_imp
        and (float(c3["Close"]) < c1_l)
    ):
      signals.append({
          "time": ts_str,
          "type": "Supply",
          "pattern": "RBD",
          "proximal": round(max(float(c2["Open"]), float(c2["Close"])), 2),
          "distal": round(max(c1_h, c2_h), 2),
      })

    # 2. DBR (Demand Reversal): Red -> Green (small) -> Strong Green (large)
    if (
        _is_red(c1)
        and _is_green(c2)
        and _is_green(c3)
        and c3_imp
        and (float(c3["Close"]) > c1_h)
    ):
      signals.append({
          "time": ts_str,
          "type": "Demand",
          "pattern": "DBR",
          "proximal": round(min(float(c2["Open"]), float(c2["Close"])), 2),
          "distal": round(min(c1_l, c2_l), 2),
      })

    # 3. DBD (Supply Continuation): Strong Red -> Green (small) -> Strong Red (large)
    if _is_red(c1) and c1_imp and _is_green(c2) and _is_red(c3) and c3_imp:
      signals.append({
          "time": ts_str,
          "type": "Supply",
          "pattern": "DBD",
          "proximal": round(max(float(c2["Open"]), float(c2["Close"])), 2),
          "distal": round(max(c1_h, c2_h), 2),
      })

    # 4. RBR (Demand Continuation): Strong Green -> Red (small) -> Strong Green (large)
    if _is_green(c1) and c1_imp and _is_red(c2) and _is_green(c3) and c3_imp:
      signals.append({
          "time": ts_str,
          "type": "Demand",
          "pattern": "RBR",
          "proximal": round(min(float(c2["Open"]), float(c2["Close"])), 2),
          "distal": round(min(c1_l, c2_l), 2),
      })

  return signals


st.set_page_config(page_title="NSE S&D 4-Pattern Scanner", layout="wide")
st.title("NSE Supply & Demand Scanner — RBD, DBR, DBD, RBR")

IST = ZoneInfo("Asia/Kolkata")
st.caption(f"IST: {datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S')}")

DEFAULT_STOCKS = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "INFY.NS",
    "SBIN.NS",
]

symbols_raw = st.text_area("Symbols (.NS)", "\n".join(DEFAULT_STOCKS), height=130)
c1, c2, c3, c4 = st.columns(4)
timeframe = c1.selectbox("Timeframe", ["5m", "15m", "30m", "1h", "1d"], index=3)
period = c2.selectbox("Period", ["5d", "1mo", "3mo"], index=1)
lookback = c3.number_input(
    "Recent Candles", min_value=10, max_value=200, value=50, step=5
)
max_per_stock = c4.number_input(
    "Max / Stock", min_value=1, max_value=10, value=2, step=1
)

patterns = st.multiselect(
    "Patterns",
    ["RBD", "DBR", "DBD", "RBR"],
    default=["RBD", "DBR", "DBD", "RBR"],
)

f1, f2 = st.columns(2)
impulse_ratio = f1.slider("Impulse Body Ratio", 0.35, 0.85, 0.55, 0.05)
require_engulf = f2.checkbox("Require C3 High/Low Engulf C1", value=False)

if st.button("Scan", type="primary"):
  symbols = [s.strip().upper() for s in symbols_raw.splitlines() if s.strip()]
  rows = []

  for sym in symbols:
    df = yf.download(
        sym, period=period, interval=timeframe, progress=False, auto_adjust=False
    )
    if df is None or df.empty:
      continue
    if isinstance(df.columns, pd.MultiIndex):
      df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
    if df.index.tzinfo is not None:
      df.index = df.index.tz_convert(IST)

    sigs = detect_four_sd_patterns(
        df,
        impulse_body_ratio=impulse_ratio,
        require_engulf_range=require_engulf,
        lookback_candles=int(lookback),
    )
    matched = [s for s in sigs if s["pattern"] in patterns][-int(max_per_stock) :]
    for s in matched:
      rows.append({"Symbol": sym, **s})

  if rows:
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
  else:
    st.info("या सेटिंगवर कोणताही पॅटर्न मिळाला नाही.")
    
