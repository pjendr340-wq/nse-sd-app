from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
import streamlit as st
import yfinance as yf


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
  high_low = df["High"] - df["Low"]
  high_prev = (df["High"] - df["Close"].shift(1)).abs()
  low_prev = (df["Low"] - df["Close"].shift(1)).abs()
  tr = pd.concat([high_low, high_prev, low_prev], axis=1).max(axis=1)
  return tr.rolling(period).mean()


def _is_impulse(row, ratio: float, bullish: bool) -> bool:
  rng = row["High"] - row["Low"]
  if rng <= 0:
    return False
  body = abs(row["Close"] - row["Open"])
  direction_ok = (
      (row["Close"] > row["Open"])
      if bullish
      else (row["Close"] < row["Open"])
  )
  return direction_ok and ((body / rng) >= ratio)


def detect_four_patterns(
    df: pd.DataFrame,
    impulse_body_ratio: float = 0.55,
    c2_max_ratio_to_c1: float = 0.50,
    c1_min_ratio_to_c3: float = 0.50,
    near_close_range_mult: float = 0.35,
    atr_period: int = 14,
    use_atr_filter: bool = True,
    max_atr_dist_mult: float = 0.35,
    strict_no_c2_cross: bool = False,
) -> list[dict]:
  signals = []
  if len(df) < max(3, atr_period + 1):
    return signals

  atr = compute_atr(df, atr_period)

  for i in range(max(2, atr_period), len(df)):
    c1, c2, c3 = df.iloc[i - 2], df.iloc[i - 1], df.iloc[i]
    c1_rng = c1["High"] - c1["Low"]
    c2_rng = c2["High"] - c2["Low"]
    c3_rng = c3["High"] - c3["Low"]

    if c1_rng <= 0 or c2_rng <= 0 or c3_rng <= 0:
      continue

    if not (c2_rng < c2_max_ratio_to_c1 * c1_rng):
      continue

    dist_close = abs(c2["Open"] - c1["Close"])
    near_ok = dist_close <= (near_close_range_mult * c1_rng)
    cur_atr = atr.iloc[i]
    if use_atr_filter and pd.notna(cur_atr) and cur_atr > 0:
      near_ok = near_ok and (dist_close <= max_atr_dist_mult * cur_atr)
    if not near_ok:
      continue

    ts = df.index[i]
    ts_str = ts.strftime("%Y-%m-%d %H:%M") if hasattr(ts, "strftime") else str(ts)

    # RBD (Supply Reversal)
    if (
        (c1["Close"] > c1["Open"])
        and (c1["Low"] <= c2["Open"] <= c1["High"])
        and _is_impulse(c3, impulse_body_ratio, False)
        and (c3["Close"] < c1["Low"])
    ):
      signals.append({
          "time": ts_str,
          "type": "Supply",
          "pattern": "RBD",
          "proximal": round(float(min(c2["Open"], c2["Close"])), 2),
          "distal": round(float(max(c1["High"], c2["High"])), 2),
      })

    # DBR (Demand Reversal)
    if (
        (c1["Close"] < c1["Open"])
        and (c1["Low"] <= c2["Open"] <= c1["High"])
        and _is_impulse(c3, impulse_body_ratio, True)
        and (c3["Close"] > c1["High"])
    ):
      signals.append({
          "time": ts_str,
          "type": "Demand",
          "pattern": "DBR",
          "proximal": round(float(max(c2["Open"], c2["Close"])), 2),
          "distal": round(float(min(c1["Low"], c2["Low"])), 2),
      })

    c1_vs_c3_ok = c1_rng >= (c1_min_ratio_to_c3 * c3_rng)

    # DBD (Supply Continuation)
    dbd_not_crossed = (
        (c3["Low"] >= c2["Low"])
        if strict_no_c2_cross
        else (c3["Close"] >= c2["Low"])
    )
    if (
        _is_impulse(c1, impulse_body_ratio, False)
        and _is_impulse(c3, impulse_body_ratio, False)
        and c1_vs_c3_ok
        and dbd_not_crossed
    ):
      signals.append({
          "time": ts_str,
          "type": "Supply",
          "pattern": "DBD",
          "proximal": round(float(max(c2["Open"], c2["Close"])), 2),
          "distal": round(float(max(c1["High"], c2["High"])), 2),
      })

    # RBR (Demand Continuation)
    rbr_not_crossed = (
        (c3["High"] <= c2["High"])
        if strict_no_c2_cross
        else (c3["Close"] <= c2["High"])
    )
    if (
        _is_impulse(c1, impulse_body_ratio, True)
        and _is_impulse(c3, impulse_body_ratio, True)
        and c1_vs_c3_ok
        and rbr_not_crossed
    ):
      signals.append({
          "time": ts_str,
          "type": "Demand",
          "pattern": "RBR",
          "proximal": round(float(min(c2["Open"], c2["Close"])), 2),
          "distal": round(float(min(c1["Low"], c2["Low"])), 2),
      })

  return signals


st.set_page_config(page_title="New S&D App", layout="wide")
st.title("NSE Supply & Demand Scanner")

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

symbols_raw = st.text_area("Symbols (.NS)", "\n".join(DEFAULT_STOCKS), height=140)
col1, col2, col3 = st.columns(3)
timeframe = col1.selectbox("Timeframe", ["5m", "15m", "30m", "1h", "1d"], index=1)
period = col2.selectbox("Period", ["5d", "1mo", "3mo"], index=1)
patterns = col3.multiselect(
    "Patterns", ["RBD", "DBR", "DBD", "RBR"], default=["RBD", "DBR", "DBD", "RBR"]
)

strict_cross = st.checkbox("Strict No C2 Cross (DBD/RBR)", value=False)

if st.button("Scan", type="primary"):
  symbols = [s.strip().upper() for s in symbols_raw.splitlines() if s.strip()]
  results = []

  for sym in symbols:
    df = yf.download(
        sym, period=period, interval=timeframe, progress=False, auto_adjust=False
    )
    if df is None or df.empty:
      continue
    if isinstance(df.columns, pd.MultiIndex):
      df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    if df.index.tzinfo is not None:
      df.index = df.index.tz_convert(IST)

    for sig in detect_four_patterns(df, strict_no_c2_cross=strict_cross):
      if sig["pattern"] in patterns:
        results.append({"Symbol": sym, **sig})

  if results:
    st.dataframe(pd.DataFrame(results), use_container_width=True)
  else:
    st.info("कोई सिग्नल नहीं मिला।")
