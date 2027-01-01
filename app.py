from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

NIFTY_50 = [
    "RELIANCE.NS", "HDFCBANK.NS", "BHARTIARTL.NS", "ICICIBANK.NS", "SBIN.NS",
    "TCS.NS", "BAJFINANCE.NS", "LT.NS", "SUNPHARMA.NS", "KOTAKBANK.NS",
    "HINDUNILVR.NS", "INFY.NS", "AXISBANK.NS", "TITAN.NS", "ADANIPORTS.NS",
    "M&M.NS", "MARUTI.NS", "ETERNAL.NS", "HCLTECH.NS", "ITC.NS",
    "BSE.NS", "NTPC.NS", "ULTRACEMCO.NS", "BEL.NS", "TATASTEEL.NS",
    "HINDALCO.NS", "SHRIRAMFIN.NS", "JSWSTEEL.NS", "INDIGO.NS", "POWERGRID.NS",
    "GRASIM.NS", "BAJAJ-AUTO.NS", "TECHM.NS", "ASIANPAINT.NS", "EICHERMOT.NS",
    "TRENT.NS", "BAJAJFINSV.NS", "NESTLEIND.NS", "COALINDIA.NS", "APOLLOHOSP.NS",
    "ADANIENT.NS", "ONGC.NS", "SBILIFE.NS", "DRREDDY.NS", "CIPLA.NS",
    "MAXHEALTH.NS", "JIOFIN.NS", "TATACONSUM.NS", "HDFCLIFE.NS", "TMPV.NS",
]

NIFTY_NEXT_50 = [
    "ABB.NS", "ADANIENSOL.NS", "ADANIGREEN.NS", "AMBUJACEM.NS", "APOLLOHOSP.NS",
    "BAJAJHLDNG.NS", "BANKBARODA.NS", "BOSCHLTD.NS", "CANBK.NS", "CGPOWER.NS",
    "CHOLAFIN.NS", "DABUR.NS", "DLF.NS", "DMART.NS", "GAIL.NS",
    "GODREJCP.NS", "HAL.NS", "HAVELLS.NS", "HYUNDAI.NS", "ICICIPRULI.NS",
    "INDHOTEL.NS", "IOC.NS", "IRCTC.NS", "JINDALSTEL.NS", "LICI.NS",
    "LODHA.NS", "LTIM.NS", "MAZDOCK.NS", "NAUKRI.NS", "NHPC.NS",
    "NMDC.NS", "PFC.NS", "PIDILITIND.NS", "PNB.NS", "RECLTD.NS",
    "SBICARD.NS", "SHREECEM.NS", "SIEMENS.NS", "SOLARINDS.NS", "SUZLON.NS",
    "TATAPOWER.NS", "TORNTPHARM.NS", "TVSMOTOR.NS", "UNITDSPR.NS", "VBL.NS",
    "VEDL.NS", "ZYDUSLIFE.NS",
]

ALL_TIMEFRAMES = ["3m", "5m", "10m", "15m", "30m", "1h", "75m", "2h", "125m"]

TIMEFRAME_MAP = {
    "3m": ("1m", "3min"),
    "5m": ("5m", None),
    "10m": ("5m", "10min"),
    "15m": ("15m", None),
    "30m": ("30m", None),
    "1h": ("60m", None),
    "75m": ("15m", "75min"),
    "2h": ("60m", "2h"),
    "125m": ("5m", "125min"),
}


def _parse_timing_range(slot: str, custom_range: str, ist: ZoneInfo):
  if slot == "Last 60m":
    now_ist = datetime.now(ist)
    return ("dt", now_ist - timedelta(minutes=60), now_ist)
  raw = custom_range.strip() if slot == "Custom" else slot
  try:
    s_txt, e_txt = [p.strip() for p in raw.split("-", 1)]
    sh, sm = [int(x) for x in s_txt.split(":")]
    eh, em = [int(x) for x in e_txt.split(":")]
    return ("time", time(sh, sm), time(eh, em))
  except Exception:
    return ("time", time(9, 15), time(15, 30))


@st.cache_data(ttl=300, show_spinner=False)
def fetch_ohlc(symbol: str, tf_label: str, period: str) -> pd.DataFrame:
  ist = ZoneInfo("Asia/Kolkata")
  yf_interval, resample_rule = TIMEFRAME_MAP[tf_label]
  effective_period = period
  if yf_interval == "1m" and period not in ("1d", "5d"):
    effective_period = "5d"
  elif yf_interval in ("5m", "15m", "30m") and period in ("1y", "2y", "max"):
    effective_period = "60d"
  try:
    df = yf.download(
        symbol,
        period=effective_period,
        interval=yf_interval,
        progress=False,
        auto_adjust=False,
        threads=False,
    )
  except Exception:
    return pd.DataFrame()
  if df is None or df.empty:
    return pd.DataFrame()
  if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
  df = df.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
  if df.index.tzinfo is not None:
    df.index = df.index.tz_convert(ist)
  if resample_rule:
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in df.columns:
      agg["Volume"] = "sum"
    df = (
        df.resample(resample_rule, origin="start_day")
        .agg(agg)
        .dropna(subset=["Open", "High", "Low", "Close"])
    )
  return df


def compute_tr_atr(df: pd.DataFrame, period: int = 14):
  tr = pd.concat(
      [
          df["High"] - df["Low"],
          (df["High"] - df["Close"].shift(1)).abs(),
          (df["Low"] - df["Close"].shift(1)).abs(),
      ],
      axis=1,
  ).max(axis=1)
  atr = tr.rolling(period).mean()
  return tr, atr


def _body_size(row) -> float:
  return abs(float(row["Close"]) - float(row["Open"]))


def _range_size(row) -> float:
  return float(row["High"]) - float(row["Low"])


def _is_boring(row, max_body_ratio: float = 0.95) -> bool:
  # बॉडी जास्त असली तरी चालते; फक्त कॅन्डलची रेंज valid हवी
  return _range_size(row) > 0


def _is_impulse(row, min_body_ratio: float, bullish: bool) -> bool:
  rng = _range_size(row)
  if rng <= 0:
    return False
  ok = (
      (float(row["Close"]) > float(row["Open"]))
      if bullish
      else (float(row["Close"]) < float(row["Open"]))
  )
  return ok and ((_body_size(row) / rng) >= min_body_ratio)


def _body_crosses_base(row, base_l: float, base_h: float) -> bool:
  b_low = min(float(row["Open"]), float(row["Close"]))
  b_high = max(float(row["Open"]), float(row["Close"]))
  return (b_low < base_h) and (b_high > base_l)


def _is_zone_fresh(
    df: pd.DataFrame, start_idx: int, zone_type: str, proximal: float
) -> bool:
  future = df.iloc[start_idx + 1 :]
  if future.empty:
    return True
  return (
      not bool((future["High"] >= proximal).any())
      if zone_type == "Supply"
      else not bool((future["Low"] <= proximal).any())
  )


def _match_timing(ts, timing_cfg) -> bool:
  if timing_cfg is None:
    return True
  mode, start_v, end_v = timing_cfg
  if mode == "dt":
    return True if ts.tzinfo is None else (start_v <= ts <= end_v)
  if not hasattr(ts, "time"):
    return True
  cur_t = ts.time()
  return (
      (start_v <= cur_t <= end_v)
      if start_v <= end_v
      else ((cur_t >= start_v) or (cur_t <= end_v))
  )


def detect_ravi_kumar_zones(
    df: pd.DataFrame,
    base_max_candles: int = 3,
    leg_out_max_candles: int = 3,
    boring_body_ratio: float = 0.95,
    impulse_body_ratio: float = 0.60,
    legin_to_base_mult: float = 1.6,
    legin_atr_mult: float = 1.1,
    legout_to_base_mult: float = 2.0,
    min_leg_atr_mult: float = 1.2,
    fresh_only: bool = True,
    lookback_candles: int = 0,
    timing_cfg=None,
    strict_lo_ge_li: bool = True,
    use_tr_validation: bool = True,
    ravi_kumar_aplus: bool = True,
    max_zone_width_pct: float = 8.0,
) -> list[dict]:
  zones = []
  if df is None or len(df) < 25:
    return zones
  cur_price = float(df["Close"].iloc[-1])
  tr, atr = compute_tr_atr(df, 14)
  start_i = 16 if lookback_candles <= 0 else max(16, len(df) - lookback_candles)

  eff_impulse = (
      max(impulse_body_ratio, 0.62)
      if ravi_kumar_aplus
      else impulse_body_ratio
  )

  for leg_out_end_idx in range(start_i, len(df) - 1):
    ts = df.index[leg_out_end_idx]
    if not _match_timing(ts, timing_cfg):
      continue
    cur_atr = (
        float(atr.iloc[leg_out_end_idx])
        if pd.notna(atr.iloc[leg_out_end_idx])
        else 0.0
    )
    if cur_atr <= 0:
      continue

    for lo_len in range(1, min(leg_out_max_candles, 2) + 1):
      leg_out_start_idx = leg_out_end_idx - lo_len + 1
      if leg_out_start_idx < start_i:
        continue
      lo_df = df.iloc[leg_out_start_idx : leg_out_end_idx + 1]
      lo_last = lo_df.iloc[-1]
      lo_rng = float(lo_df["High"].max() - lo_df["Low"].min())
      lo_last_rng = _range_size(lo_last)
      lo_last_body = _body_size(lo_last)
      lo_tr_sum = float(
          tr.iloc[leg_out_start_idx : leg_out_end_idx + 1].sum()
      )
      if lo_rng <= 0 or lo_last_rng <= 0:
        continue

      for base_len in range(1, min(base_max_candles, 2) + 1):
        base_start = leg_out_start_idx - base_len
        base_end = leg_out_start_idx - 1
        leg_in_idx = base_start - 1
        if leg_in_idx < 1:
          continue

        base_df = df.iloc[base_start : base_end + 1]
        if not all(_is_boring(r, boring_body_ratio) for _, r in base_df.iterrows()):
          continue

        base_h = float(base_df["High"].max())
        base_l = float(base_df["Low"].min())
        base_rng = base_h - base_l
        base_max_rng = max(_range_size(r) for _, r in base_df.iterrows())
        if base_rng <= 0:
          continue

        leg_in = df.iloc[leg_in_idx]
        li_rng = _range_size(leg_in)
        li_body = _body_size(leg_in)
        if li_rng <= 0:
          continue

        # Boring रेंज Leg-in च्या निम्म्यापेक्षा लहान
        if not (base_max_rng < 0.5 * li_rng and base_rng < 0.5 * li_rng):
          continue

        # Leg-out > Leg-in (रेंज व बॉडी दोन्ही)
        if not (lo_rng > li_rng and lo_last_rng > li_rng):
          continue
        if not (lo_last_body > li_body):
          continue

        # Boring वर Leg-in / Leg-out ची बॉडी क्रॉस नको
        if _body_crosses_base(leg_in, base_l, base_h) or _body_crosses_base(
            lo_last, base_l, base_h
        ):
          continue

        if use_tr_validation:
          base_tr_max = float(tr.iloc[base_start : base_end + 1].max())
          if base_tr_max > (1.0 * cur_atr):
            continue
          li_tr = (
              float(tr.iloc[leg_in_idx])
              if pd.notna(tr.iloc[leg_in_idx])
              else li_rng
          )
          if li_tr < (max(legin_atr_mult, 1.0) * cur_atr):
            continue
          if lo_tr_sum <= li_tr:
            continue

        if lo_rng < (max(legout_to_base_mult, 2.0) * base_rng):
          continue
        if strict_lo_ge_li and lo_last_rng <= li_rng:
          continue

        li_bull = _is_impulse(leg_in, eff_impulse, True)
        li_bear = _is_impulse(leg_in, eff_impulse, False)
        lo_bull = _is_impulse(lo_last, eff_impulse, True) and (
            float(lo_last["Close"]) > base_h
        )
        lo_bear = _is_impulse(lo_last, eff_impulse, False) and (
            float(lo_last["Close"]) < base_l
        )

        pattern = zone_type = proximal = distal = None
        if li_bull and lo_bear:
          pattern, zone_type = "RBD", "Supply"
          proximal = max(
              float(base_df.iloc[-1]["Open"]), float(base_df.iloc[-1]["Close"])
          )
          distal = base_h
        elif li_bear and lo_bull:
          pattern, zone_type = "DBR", "Demand"
          proximal = min(
              float(base_df.iloc[-1]["Open"]), float(base_df.iloc[-1]["Close"])
          )
          distal = base_l
        elif li_bear and lo_bear:
          pattern, zone_type = "DBD", "Supply"
          proximal = min(
              float(base_df.iloc[-1]["Open"]), float(base_df.iloc[-1]["Close"])
          )
          distal = base_h
        elif li_bull and lo_bull:
          pattern, zone_type = "RBR", "Demand"
          proximal = max(
              float(base_df.iloc[-1]["Open"]), float(base_df.iloc[-1]["Close"])
          )
          distal = base_l

        if pattern is None or abs(distal - proximal) <= 0:
          continue
        if max_zone_width_pct > 0 and proximal > 0:
          if (abs(distal - proximal) / proximal * 100) > max_zone_width_pct:
            continue

        is_fresh = _is_zone_fresh(df, leg_out_end_idx, zone_type, proximal)
        if fresh_only and not is_fresh:
          continue

        ts_str = (
            ts.strftime("%Y-%m-%d %H:%M") if hasattr(ts, "strftime") else str(ts)
        )
        strength = round(
            (li_rng / cur_atr)
            + (lo_rng / cur_atr)
            + (lo_rng / max(li_rng, 1e-9)),
            2,
        )
        dist_pct = (
            round(abs(cur_price - float(proximal)) / cur_price * 100, 2)
            if cur_price > 0
            else 0.0
        )
        zones.append({
            "time": ts_str,
            "leg_in_idx": leg_in_idx,
            "base_start_idx": base_start,
            "base_end_idx": base_end,
            "leg_out_idx": leg_out_end_idx,
            "lo_candles": lo_len,
            "type": zone_type,
            "pattern": pattern,
            "base": base_len,
            "proximal": round(float(proximal), 2),
            "distal": round(float(distal), 2),
            "dist_pct": dist_pct,
            "li_atr": round(float(li_rng / cur_atr), 2),
            "lo_atr": round(float(lo_rng / cur_atr), 2),
            "strength": strength,
            "fresh": "Yes" if is_fresh else "Tested",
        })

  best_by_base = {}
  for z in zones:
    key = (z["type"], z["base_start_idx"], z["base_end_idx"])
    if key not in best_by_base or z["strength"] > best_by_base[key]["strength"]:
      best_by_base[key] = z

  deduped = []
  for z in sorted(
      best_by_base.values(), key=lambda x: (-x["strength"], x["dist_pct"])
  ):
    p = z["proximal"]
    if any(
        k["type"] == z["type"]
        and k["proximal"] > 0
        and abs(p - k["proximal"]) / k["proximal"] <= 0.0035
        for k in deduped
    ):
      continue
    deduped.append(z)
  return deduped
