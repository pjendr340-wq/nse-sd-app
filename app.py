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

ALL_TIMEFRAMES = [
    "1m", "3m", "5m", "10m", "15m", "30m", "1h", "75m", "2h", "125m", "1D"
]
SMALL_TFS = {"1m", "3m", "5m", "10m", "15m"}

TIMEFRAME_MAP = {
    "1m": ("1m", None),
    "3m": ("1m", "3min"),
    "5m": ("5m", None),
    "10m": ("5m", "10min"),
    "15m": ("15m", None),
    "30m": ("30m", None),
    "1h": ("60m", None),
    "75m": ("15m", "75min"),
    "2h": ("60m", "2h"),
    "125m": ("5m", "125min"),
    "1D": ("1d", None),
}

HTF_TO_LTF_CHAIN = {
    "1D": ["2h"],
    "2h": ["1h"],
    "125m": ["1h"],
    "1h": ["30m"],
    "75m": ["15m"],
    "30m": ["15m"],
    "15m": ["10m", "5m"],
    "10m": ["5m", "3m"],
    "5m": ["3m", "1m"],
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
  elif yf_interval == "60m" and period == "max":
    effective_period = "2y"
  elif yf_interval == "1d" and period in ("5d", "1mo"):
    effective_period = "6mo"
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
    df: pd.DataFrame, start_idx: int, zone_type: str, proximal: float
) -> bool:
  future = df.iloc[start_idx + 1 :]
  if future.empty:
    return True
  if zone_type == "Supply":
    return not bool((future["High"] >= proximal).any())
  return not bool((future["Low"] <= proximal).any())


def _match_timing(ts, timing_cfg, tf_label: str) -> bool:
  if timing_cfg is None or tf_label == "1D":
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


def _extract_closing_boring_zone_from_ltf(
    ltf_candidates: list[tuple[str, pd.DataFrame]],
    prev_ts,
    cur_ts,
    zone_type: str,
    ref_close: float,
    ref_open: float,
    cur_atr: float,
) -> tuple[str, float, float, int] | None:
  for ltf_label, ltf_df in ltf_candidates:
    if ltf_df is None or ltf_df.empty or len(ltf_df) < 10:
      continue
    s_ts, e_ts = prev_ts, cur_ts
    try:
      if ltf_df.index.tzinfo is not None and getattr(s_ts, "tzinfo", None) is None:
        s_ts = s_ts.tz_localize(ltf_df.index.tzinfo)
        e_ts = e_ts.tz_localize(ltf_df.index.tzinfo)
      elif ltf_df.index.tzinfo is None and getattr(s_ts, "tzinfo", None) is not None:
        s_ts = s_ts.tz_localize(None)
        e_ts = e_ts.tz_localize(None)
    except Exception:
      pass
    end_bound = e_ts + timedelta(days=1) if hasattr(e_ts, "day") else e_ts
    win = ltf_df[(ltf_df.index >= s_ts) & (ltf_df.index < end_bound)]
    if win.empty:
      continue

    # पहिल्या कॅन्डलच्या क्लोजिंगची विंडो (शेवटच्या LTF कॅन्डल्सवर प्राधान्य)
    prev_win = ltf_df[(ltf_df.index >= s_ts) & (ltf_df.index < e_ts)]
    if len(prev_win) >= 2:
      cut = max(1, int(len(prev_win) * 0.55))
      closing_win = prev_win.iloc[-cut:]
    else:
      closing_win = win.iloc[-min(3, len(win)) :]

    ltf_atr = compute_atr(ltf_df, 14)
    scored = []
    for ts_cand, r in closing_win.iterrows():
      idx_pos = int(ltf_df.index.get_loc(ts_cand))
      b_rng = float(r["High"] - r["Low"])
      ref_atr = (
          float(ltf_atr.iloc[idx_pos])
          if pd.notna(ltf_atr.iloc[idx_pos]) and float(ltf_atr.iloc[idx_pos]) > 0
          else cur_atr
      )
      if b_rng <= 0 or b_rng > 1.75 * ref_atr:
        continue
      close_dist = abs(float(r["Close"]) - ref_close) / max(ref_close, 1e-9)
      scored.append((b_rng / max(ref_atr, 1e-9) + close_dist * 40.0, ts_cand, r, idx_pos))

    if not scored:
      continue
    scored.sort(key=lambda x: x[0])
    _, _, r, idx_pos = scored[0]

    b_top = max(float(r["Open"]), float(r["Close"]))
    b_bot = min(float(r["Open"]), float(r["Close"]))
    if zone_type == "Demand":
      proximal = max(b_top, min(ref_open, float(r["High"])))
      distal = min(b_bot, float(r["Low"]), ref_close)
      if proximal <= distal:
        continue
    else:
      proximal = min(b_bot, max(ref_open, float(r["Low"])))
      distal = max(b_top, float(r["High"]), ref_close)
      if distal <= proximal:
        continue

    if not _is_zone_fresh(ltf_df, idx_pos, zone_type, proximal):
      continue
    return ltf_label, round(proximal, 2), round(distal, 2), idx_pos
  return None


def _is_perfect_zone(
    zone_type: str,
    proximal: float,
    distal: float,
    li_atr: float,
    lo_atr: float,
    min_gap_atr: float,
    max_zone_width_pct: float,
) -> bool:
  if proximal <= 0 or distal <= 0:
    return False
  if zone_type == "Demand" and proximal <= distal:
    return False
  if zone_type == "Supply" and distal <= proximal:
    return False
  if li_atr < 0.85:
    return False
  if lo_atr < max(min_gap_atr, 0.35):
    return False
  width_pct = abs(proximal - distal) / proximal * 100
  if width_pct < 0.15:
    return False
  if max_zone_width_pct > 0 and width_pct > max_zone_width_pct:
    return False
  return True


def detect_perfect_rk_mtf_zones(
    df: pd.DataFrame,
    tf_label: str = "2h",
    ltf_candidates: list[tuple[str, pd.DataFrame]] | None = None,
    gap_min_atr: float = 0.35,
    fresh_only: bool = True,
    lookback_candles: int = 0,
    timing_cfg=None,
    max_zone_width_pct: float = 4.5,
) -> list[dict]:
  zones = []
  if df is None or len(df) < 20:
    return zones

  ltf_candidates = ltf_candidates or []
  cur_price = float(df["Close"].iloc[-1])
  atr = compute_atr(df, 14)
  start_i = 10 if lookback_candles <= 0 else max(10, len(df) - int(lookback_candles))

  for i in range(start_i, len(df) - 1):
    ts = df.index[i]
    if not _match_timing(ts, timing_cfg, tf_label):
      continue
    cur_atr = float(atr.iloc[i]) if pd.notna(atr.iloc[i]) else 0.0
    if cur_atr <= 0:
      continue

    prev2 = df.iloc[i - 2] if i >= 2 else df.iloc[i - 1]
    prev = df.iloc[i - 1]
    cur = df.iloc[i]

    prev2_green = float(prev2["Close"]) > float(prev2["Open"])
    prev2_red = float(prev2["Close"]) < float(prev2["Open"])
    prev_red = float(prev["Close"]) < float(prev["Open"])
    prev_green = float(prev["Close"]) > float(prev["Open"])
    cur_green = float(cur["Close"]) > float(cur["Open"])
    cur_red = float(cur["Close"]) < float(cur["Open"])

    prev_close = float(prev["Close"])
    prev_high = float(prev["High"])
    prev_low = float(prev["Low"])
    cur_open = float(cur["Open"])
    ts_str = (
        ts.strftime("%Y-%m-%d %H:%M") if hasattr(ts, "strftime") else str(ts)
    )

    li_atr = float((prev_high - prev_low) / cur_atr)
    gap_up = cur_open - prev_close
    gap_dn = prev_close - cur_open

    # 1) DEMAND: DBR (Pivot Gap) आणि RBR (Same-Dir Gap)
    if cur_green and (gap_up >= max(gap_min_atr, 0.35) * cur_atr or cur_open > prev_high):
      zone_type = "Demand"
      is_pivot_gap = prev_red
      rk_pat = "DBR" if is_pivot_gap else "RBR"
      sub_tag = "PVT_GAP_D" if is_pivot_gap else "GAP_SAME_D"
      if rk_pat == "RBR" and not (prev2_green or prev_green):
        rk_pat = "DBR"

      ltf_match = _extract_closing_boring_zone_from_ltf(
          ltf_candidates, df.index[i - 1], ts, zone_type, prev_close, cur_open, cur_atr
      )
      if ltf_match is None:
        continue
      matched_ltf, proximal, distal, _ = ltf_match
      lo_atr = float(max(gap_up, 0.0) / cur_atr)

      if not _is_perfect_zone(
          zone_type, proximal, distal, li_atr, lo_atr, gap_min_atr, max_zone_width_pct
      ):
        continue

      is_fresh = _is_zone_fresh(df, i, zone_type, proximal)
      if fresh_only and not is_fresh:
        continue

      dist_pct = (
          round(abs(cur_price - proximal) / cur_price * 100, 2)
          if cur_price > 0
          else 0.0
      )
      zones.append({
          "time": ts_str,
          "ltf": matched_ltf,
          "leg_in_idx": max(0, i - 2),
          "base_start_idx": i - 1,
          "base_end_idx": i,
          "leg_out_idx": i,
          "lo_candles": 1,
          "type": zone_type,
          "rk_pattern": rk_pat,
          "pattern": f"{rk_pat} ({sub_tag} -> {matched_ltf} CLOSE BORING)",
          "base": 1,
          "proximal": round(proximal, 2),
          "distal": round(distal, 2),
          "dist_pct": dist_pct,
          "li_atr": round(li_atr, 2),
          "lo_atr": round(lo_atr, 2),
          "strength": round(li_atr + lo_atr + 2.0, 2),
          "fresh": "Yes" if is_fresh else "Tested",
      })

    # 2) SUPPLY: RBD (Pivot Gap) आणि DBD (Same-Dir Gap)
    if cur_red and (gap_dn >= max(gap_min_atr, 0.35) * cur_atr or cur_open < prev_low):
      zone_type = "Supply"
      is_pivot_gap = prev_green
      rk_pat = "RBD" if is_pivot_gap else "DBD"
      sub_tag = "PVT_GAP_S" if is_pivot_gap else "GAP_SAME_S"
      if rk_pat == "DBD" and not (prev2_red or prev_red):
        rk_pat = "RBD"

      ltf_match = _extract_closing_boring_zone_from_ltf(
          ltf_candidates, df.index[i - 1], ts, zone_type, prev_close, cur_open, cur_atr
      )
      if ltf_match is None:
        continue
      matched_ltf, proximal, distal, _ = ltf_match
      lo_atr = float(max(gap_dn, 0.0) / cur_atr)

      if not _is_perfect_zone(
          zone_type, proximal, distal, li_atr, lo_atr, gap_min_atr, max_zone_width_pct
      ):
        continue

      is_fresh = _is_zone_fresh(df, i, zone_type, proximal)
      if fresh_only and not is_fresh:
        continue

      dist_pct = (
          round(abs(cur_price - proximal) / cur_price * 100, 2)
          if cur_price > 0
          else 0.0
      )
      zones.append({
          "time": ts_str,
          "ltf": matched_ltf,
          "leg_in_idx": max(0, i - 2),
          "base_start_idx": i - 1,
          "base_end_idx": i,
          "leg_out_idx": i,
          "lo_candles": 1,
          "type": zone_type,
          "rk_pattern": rk_pat,
          "pattern": f"{rk_pat} ({sub_tag} -> {matched_ltf} CLOSE BORING)",
          "base": 1,
          "proximal": round(proximal, 2),
          "distal": round(distal, 2),
          "dist_pct": dist_pct,
          "li_atr": round(li_atr, 2),
          "lo_atr": round(lo_atr, 2),
          "strength": round(li_atr + lo_atr + 2.0, 2),
          "fresh": "Yes" if is_fresh else "Tested",
      })

  deduped = []
  for z in sorted(zones, key=lambda x: (-x["strength"], x["dist_pct"])):
    p = z["proximal"]
    if any(
        k["type"] == z["type"]
        and k["rk_pattern"] == z["rk_pattern"]
        and k["proximal"] > 0
        and abs(p - k["proximal"]) / k["proximal"] <= 0.004
        for k in deduped
    ):
      continue
    deduped.append(z)
  return deduped
