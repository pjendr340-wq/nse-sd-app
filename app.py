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


def _is_boring_base(row, atr_val: float, leg_in_rng: float) -> bool:
  o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
  rng = h - l
  body = abs(c - o)
  if atr_val <= 0 or rng <= 0:
    return False
  if rng > 0.78 * atr_val:
    return False
  if body > 0.62 * rng:
    return False
  if leg_in_rng > 0 and rng > 0.75 * leg_in_rng:
    return False
  return True


def _extract_ltf_closing_boring(
    ltf_candidates: list[tuple[str, pd.DataFrame]],
    base_ts,
    leg_out_ts,
    zone_type: str,
    base_high: float,
    base_low: float,
) -> tuple[str, float, float] | None:
  for ltf_label, ltf_df in ltf_candidates:
    if ltf_df is None or ltf_df.empty:
      continue
    s_ts, e_ts = base_ts, leg_out_ts
    try:
      if ltf_df.index.tzinfo is not None and getattr(s_ts, "tzinfo", None) is None:
        s_ts = s_ts.tz_localize(ltf_df.index.tzinfo)
        e_ts = e_ts.tz_localize(ltf_df.index.tzinfo)
      elif ltf_df.index.tzinfo is None and getattr(s_ts, "tzinfo", None) is not None:
        s_ts = s_ts.tz_localize(None)
        e_ts = e_ts.tz_localize(None)
    except Exception:
      pass
    win = ltf_df[(ltf_df.index >= s_ts) & (ltf_df.index <= e_ts)]
    if win.empty:
      continue
    tail = win.iloc[-max(1, int(len(win) * 0.5)) :]
    rngs = (tail["High"] - tail["Low"]).sort_values()
    best_ts = rngs.index[0]
    r = ltf_df.loc[best_ts]
    idx_pos = int(ltf_df.index.get_loc(best_ts))
    b_top = max(float(r["Open"]), float(r["Close"]))
    b_bot = min(float(r["Open"]), float(r["Close"]))
    if zone_type == "Demand":
      prox = max(b_top, min(base_high, float(r["High"])))
      dist = min(b_bot, base_low)
    else:
      prox = min(b_bot, max(base_low, float(r["Low"])))
      dist = max(b_top, base_high)
    if prox == dist:
      continue
    if not _is_zone_fresh(ltf_df, idx_pos, zone_type, prox):
      continue
    return ltf_label, round(max(prox, dist), 2), round(min(prox, dist), 2)
  return None


def detect_rk_boring_zones(
    df: pd.DataFrame,
    tf_label: str = "2h",
    ltf_candidates: list[tuple[str, pd.DataFrame]] | None = None,
    gap_min_atr: float = 0.25,
    fresh_only: bool = True,
    lookback_candles: int = 0,
    timing_cfg=None,
    max_zone_width_pct: float = 4.5,
) -> list[dict]:
  zones = []
  if df is None or len(df) < 15:
    return zones

  ltf_candidates = ltf_candidates or []
  cur_price = float(df["Close"].iloc[-1])
  atr = compute_atr(df, 14)
  start_i = 5 if lookback_candles <= 0 else max(5, len(df) - int(lookback_candles))

  # 3-कॅन्डल खरा झोन: leg_in (i-2) -> boring base (i-1) -> leg_out (i)
  for i in range(start_i, len(df) - 1):
    ts_out = df.index[i]
    if not _match_timing(ts_out, timing_cfg, tf_label):
      continue

    cur_atr = float(atr.iloc[i]) if pd.notna(atr.iloc[i]) and float(atr.iloc[i]) > 0 else 0.0
    if cur_atr <= 0:
      continue

    leg_in = df.iloc[i - 2]
    base = df.iloc[i - 1]
    leg_out = df.iloc[i]
    ts_base = df.index[i - 1]

    li_o, li_c = float(leg_in["Open"]), float(leg_in["Close"])
    li_h, li_l = float(leg_in["High"]), float(leg_in["Low"])
    li_rng = li_h - li_l

    if not _is_boring_base(base, cur_atr, li_rng):
      continue

    b_o, b_c = float(base["Open"]), float(base["Close"])
    b_h, b_l = float(base["High"]), float(base["Low"])
    b_top, b_bot = max(b_o, b_c), min(b_o, b_c)

    lo_o, lo_c = float(leg_out["Open"]), float(leg_out["Close"])
    lo_h, lo_l = float(leg_out["High"]), float(leg_out["Low"])
    lo_rng = lo_h - lo_l

    li_red = li_c < li_o
    li_green = li_c > li_o
    lo_green = lo_c > lo_o
    lo_red = lo_c < lo_o

    gap_up = lo_o - b_c
    gap_dn = b_c - lo_o
    ts_str = ts_out.strftime("%Y-%m-%d %H:%M") if hasattr(ts_out, "strftime") else str(ts_out)

    # 1) DEMAND ZONE: DBR (Pivot) / RBR (Same-Dir) + Boring Base + Strong Leg-Out
    if lo_green and (lo_rng >= 0.75 * cur_atr or gap_up >= gap_min_atr * cur_atr):
      if li_red:
        rk_pat = "DBR"
      elif li_green:
        rk_pat = "RBR"
      else:
        continue

      proximal = b_top
      distal = b_l
      ltf_res = _extract_ltf_closing_boring(ltf_candidates, ts_base, ts_out, "Demand", b_h, b_l)
      if ltf_res is not None:
        matched_ltf, z_hi, z_lo = ltf_res
        proximal, distal = max(proximal, z_hi), min(distal, z_lo)
        pattern = f"{rk_pat} (ZONE -> {matched_ltf})"
      else:
        matched_ltf = "-"
        pattern = f"{rk_pat} (ZONE)"

      if proximal > distal:
        width_pct = (proximal - distal) / proximal * 100
        if max_zone_width_pct <= 0 or width_pct <= max_zone_width_pct:
          is_fresh = _is_zone_fresh(df, i, "Demand", proximal)
          if (not fresh_only) or is_fresh:
            li_atr = li_rng / cur_atr
            lo_atr = max(lo_rng, max(gap_up, 0.0)) / cur_atr
            dist_pct = round(abs(cur_price - proximal) / cur_price * 100, 2) if cur_price > 0 else 0.0
            zones.append({
                "time": ts_str,
                "ltf": matched_ltf,
                "leg_in_idx": i - 2,
                "base_start_idx": i - 1,
                "base_end_idx": i - 1,
                "leg_out_idx": i,
                "lo_candles": 1,
                "type": "Demand",
                "rk_pattern": rk_pat,
                "pattern": pattern,
                "base": 1,
                "proximal": round(proximal, 2),
                "distal": round(distal, 2),
                "dist_pct": dist_pct,
                "li_atr": round(li_atr, 2),
                "lo_atr": round(lo_atr, 2),
                "strength": round(li_atr + lo_atr + (1.5 if ltf_res else 0.5), 2),
                "fresh": "Yes" if is_fresh else "Tested",
            })

    # 2) SUPPLY ZONE: RBD (Pivot) / DBD (Same-Dir) + Boring Base + Strong Leg-Out
    if lo_red and (lo_rng >= 0.75 * cur_atr or gap_dn >= gap_min_atr * cur_atr):
      if li_green:
        rk_pat = "RBD"
      elif li_red:
        rk_pat = "DBD"
      else:
        continue

      proximal = b_bot
      distal = b_h
      ltf_res = _extract_ltf_closing_boring(ltf_candidates, ts_base, ts_out, "Supply", b_h, b_l)
      if ltf_res is not None:
        matched_ltf, z_hi, z_lo = ltf_res
        proximal, distal = min(proximal, z_lo), max(distal, z_hi)
        pattern = f"{rk_pat} (ZONE -> {matched_ltf})"
      else:
        matched_ltf = "-"
        pattern = f"{rk_pat} (ZONE)"

      if distal > proximal:
        width_pct = (distal - proximal) / distal * 100
        if max_zone_width_pct <= 0 or width_pct <= max_zone_width_pct:
          is_fresh = _is_zone_fresh(df, i, "Supply", proximal)
          if (not fresh_only) or is_fresh:
            li_atr = li_rng / cur_atr
            lo_atr = max(lo_rng, max(gap_dn, 0.0)) / cur_atr
            dist_pct = round(abs(cur_price - proximal) / cur_price * 100, 2) if cur_price > 0 else 0.0
            zones.append({
                "time": ts_str,
                "ltf": matched_ltf,
                "leg_in_idx": i - 2,
                "base_start_idx": i - 1,
                "base_end_idx": i - 1,
                "leg_out_idx": i,
                "lo_candles": 1,
                "type": "Supply",
                "rk_pattern": rk_pat,
                "pattern": pattern,
                "base": 1,
                "proximal": round(proximal, 2),
                "distal": round(distal, 2),
                "dist_pct": dist_pct,
                "li_atr": round(li_atr, 2),
                "lo_atr": round(lo_atr, 2),
                "strength": round(li_atr + lo_atr + (1.5 if ltf_res else 0.5), 2),
                "fresh": "Yes" if is_fresh else "Tested",
            })

  deduped = []
  for z in sorted(zones, key=lambda x: (-x["strength"], x["dist_pct"])):
    p = z["proximal"]
    if any(
        k["type"] == z["type"]
        and k["rk_pattern"] == z["rk_pattern"]
        and k["proximal"] > 0
        and abs(p - k["proximal"]) / k["proximal"] <= 0.0035
        for k in deduped
    ):
      continue
    deduped.append(z)
  return deduped
def build_pattern_chart(
    df: pd.DataFrame, sym: str, tf: str, zone: dict, zoom_tight: bool = True
) -> go.Figure:
  pad_before = 12 if zoom_tight else 28
  pad_after = 12 if zoom_tight else 35
  win_start = max(0, zone["leg_in_idx"] - pad_before)
  win_end = min(len(df), zone["leg_out_idx"] + pad_after + 1)
  sub = df.iloc[win_start:win_end].copy()
  x_labels = [
      t.strftime("%d %b %H:%M") if hasattr(t, "strftime") else str(t)
      for t in sub.index
  ]

  fig = go.Figure(
      data=[
          go.Candlestick(
              x=x_labels,
              open=sub["Open"],
              high=sub["High"],
              low=sub["Low"],
              close=sub["Close"],
              increasing_line_color="#16a34a",
              increasing_fillcolor="#22c55e",
              decreasing_line_color="#dc2626",
              decreasing_fillcolor="#ef4444",
              name=sym,
          )
      ]
  )

  bs_pos = zone["base_start_idx"] - win_start
  be_pos = zone["base_end_idx"] - win_start
  last_pos = len(x_labels) - 1

  y_top = max(zone["proximal"], zone["distal"])
  y_bot = min(zone["proximal"], zone["distal"])
  is_demand = zone["type"] == "Demand"
  line_col = "#22c55e" if is_demand else "#ef4444"

  fig.add_shape(
      type="rect",
      x0=max(0, bs_pos - 0.45),
      x1=last_pos,
      y0=y_bot,
      y1=y_top,
      fillcolor="rgba(250,204,21,0.22)",
      line=dict(color=line_col, width=2),
  )
  fig.add_hline(
      y=zone["proximal"],
      line_dash="dash",
      line_color="#f59e0b",
      line_width=1.6,
      annotation_text=f"ENTRY {zone['proximal']}",
      annotation_position="top right",
  )
  fig.add_hline(
      y=zone["distal"],
      line_dash="dot",
      line_color=line_col,
      line_width=1.6,
      annotation_text=f"SL {zone['distal']}",
      annotation_position="bottom right",
  )

  pat_slice = sub.iloc[max(0, bs_pos - 2) : min(len(sub), be_pos + 4)]
  y_min = min(float(pat_slice["Low"].min()), y_bot)
  y_max = max(float(pat_slice["High"].max()), y_top)
  margin = max((y_max - y_min) * 0.20, 0.5)

  fig.update_layout(
      title=dict(
          text=(
              f"{sym} [{tf} -> {zone.get('ltf', '-')}] {zone['pattern']}"
              f" ({zone['type']}) | E:{zone['proximal']} | SL:{zone['distal']}"
              f" | D:{zone['dist_pct']}%"
          ),
          font=dict(size=13),
      ),
      xaxis_rangeslider_visible=False,
      yaxis=dict(range=[y_min - margin, y_max + margin]),
      height=540,
      template="plotly_dark",
      margin=dict(l=15, r=15, t=60, b=20),
  )
  return fig


st.set_page_config(page_title="NSE RK Boring S&D Scanner", layout="wide")
st.title("NSE Supply & Demand — Boring Base Zones Only (MTF)")

IST = ZoneInfo("Asia/Kolkata")
st.caption(f"IST: {datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S')}")

preset = st.selectbox(
    "Index Preset",
    ["Nifty 50", "Nifty Next 50", "Both (Nifty 50 + Next 50)", "Custom"],
)
default_syms = (
    NIFTY_50
    if preset == "Nifty 50"
    else NIFTY_NEXT_50
    if preset == "Nifty Next 50"
    else list(dict.fromkeys(NIFTY_50 + NIFTY_NEXT_50))
    if preset == "Both (Nifty 50 + Next 50)"
    else NIFTY_50[:10]
)
symbols_raw = st.text_area("Symbols (.NS)", "\n".join(default_syms), height=120)

tf_chk, tf_multi = st.columns([1.2, 2.8])
all_timeframes = tf_chk.checkbox("All Timeframes", value=False)
selected_tfs = tf_multi.multiselect(
    "Timeframes",
    ALL_TIMEFRAMES,
    default=["1D", "2h", "1h", "30m", "15m", "10m", "5m", "3m"],
    disabled=all_timeframes,
)
active_tfs = ALL_TIMEFRAMES if all_timeframes else selected_tfs

c1, c2, c3, c4, c5 = st.columns(5)
period = c1.selectbox("Period", ["5d", "1mo", "3mo", "6mo", "1y", "2y", "max"], index=4)
lookback = c2.number_input("Lookback Candles (0=All)", min_value=0, max_value=5000, value=0, step=200)
top_n = c3.number_input("Top Zones / Stock / TF (0=All)", min_value=0, max_value=100, value=0, step=5)
min_dist_pct = c4.number_input("Min Distance % (0=All)", min_value=0.0, max_value=50.0, value=0.0, step=0.5)
max_dist_pct = c5.number_input("Max Distance % (0=All)", min_value=0.0, max_value=50.0, value=0.0, step=0.5)

s_col, w_col = st.columns([2.5, 1.5])
sort_mode = s_col.selectbox(
    "Zone Priority / Sort",
    [
        "Closest to CMP (dist_pct asc)",
        "Deepest History (oldest untested first)",
        "Farthest from CMP (dist_pct desc)",
    ],
)
max_zone_width_pct = w_col.number_input("Max Zone Width % (0=All)", min_value=0.0, max_value=30.0, value=4.5, step=0.5)

rk_patterns = st.multiselect(
    "4 RK Patterns",
    ["RBD", "DBR", "RBR", "DBD"],
    default=["RBD", "DBR", "RBR", "DBD"],
)
gap_min_atr = st.slider("Gap Min ATR", 0.05, 2.0, 0.25, 0.05)

t_chk, t_box, t_custom = st.columns([1.1, 1.5, 1.4])
use_time_filter = t_chk.checkbox("Time Filter (IST)", value=False)
timing_slot = t_box.selectbox(
    "Timing (IST)",
    ["09:15-15:30", "09:15-10:30", "10:30-13:30", "13:30-15:30", "Last 60m", "Custom"],
    disabled=not use_time_filter,
)
custom_timing = t_custom.text_input("Custom HH:MM-HH:MM", value="09:15-15:15", disabled=not (use_time_filter and timing_slot == "Custom"))

st.caption("Leg-in -> Boring Base -> Leg-out (DBR/RBD/RBR/DBD) + LTF Closing Boring + Fresh/Untested.")

if st.button("Scan & Show Pattern Chart", type="primary"):
  if not active_tfs:
    st.warning("कमीत कमी एक Timeframe निवडा.")
  else:
    symbols = list(dict.fromkeys(s.strip().upper() for s in symbols_raw.splitlines() if s.strip()))
    timing_cfg = _parse_timing_range(timing_slot, custom_timing, IST) if use_time_filter else None
    results, dfs = [], {}
    seen_keys = set()
    total_steps = max(1, len(symbols) * len(active_tfs))
    step = 0
    fetched_ok = fetched_empty = 0
    progress = st.progress(0)

    for sym in symbols:
      tf_dfs = {}
      for tf in active_tfs:
        df = fetch_ohlc(sym, tf, period)
        if not df.empty:
          fetched_ok += 1
          tf_dfs[tf] = df
          dfs[(sym, tf)] = df
        else:
          fetched_empty += 1
        step += 1
        progress.progress(step / total_steps)

      for tf, df in tf_dfs.items():
        chain = HTF_TO_LTF_CHAIN.get(tf, [])
        ltf_candidates = []
        for ltf_label in chain:
          ltf_df = tf_dfs.get(ltf_label)
          if ltf_df is None:
            ltf_df = fetch_ohlc(sym, ltf_label, period)
          if ltf_df is not None and not ltf_df.empty:
            ltf_candidates.append((ltf_label, ltf_df))

        zones = detect_rk_boring_zones(
            df,
            tf_label=tf,
            ltf_candidates=ltf_candidates,
            gap_min_atr=float(gap_min_atr),
            fresh_only=True,
            lookback_candles=int(lookback),
            timing_cfg=timing_cfg,
            max_zone_width_pct=float(max_zone_width_pct),
        )
        matched = [z for z in zones if z["rk_pattern"] in rk_patterns]
        if float(min_dist_pct) > 0:
          matched = [z for z in matched if z["dist_pct"] >= float(min_dist_pct)]
        if float(max_dist_pct) > 0:
          matched = [z for z in matched if z["dist_pct"] <= float(max_dist_pct)]
        if int(top_n) > 0:
          matched = matched[: int(top_n)]
        last_idx = len(df) - 1
        for z in matched:
          k = (sym, tf, z["rk_pattern"], z["proximal"], z["distal"])
          if k in seen_keys:
            continue
          seen_keys.add(k)
          age_bars = max(0, last_idx - int(z["leg_out_idx"]))
          results.append({"Symbol": sym, "TF": tf, "age_bars": age_bars, **z})

    if sort_mode == "Deepest History (oldest untested first)":
      results.sort(key=lambda x: (-x["age_bars"], x["dist_pct"], -x["strength"]))
    elif sort_mode == "Farthest from CMP (dist_pct desc)":
      results.sort(key=lambda x: (-x["dist_pct"], -x["strength"]))
    else:
      results.sort(key=lambda x: (x["dist_pct"], -x["strength"]))

    st.session_state["sd_results"] = results
    st.session_state["sd_dfs"] = dfs
    st.session_state["sd_stats"] = (fetched_ok, fetched_empty, len(results))

stats = st.session_state.get("sd_stats")
if stats:
  st.caption(f"Fetched OK: {stats[0]} | Empty/Failed: {stats[1]} | Boring Zones: {stats[2]}")

results = st.session_state.get("sd_results", [])
dfs = st.session_state.get("sd_dfs", {})

if results:
  z_col, t_col = st.columns([3, 1])
  labels = [
      f"{r['Symbol']} | {r['TF']}->{r.get('ltf','-')} | {r['pattern']}"
      f" ({r['type']}) | Age:{r.get('age_bars',0)} | {r['time']} |"
      f" D:{r['dist_pct']}% | S:{r['strength']}"
      for r in results
  ]
  selected_idx = z_col.selectbox("झोन चार्ट निवडा", range(len(labels)), format_func=lambda i: labels[i])
  zoom_tight = t_col.checkbox("Tight Pattern Zoom", value=True)
  chosen = results[selected_idx]
  sym, tf = chosen["Symbol"], chosen["TF"]
  st.plotly_chart(build_pattern_chart(dfs[(sym, tf)], sym, tf, chosen, zoom_tight=zoom_tight), use_container_width=True)
  table_rows = [{k: v for k, v in r.items() if k not in ("leg_in_idx", "base_start_idx", "base_end_idx", "leg_out_idx")} for r in results]
  st.dataframe(pd.DataFrame(table_rows), use_container_width=True)
else:
  st.info("स्कॅन केल्यानंतर येथे फक्त बोरिंग बेस असलेले खरे झोन दिसतील.")
