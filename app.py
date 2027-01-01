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

ALL_TIMEFRAMES = ["1m", "3m", "5m", "10m", "15m", "30m", "1h", "2h"]

TIMEFRAME_MAP = {
    "1m": ("1m", None),
    "3m": ("1m", "3min"),
    "5m": ("5m", None),
    "10m": ("5m", "10min"),
    "15m": ("15m", None),
    "30m": ("30m", None),
    "1h": ("60m", None),
    "2h": ("60m", "2h"),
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
  effective_period = (
      "5d" if (yf_interval == "1m" and period not in ("1d", "5d")) else period
  )
  df = yf.download(
      symbol,
      period=effective_period,
      interval=yf_interval,
      progress=False,
      auto_adjust=False,
  )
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
        df.resample(resample_rule)
        .agg(agg)
        .dropna(subset=["Open", "High", "Low", "Close"])
    )
  return df


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
  high_low = df["High"] - df["Low"]
  high_prev = (df["High"] - df["Close"].shift(1)).abs()
  low_prev = (df["Low"] - df["Close"].shift(1)).abs()
  tr = pd.concat([high_low, high_prev, low_prev], axis=1).max(axis=1)
  return tr.rolling(period).mean()


def _is_boring(row, max_body_ratio: float = 0.50) -> bool:
  rng = float(row["High"] - row["Low"])
  if rng <= 0:
    return False
  return (abs(float(row["Close"] - row["Open"])) / rng) <= max_body_ratio


def _is_impulse(row, min_body_ratio: float, bullish: bool) -> bool:
  rng = float(row["High"] - row["Low"])
  if rng <= 0:
    return False
  body = abs(float(row["Close"] - row["Open"]))
  dir_ok = (
      (float(row["Close"]) > float(row["Open"]))
      if bullish
      else (float(row["Close"]) < float(row["Open"]))
  )
  return dir_ok and ((body / rng) >= min_body_ratio)


def _is_zone_fresh(
    df: pd.DataFrame, start_idx: int, zone_type: str, proximal: float
) -> bool:
  future = df.iloc[start_idx + 1 :]
  if future.empty:
    return True
  if zone_type == "Supply":
    return not bool((future["High"] >= proximal).any())
  return not bool((future["Low"] <= proximal).any())


def _match_timing(ts, timing_cfg) -> bool:
  if timing_cfg is None:
    return True
  mode, start_v, end_v = timing_cfg
  if mode == "dt":
    return True if ts.tzinfo is None else (start_v <= ts <= end_v)
  if not hasattr(ts, "time"):
    return True
  cur_t = ts.time()
  if start_v <= end_v:
    return start_v <= cur_t <= end_v
  return (cur_t >= start_v) or (cur_t <= end_v)


def detect_ravi_kumar_zones(
    df: pd.DataFrame,
    base_max_candles: int = 3,
    boring_body_ratio: float = 0.50,
    impulse_body_ratio: float = 0.60,
    legin_to_base_mult: float = 1.6,
    legin_atr_mult: float = 1.1,
    legout_to_base_mult: float = 2.2,
    min_leg_atr_mult: float = 1.2,
    fresh_only: bool = True,
    lookback_candles: int = 180,
    timing_cfg=None,
) -> list[dict]:
  zones = []
  if df is None or len(df) < 25:
    return zones

  atr = compute_atr(df, 14)
  start_i = max(16, len(df) - lookback_candles)
  end_i = len(df) - 1

  for leg_out_idx in range(start_i, end_i):
    ts = df.index[leg_out_idx]
    if not _match_timing(ts, timing_cfg):
      continue

    leg_out = df.iloc[leg_out_idx]
    lo_rng = float(leg_out["High"] - leg_out["Low"])
    cur_atr = (
        float(atr.iloc[leg_out_idx])
        if pd.notna(atr.iloc[leg_out_idx])
        else 0.0
    )
    if lo_rng <= 0 or cur_atr <= 0:
      continue

    for base_len in range(1, base_max_candles + 1):
      base_start = leg_out_idx - base_len
      base_end = leg_out_idx - 1
      leg_in_idx = base_start - 1
      if leg_in_idx < 1:
        continue

      base_df = df.iloc[base_start : base_end + 1]
      if not all(_is_boring(r, boring_body_ratio) for _, r in base_df.iterrows()):
        continue

      base_h = float(base_df["High"].max())
      base_l = float(base_df["Low"].min())
      base_rng = base_h - base_l
      if base_rng <= 0:
        continue

      if lo_rng < (legout_to_base_mult * base_rng) or lo_rng < (
          min_leg_atr_mult * cur_atr
      ):
        continue

      leg_in = df.iloc[leg_in_idx]
      li_rng = float(leg_in["High"] - leg_in["Low"])
      if li_rng < (legin_atr_mult * cur_atr) or li_rng < (
          legin_to_base_mult * base_rng
      ):
        continue

      li_bull = _is_impulse(leg_in, impulse_body_ratio, True)
      li_bear = _is_impulse(leg_in, impulse_body_ratio, False)
      lo_bull = _is_impulse(leg_out, impulse_body_ratio, True)
      lo_bear = _is_impulse(leg_out, impulse_body_ratio, False)

      pattern = zone_type = proximal = distal = None

      if li_bull and lo_bear and (float(leg_out["Close"]) < base_l):
        pattern, zone_type = "RBD", "Supply"
        proximal = max(
            float(base_df.iloc[-1]["Open"]), float(base_df.iloc[-1]["Close"])
        )
        distal = max(base_h, float(leg_in["High"]))
      elif li_bear and lo_bull and (float(leg_out["Close"]) > base_h):
        pattern, zone_type = "DBR", "Demand"
        proximal = min(
            float(base_df.iloc[-1]["Open"]), float(base_df.iloc[-1]["Close"])
        )
        distal = min(base_l, float(leg_in["Low"]))
      elif li_bear and lo_bear and (float(leg_out["Close"]) < base_l):
        pattern, zone_type = "DBD", "Supply"
        proximal = base_h
        distal = max(base_h, float(leg_in["High"]))
      elif li_bull and lo_bull and (float(leg_out["Close"]) > base_h):
        pattern, zone_type = "RBR", "Demand"
        proximal = base_l
        distal = min(base_l, float(leg_in["Low"]))

      if pattern is None or abs(distal - proximal) <= 0:
        continue

      is_fresh = _is_zone_fresh(df, leg_out_idx, zone_type, proximal)
      if fresh_only and not is_fresh:
        continue

      ts_str = (
          ts.strftime("%Y-%m-%d %H:%M") if hasattr(ts, "strftime") else str(ts)
      )
      strength = round(
          (li_rng / cur_atr)
          + (lo_rng / cur_atr)
          + (li_rng / base_rng)
          + (lo_rng / base_rng),
          2,
      )

      zones.append({
          "time": ts_str,
          "leg_in_idx": leg_in_idx,
          "base_start_idx": base_start,
          "base_end_idx": base_end,
          "leg_out_idx": leg_out_idx,
          "type": zone_type,
          "pattern": pattern,
          "base": base_len,
          "proximal": round(float(proximal), 2),
          "distal": round(float(distal), 2),
          "li_atr": round(float(li_rng / cur_atr), 2),
          "lo_atr": round(float(lo_rng / cur_atr), 2),
          "strength": strength,
          "fresh": "Yes" if is_fresh else "Tested",
      })

  zones.sort(key=lambda x: x["strength"], reverse=True)
  return zones


def build_pattern_chart(
    df: pd.DataFrame, sym: str, tf: str, zone: dict, zoom_tight: bool = True
) -> go.Figure:
  # पॅटर्नवर स्पष्ट फोकस: घट्ट झूम (12 कॅंडल्स आधी व 12 पुढे) किंवा थोडा मोठा संदर्भ
  pad_before = 12 if zoom_tight else 28
  pad_after = 12 if zoom_tight else 35
  win_start = max(0, zone["leg_in_idx"] - pad_before)
  win_end = min(len(df), zone["leg_out_idx"] + pad_after + 1)
  sub = df.iloc[win_start:win_end].copy()

  # सलग इंडेक्स वापरून intraday gaps मुळे चार्ट तुटणार नाही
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

  li_pos = zone["leg_in_idx"] - win_start
  bs_pos = zone["base_start_idx"] - win_start
  be_pos = zone["base_end_idx"] - win_start
  lo_pos = zone["leg_out_idx"] - win_start
  last_pos = len(x_labels) - 1

  # Base कॅंडल्सवर पिवळा/अंबर हायलाइट
  fig.add_vrect(
      x0=bs_pos - 0.45,
      x1=be_pos + 0.45,
      fillcolor="rgba(250, 204, 21, 0.22)",
      line_width=0,
      annotation_text=f"Base ({zone['base']})",
      annotation_position="top",
  )

  # Supply / Demand Zone Box (Proximal ते Distal)
  y_top = max(zone["proximal"], zone["distal"])
  y_bot = min(zone["proximal"], zone["distal"])
  fill = (
      "rgba(239, 68, 68, 0.24)"
      if zone["type"] == "Supply"
      else "rgba(34, 197, 94, 0.24)"
  )
  line_col = "#ef4444" if zone["type"] == "Supply" else "#22c55e"

  fig.add_shape(
      type="rect",
      x0=bs_pos - 0.45,
      x1=last_pos,
      y0=y_bot,
      y1=y_top,
      fillcolor=fill,
      line=dict(color=line_col, width=2),
  )

  # Proximal आणि Distal स्पष्ट रेषा
  fig.add_hline(
      y=zone["proximal"],
      line_dash="dash",
      line_color="#f59e0b",
      line_width=1.5,
      annotation_text=f"Proximal {zone['proximal']}",
      annotation_position="top left",
  )
  fig.add_hline(
      y=zone["distal"],
      line_dash="dot",
      line_color=line_col,
      line_width=1.5,
      annotation_text=f"Distal {zone['distal']}",
      annotation_position="bottom left",
  )

  # Leg-In आणि Leg-Out लेबल्स
  fig.add_annotation(
      x=x_labels[li_pos],
      y=float(sub.iloc[li_pos]["High"]),
      text=f"Leg-In ({zone['li_atr']}x ATR)",
      showarrow=True,
      arrowhead=2,
      arrowcolor="#38bdf8",
      bgcolor="#0f172a",
      bordercolor="#38bdf8",
      yshift=14,
  )
  fig.add_annotation(
      x=x_labels[lo_pos],
      y=float(sub.iloc[lo_pos]["Low"]),
      text=f"Leg-Out ({zone['lo_atr']}x ATR)",
      showarrow=True,
      arrowhead=2,
      arrowcolor="#f97316",
      bgcolor="#0f172a",
      bordercolor="#f97316",
      yshift=-18,
  )

  # पॅटर्नच्या रेंजवर घट्ट Y-Axis (बॅकग्राउंड स्पाईकमुळे चार्ट दबू नये म्हणून)
  pat_slice = sub.iloc[max(0, li_pos - 2) : min(len(sub), lo_pos + 4)]
  y_min = min(float(pat_slice["Low"].min()), y_bot)
  y_max = max(float(pat_slice["High"].max()), y_top)
  margin = max((y_max - y_min) * 0.12, 0.5)

  fig.update_layout(
      title=(
          f"{sym} [{tf}] — {zone['pattern']} ({zone['type']}) | "
          f"Strength: {zone['strength']} | {zone['time']}"
      ),
      xaxis_rangeslider_visible=False,
      yaxis=dict(range=[y_min - margin, y_max + margin]),
      height=560,
      template="plotly_dark",
      margin=dict(l=15, r=15, t=60, b=20),
  )
  return fig


st.set_page_config(page_title="NSE S&D Pattern Chart", layout="wide")
st.title("NSE Supply & Demand — Pattern Chart Viewer")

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
    "Timeframes (हवे ते निवडा)",
    ALL_TIMEFRAMES,
    default=["15m", "1h"],
    disabled=all_timeframes,
)
active_tfs = ALL_TIMEFRAMES if all_timeframes else selected_tfs

c1, c2, c3 = st.columns(3)
period = c1.selectbox("Period", ["5d", "1mo", "3mo", "6mo"], index=1)
lookback = c2.number_input(
    "Lookback Candles", min_value=50, max_value=400, value=180, step=20
)
top_n = c3.number_input(
    "Top Zones / Stock / TF", min_value=1, max_value=5, value=2, step=1
)

patterns = st.multiselect(
    "Patterns",
    ["RBD", "DBR", "DBD", "RBR"],
    default=["RBD", "DBR", "DBD", "RBR"],
)

f1, f2, f3, f4 = st.columns(4)
base_max = f1.selectbox("Max Base Candles", [1, 2, 3], index=2)
impulse_ratio = f2.slider("Impulse Body Ratio", 0.45, 0.80, 0.60, 0.05)
legin_atr = f3.slider("Leg-in / ATR Min", 0.6, 2.5, 1.1, 0.1)
legout_mult = f4.slider("Leg-out / Base Min", 1.5, 4.0, 2.2, 0.1)

t_chk, t_box, t_custom = st.columns([1.1, 1.5, 1.4])
use_time_filter = t_chk.checkbox("Time Filter (IST)", value=False)
timing_slot = t_box.selectbox(
    "Timing (IST)",
    [
        "09:15-15:30",
        "09:15-10:30",
        "10:30-13:30",
        "13:30-15:30",
        "Last 60m",
        "Custom",
    ],
    disabled=not use_time_filter,
)
custom_timing = t_custom.text_input(
    "Custom HH:MM-HH:MM",
    value="09:15-15:15",
    disabled=not (use_time_filter and timing_slot == "Custom"),
)

fresh_only = st.checkbox("Fresh / Untested Zones Only", value=True)

if st.button("Scan & Show Pattern Chart", type="primary"):
  if not active_tfs:
    st.warning("कमीत कमी एक Timeframe निवडा किंवा 'All Timeframes' टिक करा.")
  else:
    symbols = list(
        dict.fromkeys(
            s.strip().upper() for s in symbols_raw.splitlines() if s.strip()
        )
    )
    timing_cfg = (
        _parse_timing_range(timing_slot, custom_timing, IST)
        if use_time_filter
        else None
    )

    results = []
    dfs = {}
    total_steps = max(1, len(symbols) * len(active_tfs))
    step = 0
    progress = st.progress(0)

    for sym in symbols:
      for tf in active_tfs:
        df = fetch_ohlc(sym, tf, period)
        if not df.empty:
          dfs[(sym, tf)] = df
          zones = detect_ravi_kumar_zones(
              df,
              base_max_candles=int(base_max),
              impulse_body_ratio=impulse_ratio,
              legin_atr_mult=legin_atr,
              legout_to_base_mult=legout_mult,
              fresh_only=fresh_only,
              lookback_candles=int(lookback),
              timing_cfg=timing_cfg,
          )
          matched = [z for z in zones if z["pattern"] in patterns][: int(top_n)]
          for z in matched:
            results.append({"Symbol": sym, "TF": tf, **z})
        step += 1
        progress.progress(step / total_steps)

    st.session_state["sd_results"] = results
    st.session_state["sd_dfs"] = dfs

results = st.session_state.get("sd_results", [])
dfs = st.session_state.get("sd_dfs", {})

if results:
  z_col, t_col = st.columns([3, 1])
  labels = [
      f"{r['Symbol']} | {r['TF']} | {r['pattern']} ({r['type']}) | {r['time']} | S:{r['strength']}"
      for r in results
  ]
  selected_idx = z_col.selectbox(
      "पॅटर्न चार्ट निवडा", range(len(labels)), format_func=lambda i: labels[i]
  )
  zoom_tight = t_col.checkbox("Tight Pattern Zoom", value=True)

  chosen = results[selected_idx]
  sym, tf = chosen["Symbol"], chosen["TF"]
  st.plotly_chart(
      build_pattern_chart(
          dfs[(sym, tf)], sym, tf, chosen, zoom_tight=zoom_tight
      ),
      use_container_width=True,
  )

  table_rows = [
      {
          k: v
          for k, v in r.items()
          if k
          not in ("leg_in_idx", "base_start_idx", "base_end_idx", "leg_out_idx")
      }
      for r in results
  ]
  st.dataframe(pd.DataFrame(table_rows), use_container_width=True)
else:
  st.info("स्कॅन केल्यावर येथे पूर्ण पॅटर्न चार्ट दिसेल.")
