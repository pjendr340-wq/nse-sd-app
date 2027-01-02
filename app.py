from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")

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
    "1m": ("1m", None), "3m": ("1m", "3min"), "5m": ("5m", None),
    "10m": ("5m", "10min"), "15m": ("15m", None), "30m": ("30m", None),
    "1h": ("60m", None), "75m": ("15m", "75min"), "2h": ("60m", "2h"),
    "125m": ("5m", "125min"), "1D": ("1d", None),
}

CACHE_VER = "ravi_1_to_3_base_v1"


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
def fetch_ohlc(symbol: str, tf_label: str, period: str, cache_ver: str = CACHE_VER) -> pd.DataFrame:
  _ = cache_ver
  yf_interval, resample_rule = TIMEFRAME_MAP[tf_label]
  effective_period = period
  if yf_interval == "1m" and period not in ("1d", "5d"):
    effective_period = "5d"
  elif yf_interval in ("5m", "15m", "30m") and period in ("1y", "2y", "5y", "10y", "5000d", "max"):
    effective_period = "60d"
  elif yf_interval == "60m" and period in ("5y", "10y", "5000d", "max"):
    effective_period = "730d"
  elif yf_interval == "1d" and period in ("5d", "1mo", "5000d"):
    effective_period = "max"

  df = pd.DataFrame()
  try:
    df = yf.download(symbol, period=effective_period, interval=yf_interval, progress=False, auto_adjust=False, threads=False)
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
  if len([c for c in ["Open", "High", "Low", "Close"] if c in df.columns]) < 4:
    return pd.DataFrame()
  df = df.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
  if df.index.tzinfo is not None:
    df.index = df.index.tz_convert(IST)
  if resample_rule:
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in df.columns:
      agg["Volume"] = "sum"
    df = df.resample(resample_rule, origin="start_day").agg(agg).dropna(subset=["Open", "High", "Low", "Close"])
  return df


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
  tr = pd.concat([
      df["High"] - df["Low"],
      (df["High"] - df["Close"].shift(1)).abs(),
      (df["Low"] - df["Close"].shift(1)).abs(),
  ], axis=1).max(axis=1)
  return tr.rolling(period).mean()


def _is_zone_fresh(df: pd.DataFrame, start_idx: int, zone_type: str, proximal: float, distal: float, cur_price: float) -> bool:
  future = df.iloc[start_idx + 1 :]
  if future.empty:
    return True
  tol = max(abs(proximal) * 1e-4, 1e-6)
  if zone_type == "Supply":
    return (not bool((future["High"] >= (proximal - tol)).any())) and (cur_price < (distal - tol))
  return (not bool((future["Low"] <= (proximal + tol)).any())) and (cur_price > (distal + tol))


def _match_timing(ts, timing_cfg, tf_label: str) -> bool:
  if timing_cfg is None or tf_label == "1D":
    return True
  mode, start_v, end_v = timing_cfg
  if mode == "dt":
    return True if ts.tzinfo is None else (start_v <= ts <= end_v)
  if not hasattr(ts, "time"):
    return True
  cur_t = ts.time()
  return (start_v <= cur_t <= end_v) if start_v <= end_v else ((cur_t >= start_v) or (cur_t <= end_v))


def detect_demand_supply_zones_app(
    df: pd.DataFrame,
    tf_label: str = "15m",
    impulse_min_atr: float = 0.65,
    leg_out_min_atr: float = 1.15,
    fresh_only: bool = True,
    lookback_candles: int = 0,
    timing_cfg=None,
    max_zone_width_pct: float = 8.0,
    strict_boring: bool = False,
    max_base_candles: int = 3,
    debug_stats: dict | None = None,
    clean_df_out: list[pd.DataFrame] | None = None,
) -> list[dict]:
  _ = fresh_only
  dbg = {"c2_fail": 0, "c3_vs_c1_fail": 0, "pat_fail": 0, "width_fail": 0, "fresh_fail": 0}
  if df is None or len(df) < 20:
    if debug_stats is not None:
      debug_stats.update(dbg)
    return []

  work = df.copy()
  work["Range"] = work["High"] - work["Low"]
  work["Body"] = (work["Close"] - work["Open"]).abs()
  work = work[work["Range"] > 0]
  if len(work) < 20:
    if debug_stats is not None:
      debug_stats.update(dbg)
    return []
  if clean_df_out is not None:
    clean_df_out.append(work)

  orig_idx = work.index
  atr = compute_atr(work, 14)
  cur_price = float(work["Close"].iloc[-1])

  body_pct = work["Body"] / work["Range"]
  is_exciting = body_pct > 0.50
  bor_cap = 0.40 if strict_boring else 0.50
  is_boring = body_pct <= bor_cap

  start_i = 15 if lookback_candles <= 0 else max(15, len(work) - int(lookback_candles))
  leg_out_atr = max(float(impulse_min_atr), float(leg_out_min_atr))
  w_cap = float(max_zone_width_pct) if float(max_zone_width_pct) > 0 else 999.0
  max_base = max(1, min(3, int(max_base_candles)))

  zones: list[dict] = []
  n = len(work)

  for i in range(start_i, n - 2):
    if not bool(is_exciting.iloc[i]):
      continue

    leg_in = work.iloc[i]
    leg_in_rng = float(leg_in["Range"])
    leg_in_color = "GREEN" if float(leg_in["Close"]) > float(leg_in["Open"]) else "RED"
    cur_atr = float(atr.iloc[i]) if pd.notna(atr.iloc[i]) else 0.0
    if cur_atr <= 0 or leg_in_rng < float(impulse_min_atr) * cur_atr:
      continue

    added_for_i = False
    for base_len in range(1, max_base + 1):
      leg_out_idx = i + base_len + 1
      if leg_out_idx >= n - 1:
        break

      base_slice = work.iloc[i + 1 : leg_out_idx]
      if not bool(is_boring.iloc[i + 1 : leg_out_idx].all()):
        dbg["c2_fail"] += 1
        break

      leg_out = work.iloc[leg_out_idx]
      ts_out = orig_idx[leg_out_idx]
      if not _match_timing(ts_out, timing_cfg, tf_label):
        continue

      leg_out_rng = float(leg_out["Range"])
      if not bool(is_exciting.iloc[leg_out_idx]) or leg_out_rng < leg_out_atr * cur_atr:
        dbg["pat_fail"] += 1
        continue

      if leg_out_rng <= float(base_slice["Range"].max()):
        dbg["c3_vs_c1_fail"] += 1
        continue

      leg_out_color = "GREEN" if float(leg_out["Close"]) > float(leg_out["Open"]) else "RED"
      full_slice = work.iloc[i : leg_out_idx + 1]

      if leg_out_color == "GREEN":
        ztype = "Demand"
        rk_pat = "DBR" if leg_in_color == "RED" else "RBR"
        prox = float(base_slice[["Open", "Close"]].max(axis=1).max())
        dist = float(full_slice["Low"].min())
        if prox <= dist:
          continue
        width_pct = (prox - dist) / prox * 100.0
      else:
        ztype = "Supply"
        rk_pat = "RBD" if leg_in_color == "GREEN" else "DBD"
        prox = float(base_slice[["Open", "Close"]].min(axis=1).min())
        dist = float(full_slice["High"].max())
        if dist <= prox:
          continue
        width_pct = (dist - prox) / dist * 100.0

      if not (0.05 <= width_pct <= w_cap):
        dbg["width_fail"] += 1
        continue

      if not _is_zone_fresh(work, leg_out_idx, ztype, prox, dist, cur_price):
        dbg["fresh_fail"] += 1
        continue

      li_atr = round(leg_in_rng / cur_atr, 2)
      lo_atr = round(leg_out_rng / cur_atr, 2)
      strength = round(li_atr + lo_atr, 2)
      mid = round((prox + dist) / 2.0, 2)
      dist_pct = round(abs(cur_price - mid) / cur_price * 100.0, 2) if cur_price > 0 else 0.0
      ts_str = ts_out.strftime("%Y-%m-%d %H:%M") if hasattr(ts_out, "strftime") else str(ts_out)

      zones.append({
          "time": ts_str,
          "leg_in_idx": i,
          "base_start_idx": i + 1,
          "base_end_idx": leg_out_idx - 1,
          "leg_out_idx": leg_out_idx,
          "type": ztype,
          "rk_pattern": rk_pat,
          "pattern": f"{rk_pat} ({base_len}-Base <=50%)",
          "proximal": round(prox, 2),
          "distal": round(dist, 2),
          "midpoint": mid,
          "dist_pct": dist_pct,
          "li_atr": li_atr,
          "lo_atr": lo_atr,
          "strength": strength,
          "fresh": "UNTESTED",
      })
      added_for_i = True

    if not added_for_i:
      dbg["pat_fail"] += 1

  if debug_stats is not None:
    debug_stats.update(dbg)

  deduped: list[dict] = []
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


def build_pattern_chart(df: pd.DataFrame, sym: str, tf: str, zone: dict, zoom_tight: bool = True) -> go.Figure:
  pad_before, pad_after = (12, 12) if zoom_tight else (28, 35)
  win_start = max(0, int(zone["leg_in_idx"]) - pad_before)
  win_end = min(len(df), int(zone["leg_out_idx"]) + pad_after + 1)
  sub = df.iloc[win_start:win_end].copy()
  if sub.empty:
    sub = df.tail(30).copy()
  x_labels = [t.strftime("%d %b %H:%M") if hasattr(t, "strftime") else str(t) for t in sub.index]
  fig = go.Figure(data=[go.Candlestick(
      x=x_labels, open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"],
      increasing_line_color="#16a34a", increasing_fillcolor="#22c55e",
      decreasing_line_color="#dc2626", decreasing_fillcolor="#ef4444", name=sym,
  )])
  bs_pos = int(zone["base_start_idx"]) - win_start
  be_end = int(zone["base_end_idx"]) - win_start + 4
  last_pos = max(0, len(x_labels) - 1)
  y_top, y_bot = max(float(zone["proximal"]), float(zone["distal"])), min(float(zone["proximal"]), float(zone["distal"]))
  line_col = "#22c55e" if zone["type"] == "Demand" else "#ef4444"
  fig.add_shape(type="rect", x0=max(0, bs_pos - 0.45), x1=last_pos, y0=y_bot, y1=y_top, fillcolor="rgba(250,204,21,0.22)", line=dict(color=line_col, width=2))
  fig.add_hline(y=zone["proximal"], line_dash="dash", line_color="#f59e0b", line_width=1.6, annotation_text=f"ENTRY {zone['proximal']}", annotation_position="top right")
  fig.add_hline(y=zone["distal"], line_dash="dot", line_color=line_col, line_width=1.6, annotation_text=f"SL {zone['distal']}", annotation_position="bottom right")
  s_idx = max(0, min(bs_pos - 2, len(sub)))
  e_idx = max(s_idx, min(len(sub), be_end))
  pat_slice = sub.iloc[s_idx:e_idx]
  if pat_slice.empty:
    pat_slice = sub
  y_min, y_max = min(float(pat_slice["Low"].min()), y_bot), max(float(pat_slice["High"].max()), y_top)
  margin = max((y_max - y_min) * 0.20, 0.5)
  fig.update_layout(
      title=dict(text=f"{sym} [{tf}] {zone['pattern']} ({zone['type']}) [UNTESTED] | E:{zone['proximal']} | SL:{zone['distal']} | D:{zone['dist_pct']}%", font=dict(size=12), y=0.97),
      xaxis_rangeslider_visible=False, yaxis=dict(range=[y_min - margin, y_max + margin]),
      height=560, template="plotly_dark", margin=dict(l=15, r=15, t=95, b=20),
  )
  return fig


def filter_only_untested(items: list[dict]) -> list[dict]:
  return [
      r for r in items
      if str(r.get("fresh", "")).upper() == "UNTESTED"
      and "TESTED" not in str(r.get("fresh", "")).upper()
  ]


def select_zones_keep_deep_and_close(results: list[dict], per_pair_each: int = 3) -> list[dict]:
  fresh_items = filter_only_untested(results)
  if not fresh_items:
    return []
  buckets: dict[tuple, list[dict]] = {}
  for r in fresh_items:
    buckets.setdefault((r["Symbol"], r["TF"]), []).append(r)

  picked, seen = [], set()
  for _, grp in buckets.items():
    oldest = sorted(grp, key=lambda x: (-int(x.get("age_bars", 0)), -float(x.get("strength", 0.0))))[:per_pair_each]
    closest = sorted(grp, key=lambda x: (float(x.get("dist_pct", 9999.0)), -float(x.get("strength", 0.0))))[:per_pair_each]
    for item in closest + oldest:
      key = (item["Symbol"], item["TF"], item["rk_pattern"], item["proximal"], item["distal"])
      if key in seen:
        continue
      seen.add(key)
      picked.append(item)

  quality = [
      x for x in picked
      if float(x.get("strength", 0.0)) >= 1.8
      and float(x.get("lo_atr", 0.0)) >= 1.15
  ]
  final_list = quality if quality else picked
  final_list.sort(key=lambda x: (float(x.get("dist_pct", 9999.0)), -float(x.get("strength", 0.0))))
  return filter_only_untested(final_list)
st.set_page_config(page_title="NSE Untested 4 S&D Scanner", layout="wide")
st.title("NSE Supply & Demand — DBR/DBD + RBR/RBD (1-3 Base Quality)")
st.caption(f"IST: {datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S')} | Tested Zones: BLOCKED")

preset = st.selectbox("Index Preset", ["Nifty 50", "Nifty Next 50", "Both (Nifty 50 + Next 50)", "Custom"])
default_syms = (
    NIFTY_50 if preset == "Nifty 50"
    else NIFTY_NEXT_50 if preset == "Nifty Next 50"
    else list(dict.fromkeys(NIFTY_50 + NIFTY_NEXT_50)) if preset == "Both (Nifty 50 + Next 50)"
    else NIFTY_50[:10]
)
symbols_raw = st.text_area("Symbols (.NS)", "\n".join(default_syms), height=120)

tf_chk, tf_multi = st.columns([1.2, 2.8])
all_timeframes = tf_chk.checkbox("All Timeframes", value=False)
selected_tfs = tf_multi.multiselect("Timeframes", ALL_TIMEFRAMES, default=["1D", "2h", "1h", "30m", "15m", "10m", "5m", "3m"], disabled=all_timeframes)
active_tfs = ALL_TIMEFRAMES if all_timeframes else selected_tfs

c1, c2, c3, c4, c5 = st.columns(5)
period = c1.selectbox("Period", ["5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "5000d", "max"], index=9)
lookback = c2.number_input("Lookback Candles (0=All)", min_value=0, max_value=20000, value=0, step=500)
top_n = c3.number_input("Top Zones / Stock / TF (0=All)", min_value=0, max_value=100, value=0, step=5)
min_dist_pct = c4.number_input("Min Distance % (0=All)", min_value=0.0, max_value=50.0, value=0.0, step=0.5)
max_dist_pct = c5.number_input("Max Distance % (0=All)", min_value=0.0, max_value=50.0, value=0.0, step=0.5)

s_col, w_col, l_col = st.columns([2.0, 1.0, 1.0])
sort_mode = s_col.selectbox(
    "Zone Priority / Sort",
    [
        "Deepest + Closest (Balanced)",
        "Deepest History (oldest untested first)",
        "Closest to CMP (dist_pct asc)",
        "Farthest from CMP (dist_pct desc)",
    ],
)
max_zone_width_pct = w_col.number_input("Max Zone Width % (0=All)", min_value=0.0, max_value=30.0, value=8.0, step=0.5)
leg_out_min_atr = l_col.number_input("Leg-Out ATR", min_value=0.5, max_value=4.0, value=1.15, step=0.05)

rk_patterns = st.multiselect("4 Patterns", ["DBR", "DBD", "RBR", "RBD"], default=["DBR", "DBD", "RBR", "RBD"])
impulse_min_atr = st.slider("Impulse Min ATR", 0.50, 2.50, 0.65, 0.05)
strict_boring = st.checkbox("Strict Boring (0.40x)", value=False)

t_chk, t_box, t_custom = st.columns([1.1, 1.5, 1.4])
use_time_filter = t_chk.checkbox("Time Filter (IST)", value=False)
timing_slot = t_box.selectbox("Timing (IST)", ["09:15-15:30", "09:15-10:30", "10:30-13:30", "13:30-15:30", "Last 60m", "Custom"], disabled=not use_time_filter)
custom_timing = t_custom.text_input("Custom HH:MM-HH:MM", value="09:15-15:15", disabled=not (use_time_filter and timing_slot == "Custom"))

if st.button("Scan & Show Pattern Chart", type="primary"):
  st.session_state.pop("sd_results", None)
  if not active_tfs:
    st.warning("कमीत कमी एक Timeframe निवडा.")
  else:
    symbols = list(dict.fromkeys(s.strip().upper() for s in symbols_raw.splitlines() if s.strip()))
    timing_cfg = _parse_timing_range(timing_slot, custom_timing, IST) if use_time_filter else None
    results, dfs, seen_keys = [], {}, set()
    dbg_total = {"c2_fail": 0, "c3_vs_c1_fail": 0, "pat_fail": 0, "width_fail": 0, "fresh_fail": 0}
    total_steps = max(1, len(symbols) * len(active_tfs))
    step = fetched_ok = fetched_empty = 0
    progress = st.progress(0)

    for sym in symbols:
      for tf in active_tfs:
        df = fetch_ohlc(sym, tf, period, CACHE_VER)
        if not df.empty:
          fetched_ok += 1
          d_one = {}
          clean_holder: list[pd.DataFrame] = []
          zones = detect_demand_supply_zones_app(
              df, tf_label=tf, impulse_min_atr=float(impulse_min_atr),
              leg_out_min_atr=float(leg_out_min_atr), fresh_only=True,
              lookback_candles=int(lookback), timing_cfg=timing_cfg,
              max_zone_width_pct=float(max_zone_width_pct),
              strict_boring=bool(strict_boring), max_base_candles=3,
              debug_stats=d_one, clean_df_out=clean_holder,
          )
          dfs[(sym, tf)] = clean_holder[0] if clean_holder else df
          for k, v in d_one.items():
            dbg_total[k] += v
          matched = [z for z in zones if z["rk_pattern"] in rk_patterns and z.get("fresh") == "UNTESTED"]
          if float(min_dist_pct) > 0:
            matched = [z for z in matched if z["dist_pct"] >= float(min_dist_pct)]
          if float(max_dist_pct) > 0:
            matched = [z for z in matched if z["dist_pct"] <= float(max_dist_pct)]
          work_df = dfs[(sym, tf)]
          last_idx, last_ts = len(work_df) - 1, work_df.index[-1]
          for z in matched:
            k = (sym, tf, z["rk_pattern"], z["proximal"], z["distal"])
            if k in seen_keys:
              continue
            seen_keys.add(k)
            age_bars = max(0, last_idx - int(z["leg_out_idx"]))
            z_ts = work_df.index[int(z["leg_out_idx"])]
            hist_days = (last_ts - z_ts).days if hasattr(last_ts - z_ts, "days") else age_bars
            results.append({"Symbol": sym, "TF": tf, "age_bars": age_bars, "hist_days": max(0, int(hist_days)), **z})
        else:
          fetched_empty += 1
        step += 1
        progress.progress(step / total_steps)

    raw_results = filter_only_untested(results)
    st.session_state["sd_raw_cnt"] = len(raw_results)

    if sort_mode == "Deepest + Closest (Balanced)":
      selected = select_zones_keep_deep_and_close(raw_results, per_pair_each=3)
      results = selected if selected else sorted(raw_results, key=lambda x: (float(x.get("dist_pct", 9999.0)), -float(x.get("strength", 0.0))))
    elif sort_mode == "Deepest History (oldest untested first)":
      results = sorted(raw_results, key=lambda x: (-int(x.get("age_bars", 0)), float(x.get("dist_pct", 9999.0)), -float(x.get("strength", 0.0))))
    elif sort_mode == "Farthest from CMP (dist_pct desc)":
      results = sorted(raw_results, key=lambda x: (-float(x.get("dist_pct", 0.0)), -float(x.get("strength", 0.0))))
    else:
      results = sorted(raw_results, key=lambda x: (float(x.get("dist_pct", 9999.0)), -int(x.get("age_bars", 0)), -float(x.get("strength", 0.0))))

    if int(top_n) > 0:
      results = results[: int(top_n)]
    results = filter_only_untested(results)

    st.session_state["sd_results"] = results
    st.session_state["sd_dfs"] = dfs
    st.session_state["sd_stats"] = (fetched_ok, fetched_empty, len(results))
    st.session_state["sd_dbg"] = dbg_total

stats = st.session_state.get("sd_stats")
if stats:
  st.caption(f"Fetched OK: {stats[0]} | Empty/Failed: {stats[1]} | Untested Zones: {stats[2]}")
  st.caption(f"Raw before filter: {st.session_state.get('sd_raw_cnt', 0)} | Debug: {st.session_state.get('sd_dbg', {})}")

results = filter_only_untested(st.session_state.get("sd_results", []))
dfs = st.session_state.get("sd_dfs", {})

if results:
  z_col, t_col = st.columns([3, 1])
  labels = [
      f"{r['Symbol']} | {r['TF']} | {r['pattern']} ({r['type']}) | "
      f"{r.get('fresh','UNTESTED')} | Bars:{r.get('age_bars',0)} | Days:{r.get('hist_days',0)} | "
      f"{r['time']} | D:{r['dist_pct']}% | S:{r['strength']}"
      for r in results
  ]
  selected_idx = z_col.selectbox("Zone", range(len(labels)), format_func=lambda i: labels[i])
  zoom_tight = t_col.checkbox("Tight Zoom", value=True)
  chosen = results[selected_idx]
  df_sel = dfs.get((chosen["Symbol"], chosen["TF"]))
  if df_sel is not None and not df_sel.empty:
    st.plotly_chart(build_pattern_chart(df_sel, chosen["Symbol"], chosen["TF"], chosen, zoom_tight=zoom_tight), use_container_width=True)
