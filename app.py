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

TF_MAP = {
    "1m": ("1m", "5d", None),
    "3m": ("1m", "5d", "3min"),
    "5m": ("5m", "60d", None),
    "10m": ("5m", "60d", "10min"),
    "15m": ("15m", "60d", None),
    "30m": ("15m", "60d", "30min"),
    "1h": ("60m", "730d", None),
    "2h": ("60m", "730d", "2h"),
}


@st.cache_data(ttl=300, show_spinner=False)
def load_df(sym: str, tf: str) -> pd.DataFrame:
  iv, per, rule = TF_MAP[tf]
  df = yf.download(sym, period=per, interval=iv, progress=False, auto_adjust=False, threads=False)
  if df is None or df.empty:
    return pd.DataFrame()
  if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
  df = df.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
  if df.index.tzinfo is not None:
    df.index = df.index.tz_convert(IST)
  if rule:
    df = df.resample(rule, origin="start_day").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    ).dropna()
  return df


def find_zones(df: pd.DataFrame, pats: set[str], c3_ratio: float = 1.2) -> list[dict]:
  if len(df) < 10:
    return []
  cmp = float(df["Close"].iloc[-1])
  out = []
  for i in range(len(df) - 3):
    c1, c2, c3 = df.iloc[i], df.iloc[i + 1], df.iloc[i + 2]
    r1 = float(c1["High"] - c1["Low"])
    r2 = float(c2["High"] - c2["Low"])
    r3 = float(c3["High"] - c3["Low"])
    b1 = abs(float(c1["Close"] - c1["Open"]))
    b3 = abs(float(c3["Close"] - c3["Open"]))
    if r1 <= 0 or r2 <= 0 or r3 <= 0:
      continue
    # Boring < 0.5 * c1 आणि तिसरी इम्पल्स (c3) पहिल्यापेक्षा (c1) मोठी व स्ट्रॉन्ग
    if not (r2 < 0.5 * r1 and r3 > r1 * c3_ratio and b1 >= 0.45 * r1 and b3 >= 0.55 * r3):
      continue
    up1 = float(c1["Close"]) > float(c1["Open"])
    up3 = float(c3["Close"]) > float(c3["Open"])
    pat = ("RBR" if up3 else "RBD") if up1 else ("DBR" if up3 else "DBD")
    if pat not in pats:
      continue
    fut = df.iloc[i + 3 :]
    if up3:
      entry = round(float(max(c2["Open"], c2["Close"])), 2)
      sl = round(float(min(c1["Low"], c2["Low"], c3["Low"])), 2)
      if not fut.empty and (fut["Low"] <= entry).any():
        continue
    else:
      entry = round(float(min(c2["Open"], c2["Close"])), 2)
      sl = round(float(max(c1["High"], c2["High"], c3["High"])), 2)
      if not fut.empty and (fut["High"] >= entry).any():
        continue
    dist = round(abs(cmp - entry) / cmp * 100, 2)
    out.append({
        "pat": pat, "entry": entry, "sl": sl, "i": i,
        "c1_rng": round(r1, 2), "c3_rng": round(r3, 2),
        "age": len(df) - 1 - (i + 2), "dist_%": dist,
    })
  return out


st.set_page_config(page_title="4-Pattern S&D Scanner", layout="wide")
st.title("4-Pattern S&D Scanner (Strong C3 > C1)")

mode = st.selectbox("Symbols Mode", ["Nifty 50", "Nifty Next 50", "Both (Nifty 50 + Next 50)", "Custom"])
default_syms = (
    NIFTY_50 if mode == "Nifty 50"
    else NIFTY_NEXT_50 if mode == "Nifty Next 50"
    else list(dict.fromkeys(NIFTY_50 + NIFTY_NEXT_50)) if mode == "Both (Nifty 50 + Next 50)"
    else ["RELIANCE.NS", "HDFCBANK.NS", "TCS.NS", "INFY.NS", "SBIN.NS"]
)
syms = st.text_area("Symbols (.NS)", "\n".join(default_syms), height=100).splitlines()

tfs = st.multiselect("Timeframes", list(TF_MAP), default=["15m", "30m", "1h", "2h"])
pats = set(st.multiselect("Patterns", ["DBR", "DBD", "RBD", "RBR"], default=["DBR", "DBD", "RBD", "RBR"]))
c1, c2 = st.columns(2)
c3_ratio = c1.number_input("C3 / C1 Min Ratio", 1.0, 5.0, 1.2, 0.1)
near_pct = c2.number_input("Near CMP % (0 = All)", 0.0, 100.0, 15.0, 1.0)

if st.button("Scan", type="primary"):
  rows, dfs = [], {}
  sym_list = list(dict.fromkeys(x.strip().upper() for x in syms if x.strip()))
  for s in sym_list:
    for tf in tfs:
      df = load_df(s, tf)
      if df.empty:
        continue
      dfs[(s, tf)] = df
      for z in find_zones(df, pats, c3_ratio):
        rows.append({"sym": s, "tf": tf, **z})
  near = [r for r in rows if near_pct == 0 or r["dist_%"] <= near_pct]
  deep = sorted([r for r in rows if r["age"] >= 80], key=lambda x: -x["age"])[:25]
  final = {(r["sym"], r["tf"], r["pat"], r["entry"], r["sl"]): r for r in (near + deep)}
  st.session_state["res"] = (list(final.values()), dfs)

if "res" in st.session_state:
  final, dfs = st.session_state["res"]
  st.write(f"Zones: {len(final)}")
  if final:
    st.dataframe(
        pd.DataFrame([{k: v for k, v in r.items() if k != "i"} for r in final]),
        use_container_width=True, hide_index=True,
    )
    opts = [f"{k+1}. {r['sym']} [{r['tf']}] {r['pat']} E:{r['entry']} SL:{r['sl']}" for k, r in enumerate(final)]
    z = final[opts.index(st.selectbox("Select Zone", opts))]
    d_full = dfs[(z["sym"], z["tf"])]
    start_i = max(0, z["i"] - 10)
    d = d_full.iloc[start_i : z["i"] + 18]
    fig = go.Figure(go.Candlestick(
        x=d.index.strftime("%d %b %H:%M"),
        open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
    ))
    b_pos = z["i"] - start_i + 1
    fig.add_vrect(x0=b_pos - 0.45, x1=b_pos + 0.45, fillcolor="rgba(255,215,0,0.25)", line_width=0)
    fig.add_hline(y=z["entry"], line_dash="dash", line_color="orange", annotation_text=f"ENTRY {z['entry']}")
    fig.add_hline(y=z["sl"], line_dash="dot", line_color="cyan", annotation_text=f"SL {z['sl']}")
    fig.update_layout(xaxis_rangeslider_visible=False, height=450, template="plotly_dark", title=f"{z['sym']} [{z['tf']}] {z['pat']}")
    st.plotly_chart(fig, use_container_width=True)
