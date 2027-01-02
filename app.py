from zoneinfo import ZoneInfo
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
SYMS = ["RELIANCE.NS", "HDFCBANK.NS", "TCS.NS", "INFY.NS", "ICICIBANK.NS", "SBIN.NS"]
TFS = {"1D": ("1d", "max"), "1h": ("60m", "730d"), "15m": ("15m", "60d")}


@st.cache_data(ttl=300, show_spinner=False)
def load_df(sym, tf):
  iv, per = TFS[tf]
  df = yf.download(sym, period=per, interval=iv, progress=False, auto_adjust=False, threads=False)
  if df is None or df.empty:
    return pd.DataFrame()
  if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
  df = df.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
  if df.index.tzinfo is not None:
    df.index = df.index.tz_convert(IST)
  return df


def find_zones(df, pats):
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
    if not (r2 < 0.5 * r1 and b1 >= 0.45 * r1 and b3 >= 0.45 * r3):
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
    out.append({"pat": pat, "entry": entry, "sl": sl, "i": i, "age": len(df) - 1 - (i + 2), "dist_%": dist})
  return out


st.title("Simple 4-Pattern S&D Scanner")
syms = st.text_area("Symbols", "\n".join(SYMS), height=90).splitlines()
tfs = st.multiselect("Timeframes", list(TFS), default=["1D", "1h", "15m"])
pats = set(st.multiselect("Patterns", ["DBR", "DBD", "RBD", "RBR"], default=["DBR", "DBD", "RBD", "RBR"]))
near_pct = st.number_input("Near CMP % (0 = All)", 0.0, 100.0, 15.0, 1.0)

if st.button("Scan", type="primary"):
  rows, dfs = [], {}
  for s in [x.strip().upper() for x in syms if x.strip()]:
    for tf in tfs:
      df = load_df(s, tf)
      if df.empty:
        continue
      dfs[(s, tf)] = df
      for z in find_zones(df, pats):
        rows.append({"sym": s, "tf": tf, **z})
  near = [r for r in rows if near_pct == 0 or r["dist_%"] <= near_pct]
  deep = sorted([r for r in rows if r["age"] >= 80], key=lambda x: -x["age"])[:20]
  final = { (r["sym"], r["tf"], r["pat"], r["entry"], r["sl"]): r for r in (near + deep) }
  st.session_state["res"] = (list(final.values()), dfs)

if "res" in st.session_state:
  final, dfs = st.session_state["res"]
  st.write(f"Zones: {len(final)}")
  if final:
    st.dataframe(pd.DataFrame([{k: v for k, v in r.items() if k != "i"} for r in final]), use_container_width=True, hide_index=True)
    opts = [f"{k+1}. {r['sym']} [{r['tf']}] {r['pat']} E:{r['entry']} SL:{r['sl']}" for k, r in enumerate(final)]
    z = final[opts.index(st.selectbox("Select Zone", opts))]
    d = dfs[(z["sym"], z["tf"])].iloc[max(0, z["i"] - 10) : z["i"] + 18]
    fig = go.Figure(go.Candlestick(x=d.index.strftime("%d %b %H:%M"), open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"]))
    fig.add_vrect(x0=max(0, z["i"] - max(0, z["i"] - 10) + 0.6), x1=max(0, z["i"] - max(0, z["i"] - 10) + 1.4), fillcolor="rgba(255,215,0,0.25)", line_width=0)
    fig.add_hline(y=z["entry"], line_dash="dash", line_color="orange", annotation_text=f"ENTRY {z['entry']}")
    fig.add_hline(y=z["sl"], line_dash="dot", line_color="cyan", annotation_text=f"SL {z['sl']}")
    fig.update_layout(xaxis_rangeslider_visible=False, height=450, template="plotly_dark", title=f"{z['sym']} [{z['tf']}] {z['pat']}")
    st.plotly_chart(fig, use_container_width=True)
