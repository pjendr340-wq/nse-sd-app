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
def _is_strong_impulse(
    row,
    atr_val: float,
    direction: str,
    min_atr_mult: float = 0.80,
    min_body_ratio: float = 0.55,
) -> bool:
  o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
  rng = h - l
  body = abs(c - o)
  if atr_val <= 0 or rng < min_atr_mult * atr_val or body < min_body_ratio * rng:
    return False
  return (c > o) if direction == "up" else (c < o)


def _is_small_boring(row, atr_val: float, leg_in_rng: float) -> bool:
  o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
  rng = h - l
  body = abs(c - o)
  if atr_val <= 0 or rng <= 0 or rng > 0.65 * atr_val or body > 0.55 * rng:
    return False
  if leg_in_rng > 0 and rng > 0.65 * leg_in_rng:
    return False
  return True


def detect_untested_midpoint_zones(df: pd.DataFrame, tf_label: str) -> list[dict]:
  zones = []
  if df is None or len(df) < 20:
    return zones
  cur_price = float(df["Close"].iloc[-1])
  atr = compute_atr(df, 14)

  for i in range(15, len(df) - 1):
    cur_atr = float(atr.iloc[i]) if pd.notna(atr.iloc[i]) else 0.0
    if cur_atr <= 0:
      continue
    c1, c2, c3 = df.iloc[i - 2], df.iloc[i - 1], df.iloc[i]
    c1_rng = float(c1["High"] - c1["Low"])
    c3_rng = float(c3["High"] - c3["Low"])
    if not _is_small_boring(c2, cur_atr, c1_rng):
      continue

    c2_top = max(float(c2["Open"]), float(c2["Close"]))
    c2_bot = min(float(c2["Open"]), float(c2["Close"]))
    ts3 = df.index[i]
    ts_str = ts3.strftime("%Y-%m-%d %H:%M") if hasattr(ts3, "strftime") else str(ts3)
    leg_out_atr = max(IMPULSE_MIN_ATR, LEG_OUT_MIN_ATR)

    if _is_strong_impulse(c3, cur_atr, "up", leg_out_atr, LEG_OUT_BODY_RATIO) and c3_rng >= LEG_OUT_VS_LEG_IN * c1_rng:
      if _is_strong_impulse(c1, cur_atr, "down", IMPULSE_MIN_ATR):
        pat = "DBR"
      elif _is_strong_impulse(c1, cur_atr, "up", IMPULSE_MIN_ATR):
        pat = "RBR"
      else:
        pat = None
      if pat:
        proximal, distal = c2_top, float(c2["Low"])
        if proximal > distal:
          width_pct = (proximal - distal) / proximal * 100
          if 0.10 <= width_pct and (MAX_ZONE_WIDTH_PCT <= 0 or width_pct <= MAX_ZONE_WIDTH_PCT):
            if _is_zone_fresh(df, i, "Demand", proximal, distal, cur_price):
              mid = round((proximal + distal) / 2, 2)
              dist_pct = round(abs(cur_price - mid) / cur_price * 100, 2) if cur_price > 0 else 0.0
              zones.append({
                  "tf": tf_label, "type": "Demand", "pattern": pat, "time": ts_str,
                  "proximal": round(proximal, 2), "distal": round(distal, 2),
                  "midpoint": mid, "cmp": round(cur_price, 2), "dist_pct": dist_pct,
              })

    if _is_strong_impulse(c3, cur_atr, "down", leg_out_atr, LEG_OUT_BODY_RATIO) and c3_rng >= LEG_OUT_VS_LEG_IN * c1_rng:
      if _is_strong_impulse(c1, cur_atr, "up", IMPULSE_MIN_ATR):
        pat = "RBD"
      elif _is_strong_impulse(c1, cur_atr, "down", IMPULSE_MIN_ATR):
        pat = "DBD"
      else:
        pat = None
      if pat:
        proximal, distal = c2_bot, float(c2["High"])
        if distal > proximal:
          width_pct = (distal - proximal) / distal * 100
          if 0.10 <= width_pct and (MAX_ZONE_WIDTH_PCT <= 0 or width_pct <= MAX_ZONE_WIDTH_PCT):
            if _is_zone_fresh(df, i, "Supply", proximal, distal, cur_price):
              mid = round((proximal + distal) / 2, 2)
              dist_pct = round(abs(cur_price - mid) / cur_price * 100, 2) if cur_price > 0 else 0.0
              zones.append({
                  "tf": tf_label, "type": "Supply", "pattern": pat, "time": ts_str,
                  "proximal": round(proximal, 2), "distal": round(distal, 2),
                  "midpoint": mid, "cmp": round(cur_price, 2), "dist_pct": dist_pct,
              })
  return zones


def send_telegram(token: str, chat_id: str, text: str) -> bool:
  url = f"https://api.telegram.org/bot{token}/sendMessage"
  resp = requests.post(
      url,
      json={
          "chat_id": chat_id,
          "text": text,
          "parse_mode": "Markdown",
          "disable_web_page_preview": True,
      },
      timeout=10,
  )
  return resp.ok


def main() -> None:
  token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
  chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
  if not token or not chat_id:
    print("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID")
    return

  sent = load_sent_alerts()
  now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
  sent_count = 0

  for sym in SYMBOLS:
    for tf in TIMEFRAME_MAP:
      df = fetch_ohlc(sym, tf)
      if df.empty:
        continue
      for z in detect_untested_midpoint_zones(df, tf):
        if z["dist_pct"] > NEAR_CMP_PCT:
          continue
        key = f"{sym}|{z['tf']}|{z['pattern']}|{z['proximal']}|{z['distal']}|{z['midpoint']}"
        if key in sent:
          continue
        msg = (
            f"🎯 *UNTESTED MIDPOINT ALERT*\n"
            f"• Stock: `{sym}` | TF: `{z['tf']}` | `{z['pattern']}` ({z['type']})\n"
            f"• Midpoint: *{z['midpoint']}* (E: `{z['proximal']}` | SL: `{z['distal']}`)\n"
            f"• CMP: `{z['cmp']}` | Dist: `{z['dist_pct']}%` | Time: `{z['time']}`\n"
            f"• Alert IST: `{now_ist}`"
        )
        if send_telegram(token, chat_id, msg):
          sent.add(key)
          sent_count += 1

  if sent_count > 0:
    save_sent_alerts(sent)
  print(f"Sent {sent_count} midpoint alerts at {now_ist}")


if __name__ == "__main__":
  main()
