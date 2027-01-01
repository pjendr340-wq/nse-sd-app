def _has_legout_momentum(
    lo_df: pd.DataFrame,
    base_h: float,
    base_l: float,
    bullish_out: bool,
    impulse_body_ratio: float,
) -> bool:
  if lo_df.empty:
    return False
  last_close = float(lo_df.iloc[-1]["Close"])
  if bullish_out and not (last_close > base_h):
    return False
  if (not bullish_out) and not (last_close < base_l):
    return False

  # किमान पहिली किंवा शेवटची कॅन्डल स्पष्ट इंपल्स हवी
  first_ok = _is_impulse(lo_df.iloc[0], impulse_body_ratio, bullish_out)
  last_ok = _is_impulse(lo_df.iloc[-1], impulse_body_ratio, bullish_out)
  if not (first_ok or last_ok):
    return False

  # मध्ये पूर्ण उलटी मोठी कॅन्डल नसावी
  opp_big = 0
  for _, r in lo_df.iterrows():
    rng = float(r["High"] - r["Low"])
    if rng <= 0:
      continue
    body = abs(float(r["Close"] - r["Open"]))
    is_opp = (float(r["Close"]) < float(r["Open"])) if bullish_out else (float(r["Close"]) > float(r["Open"]))
    if is_opp and (body / rng) >= 0.55:
      opp_big += 1
  return opp_big == 0


def detect_ravi_kumar_zones(
    df: pd.DataFrame,
    base_max_candles: int = 3,
    leg_out_max_candles: int = 3,
    boring_body_ratio: float = 0.50,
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

  eff_boring = min(boring_body_ratio, 0.52) if ravi_kumar_aplus else max(boring_body_ratio, 0.58)
  eff_li_atr = max(legin_atr_mult, 1.15) if ravi_kumar_aplus else legin_atr_mult
  eff_lo_atr = max(min_leg_atr_mult, 1.25) if ravi_kumar_aplus else min_leg_atr_mult
  eff_lo_base = max(legout_to_base_mult, 2.0) if ravi_kumar_aplus else legout_to_base_mult

  for leg_out_end_idx in range(start_i, len(df) - 1):
    ts = df.index[leg_out_end_idx]
    if not _match_timing(ts, timing_cfg):
      continue
    cur_atr = float(atr.iloc[leg_out_end_idx]) if pd.notna(atr.iloc[leg_out_end_idx]) else 0.0
    if cur_atr <= 0:
      continue

    for lo_len in range(1, leg_out_max_candles + 1):
      leg_out_start_idx = leg_out_end_idx - lo_len + 1
      if leg_out_start_idx < start_i:
        continue
      lo_df = df.iloc[leg_out_start_idx : leg_out_end_idx + 1]
      lo_rng = float(lo_df["High"].max() - lo_df["Low"].min())
      lo_tr_sum = float(tr.iloc[leg_out_start_idx : leg_out_end_idx + 1].sum())
      if lo_rng <= 0:
        continue

      for base_len in range(1, base_max_candles + 1):
        base_start = leg_out_start_idx - base_len
        base_end = leg_out_start_idx - 1
        leg_in_idx = base_start - 1
        if leg_in_idx < 1:
          continue

        base_df = df.iloc[base_start : base_end + 1]
        if not all(_is_boring(r, eff_boring) for _, r in base_df.iterrows()):
          continue

        base_h, base_l = float(base_df["High"].max()), float(base_df["Low"].min())
        base_rng = base_h - base_l
        if base_rng <= 0:
          continue

        if use_tr_validation:
          base_tr_max = float(tr.iloc[base_start : base_end + 1].max())
          tr_cap = 1.15 if ravi_kumar_aplus else 1.45
          if base_tr_max > (tr_cap * cur_atr):
            continue

        if lo_rng < (eff_lo_base * base_rng) or lo_rng < (eff_lo_atr * cur_atr):
          continue
        if use_tr_validation and lo_tr_sum < (eff_lo_atr * cur_atr):
          continue

        leg_in = df.iloc[leg_in_idx]
        li_rng = float(leg_in["High"] - leg_in["Low"])
        li_tr = float(tr.iloc[leg_in_idx]) if pd.notna(tr.iloc[leg_in_idx]) else li_rng
        if li_rng < (eff_li_atr * cur_atr) or li_rng < (legin_to_base_mult * base_rng):
          continue
        if use_tr_validation and li_tr < (eff_li_atr * cur_atr):
          continue
        if strict_lo_ge_li and lo_rng < li_rng:
          continue

        li_bull = _is_impulse(leg_in, impulse_body_ratio, True)
        li_bear = _is_impulse(leg_in, impulse_body_ratio, False)
        lo_bull_ok = _has_legout_momentum(lo_df, base_h, base_l, True, impulse_body_ratio)
        lo_bear_ok = _has_legout_momentum(lo_df, base_h, base_l, False, impulse_body_ratio)

        pattern = zone_type = proximal = distal = None
        if li_bull and lo_bear_ok:
          pattern, zone_type = "RBD", "Supply"
          proximal = max(float(base_df.iloc[-1]["Open"]), float(base_df.iloc[-1]["Close"]))
          distal = max(base_h, float(leg_in["High"]))
        elif li_bear and lo_bull_ok:
          pattern, zone_type = "DBR", "Demand"
          proximal = min(float(base_df.iloc[-1]["Open"]), float(base_df.iloc[-1]["Close"]))
          distal = min(base_l, float(leg_in["Low"]))
        elif li_bear and lo_bear_ok:
          pattern, zone_type = "DBD", "Supply"
          proximal = base_h
          distal = max(base_h, float(base_df["High"].max()))
        elif li_bull and lo_bull_ok:
          pattern, zone_type = "RBR", "Demand"
          proximal = base_l
          distal = min(base_l, float(base_df["Low"].min()))

        if pattern is None or abs(distal - proximal) <= 0:
          continue
        if max_zone_width_pct > 0 and proximal > 0:
          if (abs(distal - proximal) / proximal * 100) > max_zone_width_pct:
            continue

        is_fresh = _is_zone_fresh(df, leg_out_end_idx, zone_type, proximal)
        if fresh_only and not is_fresh:
          continue

        ts_str = ts.strftime("%Y-%m-%d %H:%M") if hasattr(ts, "strftime") else str(ts)
        strength = round((li_rng / cur_atr) + (lo_rng / cur_atr) + (li_rng / base_rng) + (lo_rng / base_rng), 2)
        dist_pct = round(abs(cur_price - float(proximal)) / cur_price * 100, 2) if cur_price > 0 else 0.0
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
  zones.sort(key=lambda x: (-x["strength"], x["dist_pct"]))
  return zones
