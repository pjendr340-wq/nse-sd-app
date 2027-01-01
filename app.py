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

  li_pos = zone["leg_in_idx"] - win_start
  bs_pos = zone["base_start_idx"] - win_start
  be_pos = zone["base_end_idx"] - win_start
  lo_pos = zone["leg_out_idx"] - win_start
  last_pos = len(x_labels) - 1

  fig.add_vrect(
      x0=bs_pos - 0.45,
      x1=be_pos + 0.45,
      fillcolor="rgba(250, 204, 21, 0.22)",
      line_width=0,
      annotation_text=f"Base ({zone['base']})",
      annotation_position="top",
  )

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

  # पॅटर्नच्या दिशेनुसार अ‍ॅरो व लेबल बाहेरच्या बाजूला
  is_demand = zone["type"] == "Demand"
  li_y = (
      float(sub.iloc[li_pos]["High"])
      if is_demand
      else float(sub.iloc[li_pos]["Low"])
  )
  lo_y = (
      float(sub.iloc[lo_pos]["High"])
      if is_demand
      else float(sub.iloc[lo_pos]["Low"])
  )

  fig.add_annotation(
      x=x_labels[li_pos],
      y=li_y,
      text=f"LI {zone['li_atr']}x",
      showarrow=True,
      arrowhead=2,
      arrowcolor="#38bdf8",
      font=dict(size=11, color="#e0f2fe"),
      bgcolor="rgba(15, 23, 42, 0.85)",
      yshift=26 if is_demand else -28,
  )
  fig.add_annotation(
      x=x_labels[lo_pos],
      y=lo_y,
      text=f"LO {zone['lo_atr']}x",
      showarrow=True,
      arrowhead=2,
      arrowcolor="#f97316",
      font=dict(size=11, color="#ffedd5"),
      bgcolor="rgba(15, 23, 42, 0.85)",
      yshift=38 if is_demand else -40,
  )

  pat_slice = sub.iloc[max(0, li_pos - 2) : min(len(sub), lo_pos + 4)]
  y_min = min(float(pat_slice["Low"].min()), y_bot)
  y_max = max(float(pat_slice["High"].max()), y_top)
  margin = max((y_max - y_min) * 0.18, 0.5)

  fig.update_layout(
      title=(
          f"{sym} [{tf}] — {zone['pattern']} ({zone['type']}) | "
          f"S:{zone['strength']} | {zone['time']}"
      ),
      xaxis_rangeslider_visible=False,
      yaxis=dict(range=[y_min - margin, y_max + margin]),
      height=560,
      template="plotly_dark",
      margin=dict(l=15, r=15, t=60, b=20),
  )
  return fig
  
