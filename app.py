import pandas as pd
import yfinance as yf


def detect_demand_supply_zones(df, max_base_candles=3):
  """Dr. Ravi R. Kumar के Demand & Supply नियमों (Leg-In, Base, Leg-Out)

    के आधार पर DBR, RBR, RBD और DBD ज़ोन की पहचान करता है।
    """
  df = df.copy()

  # 1. कैंडल की रेंज और बॉडी की गणना
  df['Range'] = df['High'] - df['Low']
  df['Body'] = abs(df['Close'] - df['Open'])

  # शून्य रेंज वाली कैंडल से बचने के लिए
  df = df[df['Range'] > 0].reset_index()

  # 2. Exciting (Leg) vs Boring (Base) कैंडल की पहचान (50% नियम)
  df['Body_Pct'] = df['Body'] / df['Range']
  df['Is_Exciting'] = df['Body_Pct'] > 0.50
  df['Is_Boring'] = df['Body_Pct'] <= 0.50
  df['Color'] = df.apply(
      lambda r: 'GREEN' if r['Close'] > r['Open'] else 'RED', axis=1
  )

  zones = []
  n = len(df)

  # 3. पैटर्न स्कैन करना: Leg-In -> Base (1 से max_base_candles) -> Leg-Out
  for i in range(1, n - 1):
    # Leg-In कैंडल (Exciting होनी चाहिए)
    if not df.loc[i, 'Is_Exciting']:
      continue

    leg_in_color = df.loc[i, 'Color']

    for base_len in range(1, max_base_candles + 1):
      leg_out_idx = i + base_len + 1
      if leg_out_idx >= n:
        break

      # जांचें कि बीच की सभी कैंडल Boring (Base) हैं या नहीं
      base_slice = df.iloc[i + 1 : leg_out_idx]
      if not base_slice['Is_Boring'].all():
        break

      # Leg-Out कैंडल (Exciting और Explosive होनी चाहिए)
      leg_out = df.loc[leg_out_idx]
      if not leg_out['Is_Exciting']:
        continue

      # Booster Rule: Leg-Out कैंडल की रेंज Base कैंडल्स से बड़ी होनी चाहिए
      if leg_out['Range'] <= base_slice['Range'].max():
        continue

      leg_out_color = leg_out['Color']

      # 4. ज़ोन का प्रकार और Proximal / Distal लाइन तय करना
      zone_type = None
      pattern = None
      proximal = None
      distal = None

      # DEMAND ZONES (Leg-Out = GREEN)
      if leg_out_color == 'GREEN':
        zone_type = 'DEMAND (Buy)'
        pattern = (
            'DBR (Drop-Base-Rally)'
            if leg_in_color == 'RED'
            else 'RBR (Rally-Base-Rally)'
        )

        # Proximal Line = Base कैंडल्स का उच्चतम बॉडी स्तर
        base_top_bodies = base_slice[['Open', 'Close']].max(axis=1)
        proximal = round(base_top_bodies.max(), 2)

        # Distal Line (SL) = पूरे पैटर्न (Leg-In, Base, Leg-Out) का सबसे निचला Wick
        full_slice = df.iloc[i : leg_out_idx + 1]
        distal = round(full_slice['Low'].min(), 2)

      # SUPPLY ZONES (Leg-Out = RED)
      elif leg_out_color == 'RED':
        zone_type = 'SUPPLY (Sell)'
        pattern = (
            'RBD (Rally-Base-Drop)'
            if leg_in_color == 'GREEN'
            else 'DBD (Drop-Base-Drop)'
        )

        # Proximal Line = Base कैंडल्स का न्यूनतम बॉडी स्तर
        base_bottom_bodies = base_slice[['Open', 'Close']].min(axis=1)
        proximal = round(base_bottom_bodies.min(), 2)

        # Distal Line (SL) = पूरे पैटर्न का सबसे ऊपरी Wick
        full_slice = df.iloc[i : leg_out_idx + 1]
        distal = round(full_slice['High'].max(), 2)

      zones.append({
          'Date': str(leg_out.iloc[0])[:10],
          'Zone_Type': zone_type,
          'Pattern': pattern,
          'Base_Candles': base_len,
          'Proximal_Entry': proximal,
          'Distal_SL': distal,
      })

  return pd.DataFrame(zones)


# --- उदाहरण: NSE स्टॉक (जैसे RELIANCE.NS) पर रन करने के लिए ---
if __name__ == '__main__':
  # आवश्यक लाइब्रेरी: pip install yfinance pandas
  symbol = 'RELIANCE.NS'
  print(f'{symbol} के लिए Demand & Supply ज़ोन स्कैन हो रहे हैं...\n')

  data = yf.download(symbol, period='6mo', interval='1d', progress=False)

  # मल्टी-इंडेक्स कॉलम होने पर उन्हें सामान्य करें
  if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

  detected_zones = detect_demand_supply_zones(data, max_base_candles=3)

  if not detected_zones.empty:
    print(detected_zones.tail(10).to_string(index=False))
  else:
    print('कोई वैध ज़ोन नहीं मिला।')
    
