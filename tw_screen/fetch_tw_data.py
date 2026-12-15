"""Download Taiwan daily OHLCV from Yahoo Finance into one CSV per ticker.

    pip install yfinance pandas
    python tw_screen/fetch_tw_data.py --out data_tw            # default universe (large caps)
    python tw_screen/fetch_tw_data.py --out data_tw --tickers 2330 2317 2454

Columns: date,open,high,low,close,adj_close,volume (prices NOT adjusted; adj_close is).
"""
import argparse, os
import pandas as pd
import yfinance as yf

UNIVERSE = ("2330 2317 2454 2308 2382 2881 2882 2891 2303 2412 2886 2884 3711 2357 2885 2892 2345 1216 2890 "
            "3231 2887 2880 5880 2883 3017 2002 6669 2301 1303 2603 3037 4938 1301 2207 2379 3008 2395 2327 "
            "2912 6505 3045 4904 5871 2801 1101 3034 2408 3661 2059 2360").split()

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data_tw")
ap.add_argument("--start", default="2021-01-01")
ap.add_argument("--tickers", nargs="*", default=UNIVERSE)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
for t in a.tickers + ["^TWII"]:
    sym = t if t.startswith("^") else f"{t}.TW"
    df = yf.download(sym, start=a.start, auto_adjust=False, progress=False, multi_level_index=False)
    if df.empty:
        print("failed", t); continue
    df = df.rename(columns=str.lower).rename(columns={"adj close": "adj_close"})
    df.index.name = "date"
    df[["open", "high", "low", "close", "adj_close", "volume"]].to_csv(f"{a.out}/{t.lstrip('^')}.csv")
    print(t, len(df), df.index[-1].date())
