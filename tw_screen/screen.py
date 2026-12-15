"""Daily Kronos volatility screen for Taiwan stocks.

For each stock in a folder of CSVs (from fetch_tw_data.py), forecasts the next
20 trading days' volatility by blending an EWMA of past returns with Kronos'
sampled paths, then prints inverse-volatility position sizes.

    python tw_screen/screen.py --data data_tw --budget 1000000

Why only volatility: in a 2022-10..2026-11 backtest on 50 large caps the
Kronos-small 20-day *return* forecast had no cross-sectional ranking power
(RankIC about -0.05, mostly a "fall back to the 1-year average" effect), while
its *volatility* forecast reduced out-of-sample error of a plain EWMA forecast
by about 5%. See tw_screen/README_zh.md.
"""
import argparse, glob, os, sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from model import Kronos, KronosTokenizer
from model.fast_inference import KronosFastPredictor

# log(vol_next20) = a + b*log(ewma_vol) + c*log(kronos_vol); fitted on the backtest above
# (window normalisation, lookback 256, 10 samples, T=1.0, top_p=0.9).
BLEND = (-0.291, 0.582, 0.253)
LOOKBACK, PRED = 256, 20

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data_tw")
ap.add_argument("--asof", default=None, help="last completed trading day (YYYY-MM-DD); default: last row")
ap.add_argument("--budget", type=float, default=1_000_000, help="total capital to split (TWD)")
ap.add_argument("--samples", type=int, default=10)
ap.add_argument("--model", default="NeoQuasar/Kronos-small")
ap.add_argument("--tokenizer", default="NeoQuasar/Kronos-Tokenizer-base")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
ap.add_argument("--out", default="screen_result.csv")
a = ap.parse_args()
torch.manual_seed(0)

names, xs, xts, yts, ewma, last = [], [], [], [], [], []
for p in sorted(glob.glob(os.path.join(a.data, "*.csv"))):
    n = os.path.basename(p)[:-4]
    if n in ("TWII", "0050"):
        continue
    d = pd.read_csv(p, parse_dates=["date"]).sort_values("date")
    if a.asof:
        d = d[d.date <= a.asof]
    d = d[d.volume > 0]                                   # drop halted / empty days
    if len(d) < LOOKBACK + 60:
        continue
    f = d.adj_close / d.close                             # back-adjust OHLC for dividends / splits
    for c in ("open", "high", "low", "close"):
        d[c] = d[c] * f
    w = d.iloc[-LOOKBACK:].reset_index(drop=True)
    r = np.log(d.close).diff().iloc[-120:]
    names.append(n); last.append(d.close.iloc[-1] / f.iloc[-1])  # unadjusted last close
    ewma.append(np.sqrt((r ** 2).ewm(alpha=0.06).mean().iloc[-1] * 252))
    xs.append(w[["open", "high", "low", "close", "volume"]])
    xts.append(w.date)
    yts.append(pd.Series(pd.bdate_range(w.date.iloc[-1] + pd.Timedelta(days=1), periods=PRED)))

tok = KronosTokenizer.from_pretrained(a.tokenizer)
mdl = Kronos.from_pretrained(a.model)
pr = KronosFastPredictor(mdl, tok, device=a.device)
kvol = []
for i in range(0, len(xs), 25):
    res = pr.predict_batch(xs[i:i + 25], xts[i:i + 25], yts[i:i + 25], PRED, T=1.0, top_p=0.9, sample_count=a.samples)
    for r in res:
        c = np.maximum(r["paths"][:, :, 3], 1e-6)
        lr = np.diff(np.log(np.c_[np.full(len(c), r["recon_last"][3]), c]), axis=1)
        kvol.append(lr.std(axis=1).mean() * np.sqrt(252))

out = pd.DataFrame({"stock": names, "close": last, "ewma_vol": ewma, "kronos_vol": kvol})
a0, b, c = BLEND
out["forecast_vol"] = np.exp(a0 + b * np.log(out.ewma_vol) + c * np.log(out.kronos_vol))
h = out.forecast_vol * np.sqrt(PRED / 252)
out["range20_low"] = out.close * np.exp(-h)              # about a 1-sigma band for the next 20 days
out["range20_high"] = out.close * np.exp(h)
inv = 1 / out.forecast_vol
out["weight"] = inv / inv.sum()                           # inverse-volatility weights (sum to 1)
out["twd_if_all"] = out.weight * a.budget
out["loss1sd_per_100k"] = 100_000 * (1 - np.exp(-h))       # typical bad-case 20-day loss per NT$100k held
out = out.sort_values("forecast_vol")
pd.set_option("display.width", 200)
print(out.round({"close": 1, "ewma_vol": 3, "kronos_vol": 3, "forecast_vol": 3, "range20_low": 1,
                 "range20_high": 1, "weight": 4, "twd_if_all": 0, "loss1sd_per_100k": 0}).to_string(index=False))
out.to_csv(a.out, index=False)
print(f"\nsaved {a.out}")
