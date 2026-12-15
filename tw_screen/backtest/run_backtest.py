"""Cross-sectional Kronos backtest (resumable, one CSV per origin date).

    python tw_screen/backtest/run_backtest.py --data data_tw --out bt_out/window --step 20
    python tw_screen/backtest/run_backtest.py --data data_tw --out bt_out/pad --step 20 --norm pad
    python tw_screen/backtest/analyze.py bt_out/window data_tw
    python tw_screen/backtest/vol_fit.py bt_out/window data_tw
"""
import sys, os, glob, time, argparse
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from model import Kronos, KronosTokenizer
from model.fast_inference import KronosFastPredictor

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data_tw")
ap.add_argument("--out", default="bt_out/window")
ap.add_argument("--model", default="Kronos-small")
ap.add_argument("--lookback", type=int, default=256)
ap.add_argument("--pred", type=int, default=20)
ap.add_argument("--step", type=int, default=10)
ap.add_argument("--samples", type=int, default=10)
ap.add_argument("--norm", default="window")
ap.add_argument("--max_minutes", type=float, default=9)
a = ap.parse_args()
torch.manual_seed(0); torch.set_num_threads(int(os.environ.get("NT", 4)))
os.makedirs(a.out, exist_ok=True)

def load(p):
    d = pd.read_csv(p, parse_dates=["date"]).sort_values("date")
    d = d[d.volume > 0]
    f = d.adj_close / d.close
    for c in ("open", "high", "low", "close"):
        d[c] = d[c] * f
    d["amount"] = d.volume * d[["open", "high", "low", "close"]].mean(axis=1)
    return d.set_index("date")[["open", "high", "low", "close", "volume", "amount"]]

data = {os.path.basename(p)[:-4]: load(p) for p in sorted(glob.glob(a.data + "/*.csv"))}
idx = data.pop("TWII").index
data.pop("0050", None)
cal = idx
tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
mdl = Kronos.from_pretrained("NeoQuasar/" + a.model)
pr = KronosFastPredictor(mdl, tok)
origins = list(range(a.lookback + 60, len(cal), a.step))[::-1]  # newest first; last ones have partial outcomes
t_start = time.time()
for oi in origins:
    od = cal[oi]
    out = f"{a.out}/{od.date()}.csv"
    if os.path.exists(out): continue
    if (time.time() - t_start) / 60 > a.max_minutes: print("time budget reached"); break
    fut_dates = cal[oi + 1: oi + 1 + a.pred]
    fut_dates = fut_dates.append(pd.bdate_range(cal[-1] + pd.Timedelta(days=1), periods=a.pred))[:a.pred]
    names, xs, xts, yts = [], [], [], []
    for n, d in data.items():
        h = d[d.index <= od]
        if len(h) < a.lookback + 60 or h.index[-1] != od: continue
        names.append(n); xs.append(h.iloc[-a.lookback:].reset_index(drop=True))
        xts.append(pd.Series(h.index[-a.lookback:])); yts.append(pd.Series(fut_dates))
    t0 = time.time()
    res = pr.predict_batch(xs, xts, yts, a.pred, T=1.0, top_p=0.9, sample_count=a.samples, norm=a.norm)
    rows = []
    for n, x, r in zip(names, xs, res):
        d = data[n]; c0 = x.close.iloc[-1]; rc = r["recon_last"][3]
        paths = r["paths"][:, :, 3]                       # [S, pred]
        lr = np.diff(np.log(np.c_[np.full(len(paths), rc), np.maximum(paths, 1e-6)]), axis=1)
        fut = d[d.index > od].close
        past = d[d.index <= od].close
        row = dict(date=od.date(), stock=n, c0=c0, recon_c0=rc,
                   pred_vol=lr.std(axis=1).mean() * np.sqrt(252),
                   past_vol20=np.log(past).diff().iloc[-20:].std() * np.sqrt(252),
                   past_ret20=past.iloc[-1] / past.iloc[-21] - 1,
                   past_ret60=past.iloc[-1] / past.iloc[-61] - 1)
        for hz in (1, 5, 20):
            p = paths[:, hz - 1]
            row[f"pred{hz}"] = p.mean()
            row[f"pup{hz}"] = (p > rc).mean()
            row[f"act{hz}"] = fut.iloc[hz - 1] if len(fut) >= hz else np.nan
        row["real_vol20"] = np.log(np.r_[c0, fut.iloc[:20].values]).__array__()
        rv = np.diff(row["real_vol20"]); row["real_vol20"] = rv.std() * np.sqrt(252) if len(rv) >= 20 else np.nan
        rows.append(row)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(od.date(), len(names), f"{time.time()-t0:.0f}s", flush=True)
print("remaining", sum(not os.path.exists(f"{a.out}/{cal[o].date()}.csv") for o in origins))
