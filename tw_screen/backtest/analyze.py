import sys, glob, numpy as np, pandas as pd
from scipy.stats import spearmanr
outdir = sys.argv[1] if len(sys.argv) > 1 else "bt_out/window"
df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(outdir + "/*.csv"))], ignore_index=True)
df["date"] = pd.to_datetime(df.date)
for h in (1, 5, 20):
    df[f"ret{h}"] = df[f"act{h}"] / df.c0 - 1
    df[f"k_raw{h}"] = df[f"pred{h}"] / df.c0 - 1          # original: vs actual last close
    df[f"k_anc{h}"] = df[f"pred{h}"] / df.recon_c0 - 1    # anchored: vs reconstructed last close
data = {}
for p in glob.glob((sys.argv[2] if len(sys.argv) > 2 else "data_tw") + "/*.csv"):
    q = pd.read_csv(p, parse_dates=["date"]); q = q[q.volume > 0]; data[p.split("/")[-1][:-4]] = q.set_index("date").adj_close
def zrow(r):
    w = data[str(r.stock).zfill(4)]; w = w[w.index <= r.date].iloc[-256:]
    return (w.iloc[-1] - w.mean()) / w.std()
df["z"] = df.apply(zrow, axis=1)
def resid(g):
    b = np.polyfit(g.z, g.k_anc20, 1); return g.k_anc20 - np.polyval(b, g.z)
df["k_resid"] = df.groupby("date", group_keys=False)[["z", "k_anc20"]].apply(resid)
df["negz"] = -df.z
print("origins", df.date.nunique(), "rows", len(df), df.date.min().date(), "->", df.date.max().date())

print("\n== 1) direction (pooled, all stocks) ==")
for h in (1, 5, 20):
    d = df.dropna(subset=[f"ret{h}"]); d = d[d[f"ret{h}"] != 0]; up = d[f"ret{h}"] > 0
    print(f"h={h:2d} n={len(d)} always_up={up.mean():.3f}  raw: hit={((d[f'k_raw{h}']>0)==up).mean():.3f} up_share={(d[f'k_raw{h}']>0).mean():.2f}"
          f"  anchored: hit={((d[f'k_anc{h}']>0)==up).mean():.3f} up_share={(d[f'k_anc{h}']>0).mean():.2f}"
          f"  pup>0.5: hit={((d[f'pup{h}']>0.5)==up).mean():.3f}")

def ic(d, sig, tgt):
    r = d.groupby("date").apply(lambda g: spearmanr(g[sig], g[tgt]).statistic if g[tgt].notna().sum() > 10 else np.nan, include_groups=False).dropna()
    return r

print("\n== 2) cross-sectional RankIC vs next-20d return (mean, t-stat, %positive) ==")
d = df.dropna(subset=["ret20"])
print("corr(k_anc20, -z) cross-sectional mean:", round(d.groupby("date").apply(lambda g: spearmanr(g.k_anc20, -g.z).statistic, include_groups=False).mean(), 3))
d = d.assign(mom20=d.past_ret20, rev20=-d.past_ret20, mom60=d.past_ret60, lowvol=-d.past_vol20, k_lowvol=-d.pred_vol)
sigs = ["k_anc20", "pup20", "k_anc5", "k_resid", "negz", "mom20", "mom60", "lowvol", "k_lowvol"]
# non-overlapping: every other origin (step 10 -> 20 days)
dates = sorted(d.date.unique())
halves = {"all": dates, "first half": dates[:len(dates)//2], "second half": dates[len(dates)//2:]}
for name, ds in halves.items():
    print(f"-- {name}: {pd.Timestamp(ds[0]).date()} -> {pd.Timestamp(ds[-1]).date()}")
    for s in sigs:
        r = ic(d[d.date.isin(ds)], s, "ret20")
        print(f"  {s:9s} IC={r.mean():+.3f} t={r.mean()/r.std()*np.sqrt(len(r)):+.2f} pos={ (r>0).mean():.2f}")

print("\n== 3) top10 vs bottom10 vs equal-weight, 20d hold, non-overlapping origins ==")
COST = 0.001425 * 2 * 0.6 + 0.003   # buy+sell fee (assume 6折) + sell tax
nd = dates  # run the backtest with --step 20 so holding periods do not overlap
for s in ["k_anc20", "k_resid", "negz", "mom20", "mom60", "lowvol", "k_lowvol"]:
    rows = []; prev = set()
    for dt in nd:
        g = d[d.date == dt].sort_values(s)
        top = g.tail(10); bot = g.head(10)
        to = 1 - len(prev & set(top.stock)) / 10; prev = set(top.stock)
        rows.append(dict(top=top.ret20.mean(), bot=bot.ret20.mean(), ew=g.ret20.mean(), cost=COST * to))
    r = pd.DataFrame(rows)
    ex = r.top - r.ew
    print(f"  {s:8s} top={r.top.mean()*100:+.2f}% bot={r.bot.mean()*100:+.2f}% ew={r.ew.mean()*100:+.2f}% "
          f"top-ew={ex.mean()*100:+.2f}% (t={ex.mean()/ex.std()*np.sqrt(len(ex)):+.2f}, win {(ex>0).mean():.0%}) "
          f"cost/period={r.cost.mean()*100:.2f}% top-ew-cost={(ex-r.cost).mean()*100:+.2f}%  n={len(r)}")

print("\n== 4) volatility forecast: predict next-20d realized vol ==")
v = df.dropna(subset=["real_vol20"])
for s in ["pred_vol", "past_vol20"]:
    pooled = spearmanr(v[s], v.real_vol20).statistic
    cs = ic(v, s, "real_vol20")
    print(f"  {s:10s} pooled rank corr={pooled:.3f}  cross-sectional IC={cs.mean():.3f}  log-MAE={np.mean(np.abs(np.log(v[s]/v.real_vol20))):.3f}")
import numpy.linalg as la
X = np.c_[np.ones(len(v)), np.log(v.pred_vol), np.log(v.past_vol20)]
b = la.lstsq(X, np.log(v.real_vol20), rcond=None)[0]
print("  regression log(real) ~ log(pred_vol) + log(past_vol):", np.round(b, 3))
print("  ratio pred_vol/real_vol median:", round((v.pred_vol / v.real_vol20).median(), 3))
