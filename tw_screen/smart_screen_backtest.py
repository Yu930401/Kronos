"""回測智慧選股條件（原版 vs 優化版）。
資料（放在 DATA 目錄）：prices.parquet / revenue.csv / insti.parquet / index.csv / universe.csv
用法：python screen_backtest.py DATA_DIR OUT_DIR
"""
import sys, os
import numpy as np, pandas as pd

DATA, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
COST = 0.001425 * 2 + 0.003          # 手續費雙邊(無折扣)+證交稅 ≈ 0.585%
HOLDS = [20, 60]
START = "2021-03-01"

def load(name):
    p = os.path.join(DATA, name)
    for ext in ("", ".parquet", ".csv", ".csv.gz"):
        q = p + ext if not p.endswith(ext) else p
        if os.path.exists(q):
            return pd.read_parquet(q) if q.endswith("parquet") else pd.read_csv(q, dtype={"code": str})
    raise FileNotFoundError(p)

# ---------- 價格 ----------
import glob
pf = sorted(glob.glob(os.path.join(DATA, "prices_*.parquet"))) or [os.path.join(DATA, "prices.parquet")]
px = pd.concat([pd.read_parquet(f) for f in pf])
px["date"] = pd.to_datetime(px["date"]); px["code"] = px["code"].astype(str)
px = px[px.volume > 0].drop_duplicates(["date", "code"])
W = lambda c: px.pivot(index="date", columns="code", values=c).sort_index()
close, adj, opn, high, vol = W("close"), W("adj_close"), W("open"), W("high"), W("volume")
codes, dates = close.columns, close.index
# ---- 清理：單日漲跌 >11%（台股漲跌幅上限 10%）且非上市前 5 日，視為錯價 ----
first = close.notna().cumsum()
dret = adj / adj.ffill().shift(1) - 1
bad = (dret.abs() > 0.11) & (first > 5)
bad |= (bad.shift(-1, fill_value=False) & (dret.shift(-1).abs() > 0.11))   # 單日尖刺的兩端
print("錯價天數", int(bad.sum().sum()))
for M in (close, adj, opn, high, vol):
    M[bad] = np.nan
fac = adj / close
adj_open, adj_high = opn * fac, high * fac
lots = vol / 1000.0                                  # 張

# ---------- 週 MACD ----------
wk = adj.resample("W-FRI").last()
wk_last_day = pd.Series(dates, index=dates).resample("W-FRI").last()
ema = lambda s, n: s.ewm(span=n, adjust=False, min_periods=n).mean()
dif = ema(wk, 12) - ema(wk, 26); dea = dif.ewm(span=9, adjust=False, min_periods=9).mean()
cross_w = (dif > dea) & (dif.shift(1) <= dea.shift(1))
cross_w.index = wk_last_day.reindex(cross_w.index).values
cross_w = cross_w[cross_w.index.notna()]
macd_cross = cross_w.reindex(dates).fillna(False).astype(bool)   # 只在週最後交易日為 True
dif_d = dif.copy(); dif_d.index = wk_last_day.reindex(dif.index).values
dif_d = dif_d[dif_d.index.notna()].reindex(dates).ffill()

# ---------- 營收 ----------
rv = load("revenue.csv"); rv["code"] = rv["code"].astype(str)
rv = rv.groupby(["code", "year", "month"], as_index=False)["revenue"].sum()
rv["ym"] = pd.PeriodIndex.from_fields(year=rv.year, month=rv.month, freq="M")
R = rv.pivot(index="ym", columns="code", values="revenue").sort_index()
R = R.reindex(pd.period_range(R.index.min(), R.index.max(), freq="M"))
R = R.where(R > 0)
mom = R / R.shift(1) - 1
f_mom3 = mom.rolling(3).mean()                                   # 原版：近3月平均月增率
s3 = R.rolling(3).sum(); f_yoy3 = s3 / s3.shift(12) - 1          # 近3月年增
f_yoy1 = R / R.shift(12) - 1
f_newhigh = R >= R.shift(1).rolling(36, min_periods=24).max()    # 單月營收創近3年新高
def rev_daily(F):
    F = F.copy()
    F.index = [(p + 1).to_timestamp() + pd.Timedelta(days=10) for p in F.index]  # 次月11日可得
    F = F.reindex(F.index.union(dates)).sort_index().ffill(limit=70).reindex(dates)
    return F.reindex(columns=codes)
rev_mom3, rev_yoy3, rev_yoy1, rev_high = map(rev_daily, (f_mom3, f_yoy3, f_yoy1, f_newhigh.astype(float)))

# ---------- 法人 ----------
ins = load("insti.parquet"); ins["date"] = pd.to_datetime(ins["date"]); ins["code"] = ins["code"].astype(str)
NET = ins.pivot_table(index="date", columns="code", values="total_net", aggfunc="sum").reindex(index=dates, columns=codes)
have_ins = NET.notna().any(axis=1)
net20_lots = NET.fillna(0).rolling(20).sum() / 1000.0
net20_lots[~have_ins.rolling(20).min().astype(bool)] = np.nan
net20_ratio = net20_lots / lots.rolling(20).sum()

# ---------- 價量 ----------
vol5 = lots.rolling(5).mean()
base = (close >= 5) & (vol5 >= 500)
near_high = adj >= 0.9 * adj_high.rolling(250, min_periods=200).max()
v_prior = lots.shift(5).rolling(20).mean(); v_long = lots.rolling(120, min_periods=100).mean()
vol_breakout = (v_prior < 0.8 * v_long) & (vol5 > 1.5 * v_prior)

C = dict(
    macd=macd_cross, base=base,
    ins200=net20_lots > 200, ins_ratio=net20_ratio > 0.05,
    rev_mom=rev_mom3 > 0.01, rev_yoy20=rev_yoy3 > 0.20, rev_high=rev_high > 0.5,
    near_high=near_high, vol_bo=vol_breakout,
)
rev_new = C["rev_yoy20"] | C["rev_high"]
VARIANTS = {
    "0_基準:全部股票(僅價量過濾)": C["base"],
    "1_原版:週MACD+法人>200張+營收月增>1%": C["macd"] & C["ins200"] & C["rev_mom"] & C["base"],
    "1a_只有週MACD": C["macd"] & C["base"],
    "1b_週MACD+法人>200張": C["macd"] & C["ins200"] & C["base"],
    "1c_週MACD+營收月增>1%": C["macd"] & C["rev_mom"] & C["base"],
    "2_營收改年增>20%或創新高": C["macd"] & C["ins200"] & rev_new & C["base"],
    "3_法人改佔量>5%": C["macd"] & C["ins_ratio"] & C["rev_mom"] & C["base"],
    "4_營收+法人都改": C["macd"] & C["ins_ratio"] & rev_new & C["base"],
    "5_優化+接近52週高": C["macd"] & C["ins_ratio"] & rev_new & C["near_high"] & C["base"],
    "6_優化+量縮後出量": C["macd"] & C["ins_ratio"] & rev_new & C["vol_bo"] & C["base"],
    "7_不用MACD:法人佔量+營收+52週高": C["ins_ratio"] & rev_new & C["near_high"] & C["base"],
}

# ---------- 報酬 ----------
idx = load("index.csv"); idx["date"] = pd.to_datetime(idx["date"])
symcol = next((c for c in ("symbol", "code") if c in idx.columns), None)
if symcol:
    sym = idx[symcol].astype(str).str.upper()
    twii = idx[sym.str.contains("TWII") & ~sym.str.contains("TWO")]
    if twii.empty: twii = idx[sym == sym.iloc[0]]
else:
    twii = idx
twii = twii.set_index("date")["close"].reindex(dates).ffill()
fwd = {}
for H in HOLDS:
    r = adj.shift(-H) / adj_open.shift(-1) - 1 - COST          # 隔日開盤買、持有 H 日收盤賣
    badwin = bad.astype(float)[::-1].rolling(H + 1, min_periods=1).max()[::-1].astype(bool)
    r = r.where(~badwin)
    b = twii.shift(-H) / twii - 1
    fwd[H] = (r, b)

week_end = pd.Series(dates.isin(wk_last_day.dropna().values), index=dates)
sig_dates = dates[(dates >= START) & week_end.values]

rows, events = [], []
for name, M in VARIANTS.items():
    M = M.reindex(index=dates, columns=codes).fillna(False).astype(bool).loc[sig_dates]
    st = M.stack(); st = st[st]
    ev = pd.DataFrame(index=st.index).reset_index(); ev.columns = ["date", "code"]
    for H in HOLDS:
        r, b = fwd[H]
        ev[f"ret{H}"] = r.stack().reindex(pd.MultiIndex.from_frame(ev[["date", "code"]])).values
        ev[f"bm{H}"] = b.reindex(ev.date).values
        ev[f"ex{H}"] = ev[f"ret{H}"] - ev[f"bm{H}"]
    ev["variant"] = name
    events.append(ev)
    for per, lo, hi in [("全期", "2000", "2100"), ("2021-2023", "2021", "2024"), ("2024-2026", "2024", "2100")]:
        e = ev[(ev.date >= lo) & (ev.date < hi)]
        row = dict(variant=name, period=per, n=len(e), weeks_with_pick=e.date.nunique(),
                   picks_per_week=len(e) / max(1, len(sig_dates[(sig_dates >= lo) & (sig_dates < hi)])))
        for H in HOLDS:
            x = e.dropna(subset=[f"ret{H}"])
            coh = x.groupby("date")[[f"ret{H}", f"ex{H}"]].mean()        # 每週等權一籃
            row.update({f"n{H}": len(x),
                        f"avg{H}": x[f"ret{H}"].mean(), f"med{H}": x[f"ret{H}"].median(),
                        f"win{H}": (x[f"ret{H}"] > 0).mean(),
                        f"ex{H}": x[f"ex{H}"].mean(), f"beat{H}": (x[f"ex{H}"] > 0).mean(),
                        f"big{H}": (x[f"ret{H}"] > (0.3 if H == 20 else 0.5)).mean(),   # 飆股比例
                        f"coh_ex{H}": coh[f"ex{H}"].mean(), f"coh_beat{H}": (coh[f"ex{H}"] > 0).mean()})
        rows.append(row)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "summary.csv"), index=False, encoding="utf-8-sig")
pd.concat(events).to_csv(os.path.join(OUT, "events.csv.gz"), index=False)
# 各年度
ev = pd.concat(events); ev["year"] = ev.date.dt.year
yr = ev.groupby(["variant", "year"]).agg(n=("ret20", "size"), avg20=("ret20", "mean"), ex20=("ex20", "mean"),
                                         avg60=("ret60", "mean"), ex60=("ex60", "mean")).reset_index()
yr.to_csv(os.path.join(OUT, "by_year.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250, "display.max_columns", 40)
f = res[res.period == "全期"][["variant", "n", "picks_per_week", "avg20", "win20", "ex20", "beat20", "big20", "coh_ex20", "avg60", "win60", "ex60", "beat60", "big60", "coh_ex60"]]
print(f.round(3).to_string(index=False))
print(res[res.period != "全期"][["variant", "period", "n", "avg20", "ex20", "avg60", "ex60", "coh_ex60"]].round(3).to_string(index=False))
print(yr.round(3).to_string(index=False))
