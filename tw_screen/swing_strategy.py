"""多因子波段策略：持股組合模擬 + 樣本內選參數 / 樣本外驗證。
用法：python swing_strategy.py DATA_DIR OUT_DIR [BENCH_0050_CSV]
  DATA_DIR: prices_*.parquet, revenue.csv, insti.parquet, index.csv
  BENCH_0050_CSV (可選): date, adj_close  —— 0050 含息報酬當基準
規則（每週最後交易日收盤後計算，隔天收盤成交，保守處理）：
  - 可投資：股價>=10、20日平均成交金額>=3000萬、上市滿一年
  - 分數：各因子在當日橫斷面的百分位平均
  - 買進分數最高的 N 檔等權；已持有者只要仍在前 2N 名就續抱（降低週轉）
  - 災難停損：收盤跌破進場價×(1-stop) 隔天出場，空位等下次換股
  - 大盤濾網：加權指數 < 200日均線時不開新倉（舊倉照規則處理）
"""
import sys, os, glob, itertools
import numpy as np, pandas as pd

DATA, OUT = sys.argv[1], sys.argv[2]
BENCH = sys.argv[3] if len(sys.argv) > 3 else None
os.makedirs(OUT, exist_ok=True)
COST_BUY, COST_SELL = 0.001425, 0.001425 + 0.003
START, SPLIT = "2021-03-01", "2024-01-01"

def rd(name):
    p = os.path.join(DATA, name)
    return pd.read_parquet(p) if p.endswith("parquet") else pd.read_csv(p, dtype={"code": str})

pf = sorted(glob.glob(os.path.join(DATA, "prices_*.parquet"))) or [os.path.join(DATA, "prices.parquet")]
px = pd.concat([pd.read_parquet(f) for f in pf]); px["date"] = pd.to_datetime(px["date"]); px["code"] = px["code"].astype(str)
px = px[px.volume > 0].drop_duplicates(["date", "code"])
W = lambda c: px.pivot(index="date", columns="code", values=c).sort_index()
close, adj, vol = W("close"), W("adj_close"), W("volume")
dates, codes = close.index, close.columns
age = close.notna().cumsum()
dret = adj / adj.ffill().shift(1) - 1
bad = (dret.abs() > 0.11) & (age > 5)
bad |= bad.shift(-1, fill_value=False) & (dret.shift(-1).abs() > 0.11)
adj = adj.where(~bad)
ret = (adj.ffill() / adj.ffill().shift(1) - 1).where(~bad, 0).fillna(0)   # 錯價日/停牌日報酬記 0
A = adj.ffill()

# ---- 因子 ----
value20 = (close * vol).rolling(20, min_periods=15).mean()
investable = (close >= 10) & (value20 >= 3e7) & (age >= 250) & adj.notna()
recent_bad = bad.rolling(60, min_periods=1).max().astype(bool)
investable &= ~recent_bad
F = {}
F["mom"] = A.shift(20) / A.shift(250) - 1                       # 12-1 月動能
F["high52"] = A / A.rolling(250, min_periods=200).max()          # 距 52 週高
rv = rd("revenue.csv"); rv["code"] = rv["code"].astype(str)
rv = rv.groupby(["code", "year", "month"], as_index=False)["revenue"].sum()
rv["ym"] = pd.PeriodIndex.from_fields(year=rv.year, month=rv.month, freq="M")
R = rv.pivot(index="ym", columns="code", values="revenue").sort_index()
R = R.reindex(pd.period_range(R.index.min(), R.index.max(), freq="M")).where(lambda x: x > 0)
s3 = R.rolling(3).sum(); Y = (s3 / s3.shift(12) - 1).clip(-1, 5)
Y.index = [(p + 1).to_timestamp() + pd.Timedelta(days=10) for p in Y.index]
F["rev"] = Y.reindex(Y.index.union(dates)).sort_index().ffill(limit=70).reindex(index=dates, columns=codes)
ins = rd("insti.parquet"); ins["date"] = pd.to_datetime(ins["date"]); ins["code"] = ins["code"].astype(str)
NET = ins.pivot_table(index="date", columns="code", values="total_net", aggfunc="sum").reindex(index=dates, columns=codes)
F["ins"] = NET.fillna(0).rolling(20).sum() / vol.rolling(20).sum()
F["ins"][NET.notna().any(axis=1).rolling(20).min() < 1] = np.nan

idx = rd("index.csv"); idx["date"] = pd.to_datetime(idx["date"])
sc = next((c for c in ("symbol", "code") if c in idx.columns), None)
if sc:
    s = idx[sc].astype(str).str.upper(); idx = idx[s.str.contains("TWII") & ~s.str.contains("TWO")]
twii = idx.set_index("date")["close"].reindex(dates).ffill()
regime_ok = twii >= twii.rolling(200).mean()

wk_end = pd.Series(dates, index=dates).resample("W-FRI").last().dropna()
reb = set(wk_end[wk_end >= START])

def ranks(keys):
    P = [F[k].where(investable).rank(axis=1, pct=True) for k in keys]
    sc = sum(p.fillna(0.0) for p in P) / len(P)
    ok = sum(p.notna().astype(int) for p in P) == len(P)
    return sc.where(ok & investable)

SCORE_CACHE = {}
def simulate(keys, N, stop, regime):
    key = tuple(keys)
    if key not in SCORE_CACHE: SCORE_CACHE[key] = ranks(keys)
    S = SCORE_CACHE[key]
    Rv, Av = ret.values, A.values
    col = {c: i for i, c in enumerate(codes)}
    pos = {}            # code_idx -> [value, entry_price]
    cash = 1.0; eq = []; pending = None; trades = []
    for t, d in enumerate(dates):
        if d < pd.Timestamp(START): continue
        # 1) 持股當日報酬
        for j in pos: pos[j][0] *= 1 + Rv[t, j]
        # 2) 執行昨天決定的換股（今天收盤成交）
        if pending is not None:
            sell, buy = pending
            for j in sell:
                if j in pos:
                    v, e0 = pos.pop(j); cash += v * (1 - COST_SELL); trades.append(Av[t, j] / e0 - 1)
            if buy:
                tot = cash + sum(v for v, _ in pos.values())
                slot = tot / N
                for j in buy:
                    amt = min(slot, cash)
                    if amt <= 1e-9: break
                    cash -= amt; pos[j] = [amt * (1 - COST_BUY), Av[t, j]]
            pending = None
        # 3) 災難停損（今天收盤觸發，明天收盤出場）
        sell = [j for j, (v, e0) in pos.items() if stop and Av[t, j] < e0 * (1 - stop)]
        buy = []
        # 4) 週換股
        if d in reb:
            s = S.iloc[t].dropna().sort_values(ascending=False)
            top2 = set(col[c] for c in s.index[:2 * N])
            sell += [j for j in pos if j not in top2 and j not in sell]
            if regime_ok.iloc[t] or not regime:
                keep = len(pos) - len(set(sell))
                buy = [col[c] for c in s.index[:N] if col[c] not in pos][:max(0, N - keep)]
        if sell or buy: pending = (list(set(sell)), buy)
        eq.append((d, cash + sum(v for v, _ in pos.values()), len(pos)))
    e = pd.DataFrame(eq, columns=["date", "equity", "n"]).set_index("date")
    return e, np.array(trades)

def metrics(eqs, lo, hi):
    e = eqs[(eqs.index >= lo) & (eqs.index < hi)]
    r = e.pct_change().dropna()
    yrs = len(r) / 245
    cagr = (e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1
    vol_ = r.std() * np.sqrt(245)
    mdd = (e / e.cummax() - 1).min()
    return cagr, vol_, cagr / vol_ if vol_ > 0 else np.nan, mdd

bench = {"TWII(不含息)": twii}
if BENCH and os.path.exists(BENCH):
    b = pd.read_csv(BENCH, parse_dates=["date"]).set_index("date")["adj_close"]
    bench["0050(含息)"] = b.reindex(dates).ffill()

GRID = dict(keys=[("high52", "rev", "ins"), ("mom", "rev", "ins"), ("high52", "rev"), ("mom", "high52", "rev", "ins"), ("high52", "ins")],
            N=[10, 20], stop=[0, 0.2], regime=[False, True])
rows, curves = [], {}
for keys, N, stop, regime in itertools.product(*GRID.values()):
    e, tr = simulate(keys, N, stop, regime)
    name = f"{'+'.join(keys)}|N{N}|stop{int(stop*100)}|regime{int(regime)}"
    curves[name] = e.equity
    row = dict(name=name, avg_hold=e.n.mean(), trades=len(tr), trade_win=(tr > 0).mean() if len(tr) else np.nan,
               trade_avg=tr.mean() if len(tr) else np.nan)
    for tag, lo, hi in [("in", START, SPLIT), ("out", SPLIT, "2100"), ("all", START, "2100")]:
        c, v, sh, m = metrics(e.equity, lo, hi)
        row.update({f"{tag}_cagr": c, f"{tag}_vol": v, f"{tag}_sharpe": sh, f"{tag}_mdd": m})
    rows.append(row); print(name, round(row["in_sharpe"], 2), round(row["out_sharpe"], 2), flush=True)
res = pd.DataFrame(rows).sort_values("in_sharpe", ascending=False)
for bn, b in bench.items():
    bb = b[b.index >= START].dropna()
    row = dict(name="基準:" + bn)
    for tag, lo, hi in [("in", START, SPLIT), ("out", SPLIT, "2100"), ("all", START, "2100")]:
        c, v, sh, m = metrics(bb, lo, hi)
        row.update({f"{tag}_cagr": c, f"{tag}_vol": v, f"{tag}_sharpe": sh, f"{tag}_mdd": m})
    res = pd.concat([res, pd.DataFrame([row])])
res.to_csv(os.path.join(OUT, "swing_grid.csv"), index=False, encoding="utf-8-sig")
C = pd.DataFrame(curves); C.to_csv(os.path.join(OUT, "swing_curves.csv.gz"))
best = res.iloc[0]["name"]
yr = pd.DataFrame({best: C[best], **{k: v for k, v in bench.items()}}).loc[START:].resample("YE").last()
yr = yr.pct_change().fillna(yr.iloc[0] / pd.DataFrame({best: C[best], **bench}).loc[START:].iloc[0] - 1)
yr.to_csv(os.path.join(OUT, "swing_best_by_year.csv"), encoding="utf-8-sig")
pd.set_option("display.width", 250, "display.max_columns", 30)
cols = ["name", "avg_hold", "trades", "trade_win", "trade_avg", "in_cagr", "in_sharpe", "in_mdd", "out_cagr", "out_sharpe", "out_mdd", "all_cagr", "all_sharpe", "all_mdd"]
print(res[cols].round(3).to_string(index=False))
print("樣本內最佳:", best); print(yr.round(3).to_string())
print("樣本外 sharpe 中位數(全部組合):", round(res[res.name.str.contains(r"\|N")].out_sharpe.median(), 3))
