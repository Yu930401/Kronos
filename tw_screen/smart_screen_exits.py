"""在 smart_screen_backtest.py 的選股訊號上，比較不同出場/停損規則。
用法：python smart_screen_exits.py DATA_DIR RESULTS_DIR   （RESULTS_DIR 需有 events.csv.gz）
"""
import sys, os, glob
import numpy as np, pandas as pd

DATA, RES = sys.argv[1], sys.argv[2]
COST = 0.001425 * 2 + 0.003
MAXH = 120
VARS = ["0_", "1_", "5_", "7_"]

pf = sorted(glob.glob(os.path.join(DATA, "prices_*.parquet"))) or [os.path.join(DATA, "prices.parquet")]
px = pd.concat([pd.read_parquet(f) for f in pf]); px["date"] = pd.to_datetime(px["date"]); px["code"] = px["code"].astype(str)
px = px[px.volume > 0].drop_duplicates(["date", "code"])
W = lambda c: px.pivot(index="date", columns="code", values=c).sort_index()
close, adj, opn, high, low = W("close"), W("adj_close"), W("open"), W("high"), W("low")
first = close.notna().cumsum()
dret = adj / adj.ffill().shift(1) - 1
bad = (dret.abs() > 0.11) & (first > 5)
bad |= bad.shift(-1, fill_value=False) & (dret.shift(-1).abs() > 0.11)
fac = adj / close
A_open, A_close, A_high, A_low = (opn * fac).where(~bad), adj.where(~bad), (high * fac).where(~bad), (low * fac).where(~bad)
# 波動：EWMA 日報酬標準差（前一篇研究 Kronos+EWMA 合成只比純 EWMA 準約 5%，這裡用 EWMA 當代理）
r1 = np.log(A_close / A_close.shift(1))
sig = np.sqrt((r1 ** 2).ewm(span=20, min_periods=20).mean())
tr = pd.concat([(A_high - A_low).stack(), (A_high - A_close.shift(1)).abs().stack(), (A_low - A_close.shift(1)).abs().stack()], axis=1).max(axis=1).unstack()
atr = tr.ewm(span=14, min_periods=14).mean()
ma20 = A_close.rolling(20).mean()

dates = close.index; codes = close.columns
ci = {c: i for i, c in enumerate(codes)}; di = {d: i for i, d in enumerate(dates)}
O, Cc, S, ATR, MA, B = (M.reindex(columns=codes).values for M in (A_open, A_close, sig, atr, ma20, bad))

ev = pd.read_csv(os.path.join(RES, "events.csv.gz"), dtype={"code": str}, parse_dates=["date"])
ev = ev[ev.variant.str[:2].isin(VARS)]
ev0 = ev[ev.variant.str.startswith("0_")]
ev = pd.concat([ev[~ev.variant.str.startswith("0_")], ev0.sample(min(20000, len(ev0)), random_state=0)])

def run(t, j, rule):
    e = t + 1
    if e + 1 >= len(dates) or np.isnan(O[e, j]) or np.isnan(ATR[t, j]): return None
    px0 = O[e, j]; a0 = ATR[t, j]; s0 = S[t, j]; peak = px0
    hmax = 60 if rule in ("hold60", "stop8", "atr2") else MAXH
    for k in range(e, min(e + hmax, len(dates))):
        c = Cc[k, j]
        if B[k, j]: return None
        if np.isnan(c): continue
        peak = max(peak, c)
        hit = False
        if rule == "stop8": hit = c < px0 * 0.92
        elif rule == "atr2": hit = c < px0 - 2 * a0
        elif rule == "trail3atr": hit = c < peak - 3 * a0
        elif rule == "trail_ma20": hit = (k - e >= 5) and c < MA[k, j]
        elif rule == "atr2_trail3": hit = c < max(px0 - 2 * a0, peak - 3 * a0)
        if hit:
            if k + 1 >= len(dates) or np.isnan(O[k + 1, j]): return None
            return O[k + 1, j] / px0 - 1 - COST, k + 1 - e, s0
    k = min(e + hmax, len(dates)) - 1
    if k < e + hmax - 1: return None              # 未滿期間的不算
    return Cc[k, j] / px0 - 1 - COST, k - e + 1, s0

RULES = {"hold60": "持有60天(無停損)", "stop8": "固定停損-8%，最多60天", "atr2": "停損=進場-2×ATR，最多60天",
         "trail3atr": "移動停利：從最高收盤回落3×ATR，最多120天", "trail_ma20": "跌破20日均線出場，最多120天",
         "atr2_trail3": "初始2×ATR停損+3×ATR移動停利，最多120天"}
rows, trades = [], []
for rule in RULES:
    for (v, d, c) in ev[["variant", "date", "code"]].itertuples(index=False):
        if d not in di or c not in ci: continue
        out = run(di[d], ci[c], rule)
        if out: trades.append((rule, v, d, c) + out)
T = pd.DataFrame(trades, columns=["rule", "variant", "date", "code", "ret", "days", "sigma"])
T.to_csv(os.path.join(RES, "exit_trades.csv.gz"), index=False)

def stats(x):
    w, l = x.ret[x.ret > 0], x.ret[x.ret <= 0]
    # 波動倒數加權：每筆風險相同（部位大小 ∝ 1/σ）
    iv = 1 / x.sigma.clip(lower=0.005); vw = (x.ret * iv).sum() / iv.sum()
    return pd.Series(dict(n=len(x), avg=x.ret.mean(), med=x.ret.median(), win=(x.ret > 0).mean(),
                          avg_win=w.mean(), avg_loss=l.mean(), payoff=w.mean() / -l.mean() if len(l) else np.nan,
                          pf=w.sum() / -l.sum() if len(l) else np.nan, worst=x.ret.min(), days=x.days.mean(),
                          per20d=(x.ret.mean() / x.days.mean() * 20), volw_avg=vw,
                          y21_23=x[x.date < "2024"].ret.mean(), y24_26=x[x.date >= "2024"].ret.mean()))
res = T.groupby(["variant", "rule"]).apply(stats).reset_index()
res["rule_zh"] = res.rule.map(RULES)
res.to_csv(os.path.join(RES, "exit_summary.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250, "display.max_columns", 30)
print(res.drop(columns="rule_zh").round(4).to_string(index=False))
