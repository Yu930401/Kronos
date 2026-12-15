import glob, sys, numpy as np, pandas as pd
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(sys.argv[1]+"/*.csv"))], ignore_index=True).dropna(subset=["real_vol20"])
d["date"]=pd.to_datetime(d.date)
data={}
for p in glob.glob((sys.argv[2] if len(sys.argv) > 2 else "data_tw") + "/*.csv"):
    q=pd.read_csv(p,parse_dates=["date"]); q=q[q.volume>0]; data[p.split("/")[-1][:-4]]=np.log(q.set_index("date").adj_close).diff()
def f(r):
    s=data[str(r.stock).zfill(4)]; s=s[s.index<=r.date].dropna()
    return pd.Series(dict(v60=s.iloc[-60:].std()*np.sqrt(252), ewma=np.sqrt((s.iloc[-120:]**2).ewm(alpha=0.06).mean().iloc[-1]*252)))
d=pd.concat([d,d.apply(f,axis=1)],axis=1)
dates=sorted(d.date.unique()); cut=dates[len(dates)//2]; A,B=d[d.date<cut],d[d.date>=cut]
X=lambda df,c: np.c_[np.ones(len(df)),np.log(df[c])]
for cols in (["ewma"],["past_vol20","v60"],["ewma","pred_vol"],["past_vol20","v60","pred_vol"],["pred_vol"]):
    out=[]
    for tr,te in ((A,B),(B,A)):
        b=np.linalg.lstsq(X(tr,cols),np.log(tr.real_vol20),rcond=None)[0]; e=X(te,cols)@b-np.log(te.real_vol20); out.append(np.sqrt((e**2).mean()))
    ball=np.linalg.lstsq(X(d,cols),np.log(d.real_vol20),rcond=None)[0]
    print(f"{'+'.join(cols):28s} OOS RMSE fwd={out[0]:.3f} bwd={out[1]:.3f}  full-sample coefs={np.round(ball,3)}")
