"""Checks that model/fast_inference.py reproduces the original inference exactly (top_k=1) and times both."""
import sys,time,numpy as np,torch
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from model import Kronos, KronosTokenizer
from model.kronos import auto_regressive_inference
from model.fast_inference import fast_auto_regressive_inference
torch.set_num_threads(4)
tok=KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base").eval()
m=Kronos.from_pretrained("NeoQuasar/Kronos-small").eval()
torch.manual_seed(1)
B=4; r=torch.randn(B,256).cumsum(1)
x=torch.stack([r,r+0.3,r-0.3,r+0.1,torch.randn(B,256),torch.randn(B,256)],-1); x=(x-x.mean(1,keepdim=True))/x.std(1,keepdim=True)
xs=torch.zeros(B,256,5); xs[...,2]=torch.arange(256)%5; ys=torch.zeros(B,20,5)
t=time.time(); a=auto_regressive_inference(tok,m,x,xs,ys,512,20,5,1.0,1,0.9,2); t1=time.time()-t
t=time.time(); b=fast_auto_regressive_inference(tok,m,x,xs,ys,20,5,1.0,1,0.9,2).mean(1); t2=time.time()-t
print("orig",t1,"fast",t2,"maxdiff",np.abs(a-b).max(), "pred part diff", np.abs(a[:,-20:]-b[:,-20:]).max())
