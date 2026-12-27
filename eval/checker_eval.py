"""Chooses thresholds on DEV at a 5% false-alarm budget, then reports catch rate on TEST."""
from common import *; import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
R=rd("data/pairs.json"); y=np.array([r["label"] for r in R]); dev=np.array([r["split"]=="dev" for r in R]); te=~dev
ty=np.array([r["type"] for r in R]); lg=np.array([r["lang"] for r in R]); TY=["negation","number","antonym","omission","mismatch"]
C={k:np.array(rd(f"results/chk.{k}.json")["scores"],float) for k in("labse","nli","back","number")}
def thr(s): return np.quantile(s[dev&(y==0)],.05)
def row(flag,mask=te):
    a,b=mask&(y==1),mask&(y==0)
    return dict(false_alarm=float(flag[b].mean()),catch=float(flag[a].mean()),**{t:float(flag[a&(ty==t)].mean()) for t in TY},
                by_lang={l:[float(flag[a&(lg==l)].mean()),float(flag[b&(lg==l)].mean())] for l in LANGS},n=[int(a.sum()),int(b.sum())])
out={}
flags={k:C[k]<thr(C[k]) for k in("labse","nli","back")}; flags["number"]=C["number"]<1
flags["nli_or_number"]=flags["nli"]|flags["number"]
def fit(feats):
    """Out-of-fold scores on dev (grouped by base sentence) choose the feature set; the final fit uses all of dev."""
    X=np.c_[tuple(C[k] for k in feats)]; new=lambda: LogisticRegression(class_weight="balanced",max_iter=1000)
    g=np.array([r["base"] for r in R]); oof=np.zeros(len(R)); D=np.flatnonzero(dev)
    for a,b in GroupKFold(5).split(X[D],y[D],g[D]): oof[D[b]]=-new().fit(X[D[a]],y[D[a]]).decision_function(X[D[b]])
    t=np.quantile(oof[dev&(y==0)],.05); m=new().fit(X[dev],y[dev])
    return dict(m=m,p=-m.decision_function(X),t=t,dev_auc=roc_auc_score(y[dev],-oof[dev]),dev_catch=(oof[dev&(y==1)]<t).mean(),feats=feats)
fits={"lr_4":fit(["labse","nli","back","number"]),"lr_3":fit(["labse","nli","number"])}
for k,f in fits.items(): flags[k]=f["p"]<f["t"]; print(k,"dev, out of fold: AUC %.3f, catch %.1f%%"%(f["dev_auc"],100*f["dev_catch"]))
for k,f in flags.items():
    out[k]=row(f)
    if k in C: out[k]["auc"]=float(roc_auc_score(y[te],-C[k][te]))
for k,f in fits.items(): out[k]["auc"]=float(roc_auc_score(y[te],-f["p"][te]))
best=fits["lr_3"]
try:
    j=np.array([np.nan if v is None else v for v in rd("results/chk.judge.json")["scores"]]); m=~np.isnan(j)
    out["llm_judge"]=row(j<.5,m)
    out["same_subset"]={k:row(f,m) for k,f in flags.items()}
except FileNotFoundError: pass
out["model"]=dict(coef=best["m"].coef_[0].tolist(),intercept=float(best["m"].intercept_[0]),threshold=float(best["t"]),features=best["feats"],
                  dev={k:[f["dev_auc"],f["dev_catch"]] for k,f in fits.items()},single={k:float(thr(C[k])) for k in("labse","nli","back")})
wr("results/checkers.json",out)
print(f"{'':15}{'AUC':>6}{'false':>7}{'catch':>7}"+"".join(f"{t:>10}" for t in TY))
def show(k,v): print(f"{k:15}{v.get('auc',float('nan')):6.3f}{v['false_alarm']:7.1%}{v['catch']:7.1%}"+"".join(f"{v[t]:10.0%}" for t in TY))
for k,v in out.items():
    if k not in("model","same_subset"): show(k,v)
if "same_subset" in out:
    print("-- same pairs as the LLM judge, n =",out["llm_judge"]["n"]); [show(k,v) for k,v in out["same_subset"].items()]
