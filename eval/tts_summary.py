"""Per engine and language: speed, round-trip error, and fault detection (threshold from dev clips, result on test clips)."""
from common import *; import numpy as np; out={}
for e in("piper","mms"):
    R=rd(f"results/tts.{e}.json"); o=out[e]=dict(lang={},threshold={},faults={})
    for l in LANGS:
        x=[r for r in R if r["lang"]==l]; c=np.array([r["clean"]["cer"] for r in x])
        o["lang"][l]=dict(n=len(x),p50=pct([r["synth_ms"] for r in x],50),p95=pct([r["synth_ms"] for r in x],95),
            rtf=sum(r["synth_ms"] for r in x)/1000/sum(r["dur"] for r in x),cer=float(c.mean()),cer_median=float(np.median(c)),exact=float((c==0).mean()))
        o["threshold"][l]=float(max(.15,np.quantile([r["clean"]["cer"] for r in x if r["split"]=="dev"],.95)))
    te=[r for r in R if r["split"]=="test"]; bad=lambda r,k: bool(k["signal"]) or k["cer"]>o["threshold"][r["lang"]]
    o["false_alarm"]=[sum(bad(r,r["clean"]) for r in te),len(te)]
    for k in te[0]["faults"]: o["faults"][k]=[sum(bad(r,r["faults"][k]) for r in te),len(te),sum(bool(r["faults"][k]["signal"]) for r in te)]
    o["check_ms"]=dict(p50=pct([r["clean"]["ms"] for r in R],50),p95=pct([r["clean"]["ms"] for r in R],95))
    print(e); [print("  ",l,{k:round(v,3) for k,v in d.items()},"thr %.2f"%o["threshold"][l]) for l,d in o["lang"].items()]; print("   false alarm",o["false_alarm"],o["faults"],o["check_ms"])
wr("results/tts_summary.json",out)
