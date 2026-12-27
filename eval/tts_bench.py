"""python eval/tts_bench.py <piper|mms>   40 human-written sentences per language: speed, then ASR round trip,
then the same clips with a known fault to see whether the audio checks notice."""
import sys, time; from common import *; from voiceloc import audio; import numpy as np
eng=sys.argv[1]; rng=np.random.default_rng(0); clips=[]
for l in LANGS:
    v=(audio.Piper if eng=="piper" else audio.MMSTTS)(l); v.synth("Test.")
    for _,t in [p for p in rd(f"data/tatoeba.{l}.json") if len(p[1])>=20][:40]:
        a=time.perf_counter(); w,sr=v.synth(t); clips.append(dict(lang=l,text=t,w=w,sr=sr,ms=(time.perf_counter()-a)*1000))
asr=audio.ASR(); rows=[]
def check(c,w):
    a=time.perf_counter(); sig=audio.signal_checks(w,c["sr"],c["text"]); h=asr.text(audio.resample16k(w,c["sr"]),c["lang"])
    return dict(signal=sig,hyp=h,cer=audio.cer(c["text"],h,c["lang"]),ms=(time.perf_counter()-a)*1000)
for i,c in enumerate(clips):
    same=[d for d in clips if d["lang"]==c["lang"]]; other=same[(i+7)%len(same)]["w"]; w=c["w"]
    r=dict(lang=c["lang"],text=c["text"],synth_ms=c["ms"],dur=len(w)/c["sr"],split="dev" if i%2==0 else "test",clean=check(c,w),
      faults={"wrong_line":check(c,other),"cut_off":check(c,w[:int(len(w)*.6)]),"silent":check(c,w*0.001),"clipped":check(c,np.clip(w*12,-1,1))})
    rows.append(r)
wr(f"results/tts.{eng}.json",rows)
for l in LANGS:
    x=[r for r in rows if r["lang"]==l]
    print(eng,l,"p50 %.0f p95 %.0f ms"%(pct([r["synth_ms"] for r in x],50),pct([r["synth_ms"] for r in x],95)),"RTF %.3f"%(sum(r["synth_ms"] for r in x)/1000/sum(r["dur"] for r in x)),"CER %.3f"%np.mean([r["clean"]["cer"] for r in x]),"median %.3f"%np.median([r["clean"]["cer"] for r in x]))
