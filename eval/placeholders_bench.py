"""python eval/placeholders_bench.py <system>   How often does each strategy keep every {placeholder} intact?"""
import sys; from common import *; from voiceloc import mt, placeholders as ph; from voiceloc.pipeline import translate_lines; from collections import Counter
n=sys.argv[1]; m=mt.load(n); L=[l for l in rd("data/lines.en.json") if ph.find(l["text"])]; r={}
for how,split in(("raw",False),("tag",False),("natural",False),("natural",True)):
    ok=[];ex=[]
    for l in LANGS:
        for a,b in zip(L,translate_lines(m,L,l,how,split)):
            g=Counter(ph.find(a["text"]))==Counter(ph.find(b)); ok.append(g); ex+=[] if g else [[l,a["text"],b]]
    how+="+split" if split else ""; r[how]=dict(kept=sum(ok),n=len(ok),failures=ex); print(n,how,sum(ok),"/",len(ok),ex[:2])
wr(f"results/ph.{n}.json",r)
