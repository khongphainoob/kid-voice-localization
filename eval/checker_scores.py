"""python eval/checker_scores.py <labse|nli|back|number|judge>   Scores all labelled pairs with one checker."""
import sys, time; from common import *
name=sys.argv[1]; R=rd("data/pairs.json"); S=[r["src"] for r in R]; T=[r["tgt"] for r in R]
idx=list(range(len(R)))
if name in("labse","nli"):
    from voiceloc import semantic
    c=(semantic.LaBSE if name=="labse" else semantic.NLI)(); c.score(S[:4],T[:4])
    a=time.perf_counter(); s=c.score(S,T); bt=time.perf_counter()-a
    lat=[]
    for i in range(0,len(R),40): a=time.perf_counter(); c.score(S[i:i+1],T[i:i+1]); lat.append((time.perf_counter()-a)*1000)
elif name=="back":
    from voiceloc import semantic, mt
    c=semantic.BackTranslation(mt.load("m2m100-418M")); s=[None]*len(R); bt=0; lat=[]
    for l in LANGS:
        I=[i for i in idx if R[i]["lang"]==l]; a=time.perf_counter()
        for i,v in zip(I,c.score([S[i] for i in I],[T[i] for i in I],l)): s[i]=v
        bt+=time.perf_counter()-a
        for i in I[::40]: a=time.perf_counter(); c.score([S[i]],[T[i]],l); lat.append((time.perf_counter()-a)*1000)
elif name=="number":
    from voiceloc.checks import numbers
    a=time.perf_counter(); s=[float(numbers(r["src"],"en")==numbers(r["tgt"],r["lang"])) for r in R]; bt=time.perf_counter()-a; lat=[bt*1000/len(R)]
else:  # LLM judge, test split only: 1 in 5 base sentences, clean and broken version of each
    from voiceloc import mt
    bases=sorted({r["base"] for r in R if r["split"]=="test"})[::5]
    idx=[i for i in idx if R[i]["base"] in set(bases)]; j=mt.OllamaMT(); s={}; lat=[]
    q=("English: {a}\n{l}: {b}\n\nIs the {l} text a correct translation of the English? Check negation, numbers, opposites "
       "and missing sentences. Small wording differences are fine. Answer with one word: YES or NO.")
    j.ask("Say OK",3)
    for i in idx:
        a=time.perf_counter(); s[i]=float(j.ask(q.format(a=S[i],b=T[i],l=mt.NAME[R[i]["lang"]]),4).upper().startswith("YES")); lat.append((time.perf_counter()-a)*1000)
    s=[s.get(i) for i in range(len(R))]; bt=sum(lat)/1000
wr(f"results/chk.{name}.json",dict(scores=s,batch_s=bt,n=len(idx),p50=pct(lat,50),p95=pct(lat,95))); print(name,round(bt,1),"s",round(pct(lat,50),1),"ms p50")
