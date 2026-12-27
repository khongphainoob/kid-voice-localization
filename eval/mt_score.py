"""chrF++ against the human reference, with a paired bootstrap between every two systems."""
import glob, pathlib; from common import *; import numpy as np; from sacrebleu.metrics import CHRF
f=CHRF(word_order=2); H={pathlib.Path(p).stem[4:]:json.loads(open(p,encoding="utf-8").read()) for p in glob.glob(str(ROOT/"results/hyp.*.json"))}
out={"corpus":{},"diff":{}}; sent={}
for s,h in H.items():
    for k,hy in h.items():
        ref=[b for _,b in rd(f"data/{k}.json")][:len(hy)]
        out["corpus"].setdefault(s,{})[k]=f.corpus_score(hy,[ref]).score
        sent[s,k]=np.array([f.sentence_score(a,[b]).score for a,b in zip(hy,ref)])
rng=np.random.default_rng(0); S=sorted(H)
for ds in("flores","tatoeba"):
    for i,a in enumerate(S):
        for b in S[i+1:]:
            d=np.concatenate([sent[a,f"{ds}.{l}"]-sent[b,f"{ds}.{l}"] for l in LANGS])
            m=d[rng.integers(0,len(d),(4000,len(d)))].mean(1)
            out["diff"][f"{ds}|{a}|{b}"]=[float(d.mean()),float(np.quantile(m,.025)),float(np.quantile(m,.975))]
wr("results/mt_score.json",out)
for s in S: print(f"{s:14}"+"".join(f"{k}:{v:5.1f}  " for k,v in out["corpus"][s].items()))
for k,v in out["diff"].items(): print(k,"%.1f [%.1f, %.1f]"%tuple(v))
