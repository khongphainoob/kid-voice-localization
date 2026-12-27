"""Fills the @@...@@ tables in README.md from results/, so no number is typed by hand."""
from common import *; import numpy as np
c=rd("results/mt_score.json")["corpus"]; p=ROOT/"README.md"; s=p.read_text("utf-8"); N={"vi":"Vietnamese","fr":"French","de":"German","es":"Spanish"}
def lat(n,d):
    f=ROOT/f"results/lat.{n}.{d}.json"
    if not f.exists(): return "–"
    x=json.loads(f.read_text()); return f'{x["p50"]/1000:.2f} / {x["p95"]/1000:.2f} s'
av=lambda n,k: np.mean([c[n][f"{k}.{l}"] for l in LANGS])
mt="| Model | FLORES (news) | Tatoeba (short, spoken) | GPU p50 / p95 | CPU p50 / p95 |\n|---|---|---|---|---|\n"+"\n".join(f"| {t} | {av(n,'flores'):.1f} | {av(n,'tatoeba'):.1f} | {lat(n,'cuda')} | {lat(n,'cpu')} |" for n,t in (("nllb-600M","NLLB-600M"),("gemma3-4b","Gemma 3 4B (plain prompt, partly on CPU: it does not fit in 4 GB)"),("m2m100-418M","M2M100-418M")))
t=rd("results/tts_summary.json"); tts="| Language | Piper p50 / p95 | Piper CER | MMS-TTS p50 / p95 | MMS-TTS CER |\n|---|---|---|---|---|\n"
for l in LANGS: tts+=f"| {N[l]} | "+" | ".join(f'{t[e]["lang"][l]["p50"]/1000:.2f} / {t[e]["lang"][l]["p95"]/1000:.2f} s | {t[e]["lang"][l]["cer"]:.1%}' for e in("piper","mms"))+" |\n"
f=t["piper"]["faults"]; a=t["piper"]["check_ms"]; q={k:rd(f"results/lat.check.{k}.json") for k in("labse","nli")}
L="| Step | p50 | p95 |\n|---|---|---|\n| Text rules | under 1 ms | |\n"+"".join(f"| {n} | {q[k]['p50']:.0f} ms | {q[k]['p95']:.0f} ms |\n" for k,n in(("labse","Sentence similarity"),("nli","Two-way entailment")))+f"| Audio checks with Whisper-small | {a['p50']/1000:.2f} s | {a['p95']/1000:.2f} s |\n\nThis is fast enough for preparing lines in advance, which is the intended use. A live chatbot would need a faster speech check or none."
for k,v in {"MT":mt,"TTS":tts.strip(),"LAT":L,"F1":f"{sum(x[0] for x in f.values())} of {sum(x[1] for x in f.values())}","F2":"{} of {}".format(*t["piper"]["false_alarm"])}.items(): s=s.replace(f"@@{k}@@",v)
p.write_text(s,encoding="utf-8"); assert "@@" not in s
