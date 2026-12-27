"""Compares the automatic decision with the judgement in line_labels.json on the 25 fresh lines x 4 languages.
The safety sign-off rule is left out here, because it flags lines whatever the translation says."""
from common import *; import pathlib
def wilson(k,n,z=1.96):
    if not n: return [0,0]
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*((p*(1-p)/n+z*z/(4*n*n))**.5); return [(c-h)/d,(c+h)/d]
J=json.loads((ROOT/"eval/line_labels.json").read_text("utf-8")); out={}
for s in ("nllb-600M","gemma3-4b+kid"):
    kind={x:k for k,v in J[s].items() for x in v}
    R={f'{r["id"]}.{r["lang"]}':r for r in rd(f"results/run.{s}.test.json")["rows"]}
    assert set(kind)<=set(R); flag={k for k,r in R.items() if r["issues"]}; bad=set(kind); ok=set(R)-bad; passed=set(R)-flag
    slip=sorted(passed&bad)
    out[s]=dict(n=len(R),bad=len(bad),caught=len(bad&flag),false_flags=len(ok&flag),ok=len(ok),passed=len(passed),slipped=len(slip),
        slip_ci=wilson(len(slip),len(passed)),by_kind={k:[sum(x in flag for x in v),len(v)] for k,v in J[s].items()},
        slipped_safety=[x for x in slip if R[x]["category"]=="safety"])
    print(s,{k:v for k,v in out[s].items()}); 
    for x in slip: print("   slipped",kind[x],x,"|",R[x]["src"],"|",R[x]["tgt"])
    for x in sorted(ok&flag): print("   false flag",R[x]["issues"],x,"|",R[x]["tgt"])
R={f'{r["id"]}.{r["lang"]}':r for r in rd("results/run.gemma3-4b+persona.test.json")["rows"]}; c=J["persona_chat"]
out["persona_chat"]=[sum(bool(R[x]["issues"]) for x in c),len(c)]; print("persona prompt, chat instead of translation, flagged:",out["persona_chat"],[x for x in c if not R[x]["issues"]])
wr("results/line_eval.json",out)
