"""Builds labelled translation pairs from Tatoeba (CC BY 2.0, human translations).

Each base pair gives one CLEAN example and one BROKEN example of the same sentence, so a checker cannot
win by noticing which sentences contain numbers or negations. The error is injected on the English side:
the translation stays a natural human sentence and only the *meaning match* is wrong.
Dev and test are split by base sentence. Thresholds are chosen on dev only.
"""
import bz2, json, pathlib, random, re

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT/"cache/raw"
ISO = {"vi":"vie","fr":"fra","de":"deu","es":"spa"}
PER_TYPE = 50
NUMS = "two three four five six seven eight nine ten eleven twelve".split()
ANT = [("open","close"),("hot","cold"),("big","small"),("before","after"),("always","never"),("inside","outside"),
       ("happy","sad"),("good","bad"),("early","late"),("buy","sell"),("love","hate"),("black","white"),
       ("easy","difficult"),("rich","poor"),("win","lose"),("mother","father"),("boy","girl"),
       ("yesterday","tomorrow"),("morning","evening"),("north","south"),("day","night"),("old","young")]
ANTM = {**dict(ANT), **{b:a for a,b in ANT}}
AUX = r"(is|are|was|were|can|will|should|must|could|would)"

def lines(p):
    with bz2.open(p, "rt", encoding="utf-8") as f:
        for l in f: yield l.rstrip("\n").split("\t")

def neg(s):
    if s.endswith("?"): return None
    if re.match(r"(Don't|Do not) \w", s):
        r = re.sub(r"^(Don't|Do not) ", "", s); return r[0].upper()+r[1:]
    m = re.search(rf"\b{AUX}(n't| not)\b", s)
    if m and m.group(1)!="ca": return s[:m.start()]+m.group(1)+s[m.end():]
    if re.search(r"\bcan't\b", s): return re.sub(r"\bcan't\b","can",s,count=1)
    if re.search(r"\bwon't\b", s): return re.sub(r"\bwon't\b","will",s,count=1)
    if re.search(r"\b(not|never|no|nothing|nobody|none)\b|n't", s, re.I): return None
    m = re.search(rf"^(\w+|\w+ \w+) {AUX} ", s)
    return s[:m.end()]+"not "+s[m.end():] if m else None

def num(s, rng):
    m = re.search(r"\b("+"|".join(NUMS)+r")\b", s)
    if m: return s[:m.start()]+rng.choice([n for n in NUMS if n!=m.group(1)])+s[m.end():]
    m = re.search(r"(?<![\d.,:])([2-9]|[1-9]\d)(?![\d.,:]\d|\d)", s)
    if m:
        v=int(m.group(1)); return s[:m.start()]+str(rng.choice([x for x in range(2,60) if x!=v]))+s[m.end():]

def ant(s):
    m = re.search(r"\b("+"|".join(ANTM)+r")\b", s)
    return s[:m.start()]+ANTM[m.group(1)]+s[m.end():] if m else None

def main():
    eng = {r[0]: r[2] for r in lines(RAW/"eng_sentences.tsv.bz2")}
    rows = []
    for lang, iso in ISO.items():
        rng = random.Random(f"kid-{lang}")
        tgt = {r[0]: r[2] for r in lines(RAW/f"{iso}_sentences.tsv.bz2")}
        pairs = [(eng[b],tgt[a]) for a,b in lines(RAW/f"{iso}-eng_links.tsv.bz2") if a in tgt and b in eng]
        rng.shuffle(pairs)
        seen=set(); P=[]
        for s,t in pairs:
            if s in seen or t in seen or not 4<=len(s.split())<=14 or not 8<=len(t)<=110: continue
            seen|={s,t}; P.append((s,t))
        got={k:[] for k in("negation","number","antonym","omission","mismatch")}
        it=iter(P)
        for s,t in it:
            for k,f in (("negation",neg),("number",lambda x:num(x,rng)),("antonym",ant)):
                if len(got[k])<PER_TYPE and (b:=f(s)):
                    got[k].append(((s,t),(b,t))); break
            else:
                if len(got["omission"])<PER_TYPE:
                    s2,t2=next(it); got["omission"].append(((f"{s} {s2}",f"{t} {t2}"),(f"{s} {s2}",t)))
                elif len(got["mismatch"])<PER_TYPE:
                    s2,t2=next(it); got["mismatch"].append(((s,t),(s,t2)))
            if all(len(v)>=PER_TYPE for v in got.values()): break
        for k,v in got.items():
            for i,(c,b) in enumerate(v):
                sp="dev" if i%2==0 else "test"; base=f"{lang}-{k}-{i}"
                rows.append(dict(base=base,lang=lang,split=sp,type=k,label=0,src=c[0],tgt=c[1]))
                rows.append(dict(base=base,lang=lang,split=sp,type=k,label=1,src=b[0],tgt=b[1]))
        print(lang,len(P),{k:len(v) for k,v in got.items()})
        used={r["src"] for r in rows}
        mt=[p for p in P if p[0] not in used][:100]
        (ROOT/f"data/tatoeba.{lang}.json").write_text(json.dumps(mt,ensure_ascii=False,indent=0),encoding="utf-8")
        F=RAW/"flores200_dataset/devtest"; code={"vi":"vie_Latn","fr":"fra_Latn","de":"deu_Latn","es":"spa_Latn"}[lang]
        fl=list(zip((F/"eng_Latn.devtest").read_text("utf-8").splitlines(),(F/f"{code}.devtest").read_text("utf-8").splitlines()))
        fl=fl[::10][:100]
        (ROOT/f"data/flores.{lang}.json").write_text(json.dumps(fl,ensure_ascii=False,indent=0),encoding="utf-8")
    (ROOT/"data/pairs.json").write_text(json.dumps(rows,ensure_ascii=False,indent=0),encoding="utf-8")
    print(len(rows))
main()
