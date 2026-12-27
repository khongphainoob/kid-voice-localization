"""python eval/mt_quality.py <system> [n]   Translates the FLORES and Tatoeba samples; saves the hypotheses."""
import sys; from common import *; from voiceloc import mt
name, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv)>2 else 100
m = mt.load(name); out = {}
for ds in ("flores","tatoeba"):
    for l in LANGS:
        p = rd(f"data/{ds}.{l}.json")[:n]
        out[f"{ds}.{l}"] = m.translate([a for a,_ in p], "en", l)
wr(f"results/hyp.{name}.json", out); print(name, "ok")
