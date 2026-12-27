"""python eval/mt_latency.py <system> <cuda|cpu> [n]   One line at a time, after warm-up. Run alone."""
import sys, time; from common import *; from voiceloc import mt
name, dev = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv)>3 else 40
m = mt.load(name, dev); T=[l["text"].replace("{child_name}","Anna").replace("{count}","17") for l in rd("data/lines.en.json")][:n]
for l in LANGS: m.translate(T[:1],"en",l)
ts=[]
for l in LANGS:
    for t in T:
        a=time.perf_counter(); m.translate([t],"en",l); ts.append((time.perf_counter()-a)*1000)
r=dict(system=name,device=dev,n=len(ts),p50=pct(ts,50),p95=pct(ts,95)); wr(f"results/lat.{name}.{dev}.json",r); print(r)
