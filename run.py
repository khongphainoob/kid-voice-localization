"""Localize the character lines into four languages.
   python run.py <system> [dev|test] [--no-audio]     systems: nllb-600M, m2m100-418M, gemma3-4b+kid
Translations are cached in results/tr.*.json, so the checks can be rerun without translating again."""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).parent/"eval"))
from common import *
from collections import Counter
from voiceloc import audio, mt, semantic, pipeline as pl
name = sys.argv[1]; part = "test" if "test" in sys.argv else "dev"; llm = name.startswith("gemma"); tm = {}
lines = rd("data/lines.en.json" if part=="dev" else "data/lines.test.en.json"); cache = f"results/tr.{name}.{part}.json"
def timed(k, f): a=time.perf_counter(); r=f(); tm[k]=tm.get(k,0)+time.perf_counter()-a; return r
if not (ROOT/cache).exists():
    m = mt.load(name)
    wr(cache, {l: pl.translate_lines(m, lines, l, "raw" if llm else "natural", split=not llm) for l in LANGS}); del m
    if llm: mt.free_gpu()
T = rd(cache); meaning = pl.MeaningCheck(semantic.LaBSE(), semantic.NLI(), rd("results/checkers.json")["model"])
rows = []
for l in LANGS: rows += timed("check_text", lambda: pl.decide(lines, T[l], l, meaning))
if "--no-audio" not in sys.argv:
    import soundfile as sf, torch
    del meaning; torch.cuda.empty_cache()
    asr = audio.ASR(); d = ROOT/"results/audio"/name; d.mkdir(parents=True, exist_ok=True); lim = rd("results/tts_summary.json")["piper"]["threshold"]
    for l in LANGS:
        v = audio.Piper(l)
        for r in [r for r in rows if r["lang"]==l]:
            w, sr = timed("audio", lambda: pl.speak(r, v, asr, lim[l])); sf.write(d/f"{r['id']}.{l}.ogg", w, sr)
wr(f"results/run.{name}.{part}.json", dict(rows=rows, seconds=tm))
print(name, part, dict(Counter(r["status"] for r in rows)), dict(Counter(i for r in rows for i in r["issues"]+r.get("audio_issues",[]))), {k:round(v,1) for k,v in tm.items()})
