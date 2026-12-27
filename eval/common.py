import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"src"))
LANGS = ("vi","fr","de","es")
def rd(p): return json.loads((ROOT/p).read_text("utf-8"))
def wr(p, o): (ROOT/p).write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")
def pct(x, q):
    import numpy as np; return float(np.percentile(x, q))
