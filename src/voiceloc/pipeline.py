"""One line in, one decision out: PASS (publish) or REVIEW (a person must look), always with the reasons."""
import re, time
import numpy as np
from . import audio, placeholders as ph
from .checks import check_text, numbers

class MeaningCheck:
    """Three scores -> one logistic regression fitted on the dev split (see eval/checker_eval.py)."""
    def __init__(self, labse, nli, model): self.l, self.n, self.m = labse, nli, model
    def score(self, src, tgt, lang):
        x = np.c_[self.l.score(src,tgt), self.n.score(src,tgt),
                  [float(numbers(s,"en")==numbers(t,lang)) for s,t in zip(src,tgt)]]
        return -(x @ np.array(self.m["coef"]) + self.m["intercept"])
    def ok(self, src, tgt, lang): return [bool(s >= self.m["threshold"]) for s in self.score(src,tgt,lang)]

def fill(t): return ph.PH.sub(lambda m: ph.NAMES.get(m.group(1), m.group(0)), t)  # a mangled {placeholder} stays visible

def split_sentences(t): return re.split(r"(?<=[.!?])\s+", t.strip())

def translate_lines(mt, lines, lang, how="natural", split=True):
    """split: NLLB and M2M100 are trained on single sentences and silently drop a short opening one ("Hi Emma!")."""
    p = [ph.protect(l["text"], how) for l in lines]
    parts = [split_sentences(a) if split else [a] for a,_ in p]
    flat = iter(mt.translate([s for x in parts for s in x], "en", lang))
    return [ph.restore(" ".join(next(flat) for _ in x), b) for x,(_,b) in zip(parts, p)]

def decide(lines, tgts, lang, meaning):
    ok = meaning.ok([fill(l["text"]) for l in lines], [fill(t) for t in tgts], lang)
    out = []
    for l,t,m in zip(lines,tgts,ok):
        issues = check_text(l["text"], t, lang, l["max_chars"]) + ([] if m else ["meaning"])
        # Policy: a wrong safety line can hurt a child, so a person signs off every one of them.
        policy = ["safety_signoff"] if l["category"]=="safety" else []
        out.append(dict(id=l["id"], lang=lang, category=l["category"], src=l["text"], tgt=t, issues=issues, policy=policy,
                        status="REVIEW" if issues or policy else "PASS"))
    return out

def speak(row, tts, asr, max_cer):
    text = fill(row["tgt"]); a = time.perf_counter()
    w, sr = tts.synth(text); b = time.perf_counter()
    issues = audio.signal_checks(w, sr, text); heard = asr.text(audio.resample16k(w, sr), row["lang"])
    c = audio.cer(text, heard, row["lang"])
    if c > max_cer: issues.append("asr_mismatch")
    row.update(heard=heard, cer=c, audio_issues=issues, tts_ms=(b-a)*1000, audio_check_ms=(time.perf_counter()-b)*1000)
    if issues: row["status"] = "REVIEW"
    return w, sr
