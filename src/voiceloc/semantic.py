"""Reference-free meaning checks. Every function returns one score per pair; higher = closer in meaning."""
import torch
from sacrebleu.metrics import CHRF

class LaBSE:
    def __init__(self, device="cuda"):
        from transformers import AutoModel, AutoTokenizer
        n = "sentence-transformers/LaBSE"
        self.t = AutoTokenizer.from_pretrained(n); self.d = device
        self.m = AutoModel.from_pretrained(n, torch_dtype=torch.float16 if device=="cuda" else None).to(device).eval()
    @torch.inference_mode()
    def _emb(self, x):
        b = self.t(x, padding=True, truncation=True, max_length=128, return_tensors="pt").to(self.d)
        return torch.nn.functional.normalize(self.m(**b).pooler_output.float(), dim=-1)
    def score(self, src, tgt, bs=64):
        return [s for i in range(0,len(src),bs) for s in (self._emb(src[i:i+bs])*self._emb(tgt[i:i+bs])).sum(-1).tolist()]

class NLI:
    """Two-way entailment on the (source, translation) pair directly; the model is multilingual."""
    def __init__(self, device="cuda"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        n = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
        self.t = AutoTokenizer.from_pretrained(n); self.d = device
        self.m = AutoModelForSequenceClassification.from_pretrained(n).to(device).eval()
        self.e = {v.lower():k for k,v in self.m.config.id2label.items()}["entailment"]
    @torch.inference_mode()
    def _p(self, a, b):
        x = self.t(a, b, padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.d)
        with torch.autocast(self.d, dtype=torch.float16, enabled=self.d=="cuda"): l = self.m(**x).logits
        return l.float().softmax(-1)[:, self.e].tolist()
    def score(self, src, tgt, bs=32):
        out = []
        for i in range(0, len(src), bs):
            a, b = src[i:i+bs], tgt[i:i+bs]
            out += [min(p) for p in zip(self._p(a,b), self._p(b,a))]
        return out

class BackTranslation:
    """Translate back with a DIFFERENT model than the forward one, then compare characters (chrF)."""
    def __init__(self, mt): self.mt, self.f = mt, CHRF()
    def back(self, tgt, lang): return self.mt.translate(tgt, src=lang, tgt="en")
    def score(self, src, tgt, lang):
        return [self.f.sentence_score(b, [s]).score/100 for s,b in zip(src, self.back(tgt, lang))]
