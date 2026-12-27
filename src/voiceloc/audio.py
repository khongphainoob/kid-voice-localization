"""Text-to-speech back-ends, speech recognition round trip, and audio checks."""
import pathlib, re, unicodedata
import numpy as np
from num2words import num2words

ROOT = pathlib.Path(__file__).resolve().parents[2]
PIPER = {"vi":"vi_VN-vais1000-medium","fr":"fr_FR-siwis-medium","de":"de_DE-thorsten-medium","es":"es_ES-davefx-medium"}
MMS = {"vi":"vie","fr":"fra","de":"deu","es":"spa"}

class Piper:
    name = "piper"
    def __init__(self, lang):
        from piper import PiperVoice
        self.v = PiperVoice.load(str(ROOT/"models/piper"/(PIPER[lang]+".onnx")))
    def synth(self, text):
        c = list(self.v.synthesize(text))
        return np.concatenate([x.audio_float_array for x in c]), c[0].sample_rate

class MMSTTS:
    name = "mms"
    def __init__(self, lang):
        import torch; from transformers import AutoTokenizer, VitsModel
        n = f"facebook/mms-tts-{MMS[lang]}"; self.torch, self.lang = torch, lang
        self.t, self.m = AutoTokenizer.from_pretrained(n), VitsModel.from_pretrained(n).eval()
    def synth(self, text):
        # MMS has no digits in its alphabet and would silently skip them.
        text = re.sub(r"\d+", lambda m: num2words(int(m.group()), lang=self.lang), text)
        self.torch.manual_seed(0)
        with self.torch.inference_mode(): w = self.m(**self.t(text, return_tensors="pt")).waveform[0].numpy()
        return w, self.m.config.sampling_rate

def resample16k(w, sr):
    from math import gcd; from scipy.signal import resample_poly
    g = gcd(sr, 16000); return resample_poly(w, 16000//g, sr//g).astype(np.float32)

class ASR:
    def __init__(self, size="small", device="cuda"):
        import torch  # noqa: F401  loads the CUDA DLLs that CTranslate2 needs on Windows
        from faster_whisper import WhisperModel
        self.m = WhisperModel(size, device=device, compute_type="int8_float16" if device=="cuda" else "int8")
    def text(self, w16, lang):
        seg, _ = self.m.transcribe(w16, language=lang, beam_size=1, condition_on_previous_text=False, without_timestamps=True)
        return " ".join(s.text.strip() for s in seg)

def spoken(t, lang):
    """Lower-case, digits to words, punctuation removed: so '3' and 'three' count as the same speech."""
    t = unicodedata.normalize("NFC", t).lower()
    t = re.sub(r"\d+", lambda m: " "+num2words(int(m.group()), lang=lang)+" ", t)
    return " ".join(re.sub(r"[^\w\s]", " ", t).split())

def cer(ref, hyp, lang):
    import jiwer
    return jiwer.cer(spoken(ref, lang), spoken(hyp, lang) or "∅")

def signal_checks(w, sr, text):
    """Cheap checks that need no model."""
    dur, out = len(w)/sr, []
    rms = float(np.sqrt(np.mean(w**2))) if len(w) else 0.0
    if rms < 0.005: return ["silent"]
    if np.mean(np.abs(w) >= 0.999) > 0.001: out.append("clipped")
    voiced = np.flatnonzero(np.abs(w) > 0.02)
    speech = (voiced[-1]-voiced[0])/sr if len(voiced) else 0
    cps = len(text)/max(speech, 1e-3)
    if cps > 30 or cps < 5: out.append("speech_rate")
    if dur - speech > 1.5: out.append("long_silence")
    return out
