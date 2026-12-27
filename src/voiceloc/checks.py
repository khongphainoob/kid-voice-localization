"""Deterministic checks. Each returns a list of issue strings; an empty list means the line is clean."""
import json, pathlib, re, unicodedata
from collections import Counter
from functools import lru_cache
from num2words import num2words
from . import placeholders

RULES = json.loads((pathlib.Path(__file__).resolve().parents[2]/"data/rules.json").read_text("utf-8"))

def norm(s): return unicodedata.normalize("NFC", s)
def has_word(word, text, flags=re.I): return re.search(rf"(?<!\w){re.escape(norm(word))}(?!\w)", norm(text), flags)

@lru_cache
def _words(lang):
    """Number words 2..99, longest first. 'one' is skipped: in fr/de/es it is also the article 'a'."""
    d = {}
    for n in range(2, 100):
        w = num2words(n, lang=lang).lower(); d[w] = n; d[w.replace("-", " ")] = n
    if lang == "vi": d.update({"tư": 4, "nửa": None}); d.pop("nửa")
    return re.compile(r"(?<!\w)(" + "|".join(sorted(map(re.escape, d), key=len, reverse=True)) + r")(?!\w)"), d

_VI_NUM = r"(?:\d+|một|hai|ba|bốn|tư|năm|sáu|bảy|tám|chín|mười|mươi|trăm|nghìn|ngàn)"
def _vi_not_numbers(t):
    """'năm' is both 'five' and 'year'; months and weekdays are written with number words too."""
    t = re.sub(r"\b(tháng|thứ) (hai|ba|tư|bốn|năm|sáu|bảy|tám|chín|mười)\b( (một|hai)\b)?", r"\1", t)
    t = re.sub(rf"\b({_VI_NUM}) năm\b", r"\1 _", t)                                   # hai năm = two years
    t = re.sub(r"\b(mỗi|nhiều|vài|mấy|hàng|cả|các|những|trong|từ|vào) năm\b", r"\1 _", t)
    return re.sub(r"\bnăm (?=sau|nay|ngoái|trước|qua|tới|mới|học|\d{4})|(?<!, )\bnăm(?=\W*$|[.,!?])", "_ ", t)

def numbers(text, lang):
    t = norm(text).lower(); rx, d = _words(lang)
    if lang == "vi": t = _vi_not_numbers(t)
    digits = [int(x) for x in re.findall(r"(?<![\d.,:])\d+(?![\d.,:]*\d)", t)]
    return Counter(n for n in digits if n != 1) + Counter(d[w] for w in rx.findall(t))

def check_text(src, tgt, lang, max_chars=None, rules=RULES):
    out = []
    if not tgt.strip(): return ["empty"]
    if Counter(placeholders.find(src)) != Counter(placeholders.find(tgt)): out.append("placeholder")
    if numbers(placeholders.PH.sub(" ", src), "en") != numbers(placeholders.PH.sub(" ", tgt), lang): out.append("number")
    if any(has_word(n, src, 0) and not has_word(n, tgt, 0) for n in rules["keep_verbatim"]): out.append("name")
    if any(has_word(w, tgt) for w in rules["blocked"][lang]): out.append("blocked_word")
    # German 'Sie' at the start of a sentence can also mean 'she/they': only count it mid-sentence.
    body = re.sub(r"(^|[.!?]\s+)(Sie|Ihre?)\b", r"\1", tgt) if lang == "de" else tgt
    if lang == "vi": body = re.sub(r"\b(cô giáo|thầy cô|ông bà|cô bé|anh chị)\b", " ", norm(tgt).lower())
    formal = any(has_word(w, body, 0 if lang == "de" else re.I) for w in rules["formal_address"][lang])
    # French orders in the polite form end in -ez ("Regardez"), and German "Sie" opening a sentence that answers "you".
    if lang == "fr": formal |= any(w not in {"chez","assez","nez","rendez"} for w in re.findall(r"\b\w+ez\b", tgt.lower()))
    if lang == "de": formal |= bool(re.match(r"you\b", src, re.I) and re.match(r"Sie\b", tgt))
    if formal: out.append("formal")
    if max_chars and len(tgt) > max_chars: out.append("too_long")
    if norm(src).lower() == norm(tgt).lower(): out.append("untranslated")
    if re.search(r"(\b\w+\b)(\W+\1){3,}", tgt, re.I): out.append("repetition")
    return out
