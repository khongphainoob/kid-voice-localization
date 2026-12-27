# Kid voice-line localization

Translates a children's game character's lines from English into Vietnamese, French, German and Spanish, speaks them, and decides for each line: **pass**, or **review** with the reason. Everything runs offline on one laptop (NVIDIA T1200, 4 GB).

The question behind it: *how do you ship a line in a language nobody on the team reads?*

```
English line -> translate -> text checks -> meaning check -> text-to-speech -> audio checks -> PASS / REVIEW
```

- **Text checks** (rules): placeholders, numbers, character name, blocked words, polite form used with a child, length.
- **Meaning check** (models): multilingual entailment in both directions, sentence similarity and number match, combined by a small logistic regression.
- **Audio checks**: silence, clipping, speaking speed, and a speech-recognition round trip.
- **Policy**: a safety line ("Never touch a hot stove") always goes to a person, whatever the checks say.

The character (Miro, a raccoon) and all 65 lines are invented for this project.

## Main results

**1. Similarity scores miss lost negations.** 1,000 test pairs from Tatoeba (human translations), half with one injected error. Thresholds were set on separate pairs at a 5% false-alarm budget.

| Check | False alarms | Errors caught | Lost or added "not" | Wrong number | Opposite word | Missing sentence |
|---|---|---|---|---|---|---|
| Back-translation + chrF | 4.8% | 28.8% | 6% | 4% | 13% | 21% |
| Sentence similarity (LaBSE) | 4.6% | 57.0% | 37% | 31% | 22% | 95% |
| Two-way entailment (mDeBERTa) | 4.6% | 91.2% | 98% | 92% | 89% | 87% |
| **Used here: entailment + similarity + numbers** | **4.8%** | **95.8%** | **98%** | **97%** | **89%** | **95%** |

Asking Gemma 3 4B "is this translation correct?" caught 50% on a 200-pair subset, where the combined check caught 96%.

**2. Real errors are much harder than injected ones.** On 25 new lines × 4 languages, written after the rules were frozen:

| Translator | Lines needing a fix | Of those, caught by the checks | Good lines flagged | Bad lines among those passed |
|---|---|---|---|---|
| NLLB-600M | 49 / 100 | 32 | 4 / 51 | 17 / 64 |
| Gemma 3 4B, final prompt | 17 / 100 | 7 | 7 / 83 | 10 / 86 (12%, 95% CI 6–20%) |

What slips through is subtle: wrong gender in German, "the animal on the right" for "the right animal", "confetti" for "candy". Two of the ten slipped Gemma lines were safety lines, which is why a person signs those off. The checks reduce review work; they do not replace a native speaker.

**3. Giving the translator a persona broke it.** The first prompt said the lines were spoken by Miro, and Gemma started playing Miro: "Don't put your fingers near the socket" became small talk about bananas. Marking the line as text to translate and adding two examples fixed it. The checks flagged all 15 of those off-script outputs.

**4. NLLB and M2M100 drop short opening sentences.** "Hi {child_name}! I'm Miro." lost its greeting. Lines keeping every placeholder, out of 36:

| | Left as `{x}` | Tag (`X0X`) | Real name and number | Real name and number, sentence by sentence |
|---|---|---|---|---|
| NLLB-600M | 1 | 23 | 27 | **36** |
| M2M100-418M | 5 | 26 | 34 | **36** |

## Translation quality and speed

chrF++ against human references, averaged over the four languages (100 sentences each per set). Latency is one line at a time.

| Model | FLORES (news) | Tatoeba (short, spoken) | GPU p50 / p95 | CPU p50 / p95 |
|---|---|---|---|---|
| NLLB-600M | 59.1 | 64.5 | 0.23 / 0.33 s | 0.43 / 0.63 s |
| Gemma 3 4B (plain prompt, partly on CPU: it does not fit in 4 GB) | 58.5 | 63.7 | 1.50 / 1.95 s | – |
| M2M100-418M | 54.8 | 57.1 | 0.20 / 0.29 s | 0.33 / 0.52 s |

NLLB and Gemma are tied (difference −0.5 on FLORES and −0.3 on Tatoeba, both intervals include 0); both beat M2M100. NLLB may have seen Tatoeba in training, so FLORES is the safer comparison.

## Speech

40 human-written sentences per language. CER is the character error rate after Whisper-small transcribes the clip, so it includes Whisper's own mistakes.

| Language | Piper p50 / p95 | Piper CER | MMS-TTS p50 / p95 | MMS-TTS CER |
|---|---|---|---|---|
| Vietnamese | 0.11 / 0.20 s | 11.5% | 1.19 / 2.12 s | 11.3% |
| French | 0.12 / 0.23 s | 2.3% | 0.83 / 1.59 s | 7.1% |
| German | 0.12 / 0.22 s | 3.2% | 1.33 / 2.13 s | 4.3% |
| Spanish | 0.14 / 0.21 s | 1.7% | 0.90 / 2.08 s | 2.1% |

Each test clip was also broken in four ways (wrong line, cut at 60%, silent, clipped). The checks caught **319 of 320** broken Piper clips and flagged 5 of 80 good ones.

## Latency of the checks

| Step | p50 | p95 |
|---|---|---|
| Text rules | under 1 ms | |
| Sentence similarity | 34 ms | 65 ms |
| Two-way entailment | 313 ms | 378 ms |
| Audio checks with Whisper-small | 1.33 s | 2.13 s |

This is fast enough for preparing lines in advance, which is the intended use. A live chatbot would need a faster speech check or none.

## Is training data needed?

No model is trained. The only fitting is a logistic regression with three inputs, on 1,000 labelled dev pairs built by script. To go further, the most useful data would be real translation errors corrected by native speakers.

## Limits

- Errors in the 1,000-pair test are injected by rules on the English side. Result 2 shows how much that flatters the checks.
- The judgements in `eval/line_labels.json` were drafted by an AI assistant before looking at the automatic decisions. **Native speakers have not reviewed them yet.**
- The Gemma prompt was rewritten after its first outputs on the 25 lines had been seen. The checks were not changed.
- Polite Spanish orders ("Mantenga") are not detected.
- The voices are adult voices, and nobody has rated how natural they sound.
- **Licences:** NLLB and MMS-TTS are non-commercial. M2M100 is MIT. Gemma has its own terms, and Piper and each of its voices have separate licences to check before any product use.

## Run it

```bash
uv venv --python 3.11 .venv
uv pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
ollama pull gemma3:4b
python data/make_lines.py            # the character lines
python -m pytest -q                  # unit tests
python run.py gemma3-4b+kid test     # translate, check, speak
python eval/demo_page.py gemma3-4b+kid   # results/demo.html, with a play button per line
```

Piper voices go in `models/piper/` (names in `src/voiceloc/audio.py`). For NLLB and M2M100, convert the Hugging Face models with `ct2-transformers-converter` into `models/<name>/`; that step needs torch 2.6 or newer. The benchmarks are the scripts in `eval/`; `data/build_pairs.py` rebuilds the labelled pairs from the Tatoeba and FLORES downloads.

Data: [Tatoeba](https://tatoeba.org) (CC BY 2.0), [FLORES-200](https://github.com/facebookresearch/flores) (CC BY-SA 4.0).
