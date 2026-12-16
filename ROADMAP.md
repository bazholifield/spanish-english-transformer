# Roadmap

**Goal:** a Spanish-to-English translator, built from scratch, that someone else can actually use, plus an honest linguist's account of what it gets right and where it fails.

**Now:** both directions are trained on commercially usable data (mix-v3): with beam search on the 1,800 test sentences, Spanish to English scores 28.7 BLEU / 52.2 chrF (run 5: 27.9 / 50.5; opus-mt: 42.3) and English to Spanish 27.4 / 52.9. The README leads with these two. Next: hosting a demo, and the linguist's evaluation. The Gradio demo (`space/`) is built and runs locally; it isn't hosted, because Hugging Face now charges for Gradio Spaces (Nov 2026).

## 1. A working training pipeline · Done
- Found and fixed the three original bugs: the end token was never trained, `<s>` was doubled, training diverged
- Config-driven training with live metrics in the Helm; Colab runs saved to Drive
- Multi-domain data (Tatoeba, TED, OpenSubtitles, Europarl) built by `build_mix.py`, with fixed per-register test sets
- Found and fixed an evaluation leak (test sentences' English in training), fixed in `mix-v2`
- Pre-LayerNorm, spike rollback and gradient/fp16 logging after run 3 collapsed in epoch 9

**Done when:** a run trains to completion without collapsing and is scored on fixed, leak-free test sets. Reached with run 4 (24.0 BLEU / 47.3 chrF on 1,800 sentences).

## 2. A model worth using · In progress · run 5 and beam: 27.9 BLEU
- Run 5: run 4's setup for 20 epochs: +2.6 BLEU, every register better *(done)*
- Fixed beam search: finished hypotheses set aside, length normalisation (α 1.0, tuned on validation); +1.3 BLEU over greedy, better on all four registers *(done)*
- One decoding module (`src/decode.py`) used by `translate.py`, `eval.py`, `main.py` and the Helm adapter; the encoder now runs once per sentence (3.5 times faster greedy) *(done)*
- Reference point: `Helsinki-NLP/opus-mt-es-en` scores 42.3 / 62.6 on the same 1,800 sentences, an upper bound since it was trained on the same OPUS corpora *(done)*
- Checkpoint averaging: `average_last: N` saves the mean of the last N epochs and scores it beside the best checkpoint *(built; measured on the mix-v3 Spanish-to-English run: the mean of epochs 12 to 16 scored 0.4 BLEU below epoch 16 alone, greedy, on all seven test sets, probably because the model was still improving)*
- Run 6: run 5's config with `average_last: 5`, to measure averaging *(no longer needed: the mix-v3 run measured it)*
- Optional, if Colab time allows: more data per register, back-translation, or a wider model

**Done when:** beam search scores at least as well as greedy on every register, and the README's results table shows the best run against runs 1 to 4 and opus-mt on the same sentences.

## 3. Commercial licence, both directions · Done · 28.7 and 27.4 BLEU
- `build_mix_v3.py`: a mix from sources that allow commercial use (Tatoeba, Europarl, GlobalVoices, Wikipedia translations, WikiMatrix, ParaCrawl), about 3.5M cleaned pairs, with a language check, a number check and a translation check from a learned bilingual word list *(done Dec 2026)*
- Checked by hand (`samples.md`) and with a multilingual sentence model: median similarity 0.91 to 0.96 per source *(done)*
- `direction: en-es` trains English to Spanish; `direction.txt` beside the checkpoint tells `translate.py`, `eval.py` and the Helm which way a model goes *(done; both directions smoke-trained end to end on mix-v3 with a tiny model, Dec 12)*
- Runs resume after a Colab disconnect: each epoch saves the full training state, and running again carries on from there *(done Dec 14; a run cut off twice ends with exactly the weights of an uninterrupted one)*
- Spanish to English on Colab (`configs/mix-v3-es-en.yaml`, 16 epochs, 12.4 hours on a T4): beam 5 on run 5's 1,800 test sentences gives 28.7 BLEU / 52.2 chrF against run 5's 27.9 / 50.5. Parliament 26.4 (run 5: 22.0), TED 26.1 (26.7), subtitles 26.4 (28.2), Tatoeba 44.6 (46.5): better on Europarl, slightly worse where run 5 had TED and OpenSubtitles training data. New test sets, greedy: Global Voices 32.8, web 33.6, Wikipedia 34.7. Validation BLEU was still rising at epoch 16 *(done Dec 15)*
- English to Spanish on Colab (`configs/mix-v3-en-es.yaml`, 16 epochs, about 12 hours of training plus a resume after a disconnect): beam 5 gives 27.4 BLEU / 52.9 chrF on the same 1,800 sentences (greedy 25.4 / 51.1), beam ahead of greedy on every register. Parliament 24.4, TED 25.8, subtitles 24.5, Tatoeba 42.4. New test sets, greedy: Global Voices 31.8, web 29.5, Wikipedia 34.1. Averaging the last five epochs again scored lower (28.9 against 29.3 on all seven sets, greedy), and validation BLEU was still rising at epoch 16 *(done Dec 16)*
- What to credit, and the open question of CC BY-SA and model weights: in the README's licence note *(done; the Hub model card is milestone 4)*

**Done when:** a commercially usable model in each direction scores within a few BLEU of run 5 on the legacy test sets (subtitles aside), and the README says what to credit.

## 4. Usable by anyone · In progress · demo built, waiting to upload
- `translate.py` loads any run folder (architecture and token ids come from the checkpoint) and translates a sentence, a file or stdin *(done for runs from October 2026 on)*
- A small Python API: `Translator("path").translate(["..."])`
- The model on the Hugging Face Hub with a model card: data, results per register, known failure modes, licence limits *(the Space's README is the card for now; the weights ship inside the Space)*
- A Gradio demo on Hugging Face Spaces: translate, colour tokens by model confidence, show opus-mt's translation beside it *(built Nov 2026 in `space/`: beam, greedy and opus-mt side by side, three random test sentences per register; tested in a replica of the Space's environment. Not hosted: Gradio Spaces need a paid plan since Nov 2026, so the options are paying, running the model in the browser (ONNX), or a free host. Confidence colouring later)*
- Optional: int8/ONNX export with CPU latency numbers, for an offline phone or desktop app

**Done when:** a stranger can translate in the browser without installing anything, and `python translate.py "Llegué tarde porque se me olvidó el despertador."` works from a fresh clone with the published model.

## 5. The linguist's evaluation · Later
- A challenge set of about 150 to 300 hand-written Spanish sentences, each targeting one phenomenon: dropped subjects (pro-drop), *su/sus* as his, her, their or your, *se* constructions (*se me olvidó*, *se venden casas*), *ser/estar*, subjunctive, *gustar*-type verbs, clitic doubling, *tú/usted* register, idioms, false friends (*actualmente, embarazada, éxito*)
- Per-phenomenon accuracy for runs 2 onward and opus-mt
- Error analysis of about 100 test-set outputs with a small MQM-style scheme (accuracy, fluency, terminology, register), with examples
- `REPORT.md`: data, the bugs and what they taught, the divergence story, results, error analysis, limits

**Done when:** the README links a report that both a linguist and an ML engineer would find credible, and every claimed failure mode has an example and a count behind it.

## 6. Engineering hygiene · Later
- Tests (CPU, seconds): tokenizer special ids, teacher-forcing shapes, greedy stops at `</s>`, rollback logic, `build_mix.py` leak filter
- GitHub Actions running the tests on every push
- `requirements.txt` pinned; README commands verified from a fresh clone
- Git: tag the runs (`run-2` … `run-5`), descriptive commit messages from here on. No history rewrite needed: the repo is small and has never held data, checkpoints or secrets

**Done when:** a fresh clone installs, runs the tests green in CI, and reproduces a training run from the README alone.

## Decisions
- **Licences:** code under MIT; runs 1 to 5's weights under CC BY-NC 4.0, because TED2020 is CC BY-NC-ND and OpenSubtitles is research-use. Models trained on mix-v3 drop both (their test sets stay, for comparison) and can be used commercially with attribution. The training data itself is never redistributed: the build scripts rebuild it from the original sources.
- **Test sets:** four fixed per-register sets of 500 sentences, the same for every model; Europarl's are run 1's original test sentences.
