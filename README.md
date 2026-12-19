# Spanish-English Neural Machine Translation

An encoder-decoder Transformer for Spanish to English and English to Spanish, built and trained from
scratch in PyTorch. I chose the pair because I speak both, so I can judge the output myself, not
only by BLEU.

Trained only on data that allows commercial use: **28.7 BLEU** Spanish to English and **27.4 BLEU**
English to Spanish, with beam search on 1,800 held-out sentences from four registers.

## Results

Beam search (width 5), BLEU:

| Register (test sentences) | **Spanish to English** | **English to Spanish** | Run 5, Spanish to English | opus-mt-es-en |
|---|---|---|---|---|
| Parliament: Europarl (482) | **26.4** | **24.4** | 22.0 | 36.1 |
| Spoken: TED talks (488) | **26.1** | **25.8** | 26.7 | 42.3 |
| Dialogue: OpenSubtitles (443) | **26.4** | **24.5** | 28.2 | 42.6 |
| Everyday: Tatoeba (387) | **44.6** | **42.4** | 46.5 | 58.8 |
| **All: BLEU / chrF** | **28.7 / 52.2** | **27.4 / 52.9** | 27.9 / 50.5 | 42.3 / 62.6 |

The two models in bold are trained on the commercial-licence mix described below (16 epochs each,
about 12.5 hours on a Colab T4). Run 5 is my best earlier model, trained on TED and OpenSubtitles
data that doesn't allow commercial use, which is why it's still ahead on those two registers. Beam
search beats greedy decoding on every register in both directions (greedy: 27.0 and 25.4 overall).
BLEU into Spanish runs a little lower than into English because Spanish has more word forms (gender,
verb endings) for an exact match to miss; chrF, which compares characters, puts the two directions
level.

The four test sets are fixed, 500 sentences each, minus 200 whose English had appeared in training.
opus-mt's 14-point lead is an upper bound: it was trained on the full OPUS collection these corpora
come from, so it has likely seen some test sentences. It isn't flawless either. For *Allison, sé mejor
que nadie…* it writes "Allison knows better than anyone", losing the first person that *sé* marks;
mine keeps it.

How the overall score got here, on the same 1,800 sentences (greedy):

| Run | Change | BLEU |
|---|---|---|
| 1 | Europarl only, end-of-sentence bug fixed | 6.7 |
| 2 | Europarl only, start-token and learning-rate fixes | 10.1 |
| 3 | multi-register mix of about 830k pairs | 23.8 |
| 4 | leak-free test sets, pre-LayerNorm, loss-spike rollback | 24.0 |
| 5 | 20 epochs | 26.6 |
| mix-v3 | commercial-licence data only, 16 epochs | **27.0** |

## What it gets right, and wrong

These examples come from run 5. The commercial-licence Spanish-to-English model handles the
subjunctive (*Ojalá hubiera estudiado más*, "I wish I had studied more"), but it is weaker on
everyday dialogue, where run 5 had subtitles to learn from: it turns *¿Me pasas la sal?* into "May I
go out for the salt" and *despertador* into "the wake up".

```
ES: Llegué tarde porque se me olvidó el despertador.
EN: I was late because I forgot the alarm.
```
The "accidental" *se me olvidó* comes out as a plain "I forgot", which is what training on everyday
dialogue was for (the Europarl-only model produced nonsense here).

```
ES: Cuando era pequeña, mi abuela me contaba historias cada noche.
EN: When I was little, my grandmother told me stories every night.
```
Spanish drops the subject of *era*. An earlier run filled it with the nearest noun ("When my
grandmother was little…"); this one recovers the first person from context.

```
ES:   A pesar de los esfuerzos realizados durante los últimos años para mejorar la situación
      económica de las regiones más vulnerables, los resultados han sido desiguales y aún queda
      mucho trabajo por hacer.
Beam: Despite the efforts of the last few years to improve the economic situation in the regions,
      the results have been much more vulnerable, and they have still been very vulnerable.
```
Long sentences are the clear weakness: the first clause is faithful, then the model loses the
thread and repeats itself.

English to Spanish (the commercial-licence model):

```
EN: I like dogs, but my sister loves cats.
ES: Me gustan los perros, pero a mi hermana le gustan los gatos.
```
The *gustar* construction is right twice over, including the doubled *a mi hermana le*; only "loves"
is softened (*le encantan* would keep it).

```
EN: She is tired, but she is a very good doctor.
ES: Ella está muy cansada, pero es un doctor muy bueno.
```
*Estar* for the state and *ser* for the profession, but the agreement fails: *ella* should give *una
doctora muy buena*. English gives no gender to "doctor", so the model falls back on the masculine.

```
EN: I was late because I forgot to set the alarm.
ES: Me olvidé porque me olvidé de alargar la alarma.
```
Short everyday sentences can still go badly wrong: "late" is lost, and "set" becomes *alargar*
("lengthen").

## How it's built

- **Model:** 6 encoder and 6 decoder layers, d_model 512, 8 heads, FFN 2048, pre-LayerNorm; 68.7M parameters. One
  SentencePiece BPE vocabulary (16k) shared by both languages.
- **Data:** about 830k pairs from four OPUS corpora, one per register: Tatoeba (everyday), TED2020
  (spoken), OpenSubtitles (dialogue), Europarl (parliament). Deduplicated across corpora, with test
  sentences excluded by both their Spanish and their English side (`build_mix.py`).
- **Training:** AdamW with a Noam warmup schedule, label smoothing 0.1, FP16 on a Colab T4, 20
  epochs (about 8.5 hours).
- **Decoding** (`src/decode.py`): batched greedy and beam search (width 5, length normalisation
  α = 1.0, both tuned on validation data). The encoder runs once per sentence.

The first working version scored about 1 BLEU because of bugs I found when retraining, each now
fixed and documented in the code:

- the end-of-sentence token was mapped to padding, so the model never learned to stop
- the decoder input started with two `<s>` tokens, so it never learned to start
- the learning-rate peak was too high for FP16 once there was enough data, and the loss went to NaN
- some test sentences leaked into training through Tatoeba's alternative translations
- post-LayerNorm training collapsed mid-run; pre-LayerNorm and an automatic rollback fixed it

## Commercial-licence data, both directions (mix-v3)

Runs 1 to 5 learned from TED2020 and OpenSubtitles, which don't allow commercial use.
`build_mix_v3.py` builds a mix from sources that do. `direction: en-es` in a config trains English to
Spanish on the same data, and the direction is saved in `direction.txt` beside the checkpoint, so
`translate.py`, `eval.py` and the Helm's Sea trials read it.

| Source | Register | Licence | Pairs after cleaning |
|---|---|---|---|
| tatoeba | everyday sentences, with alternative translations | CC BY 2.0 FR | 225,219 |
| europarl | parliament | free (statmt.org) | 596,741 |
| globalvoices | citizen journalism and blogs | CC BY 3.0 | 273,187 |
| wiki | Wikipedia articles translated by editors | CC BY-SA 4.0 | 650,032 |
| wikimatrix | Wikipedia sentences mined with LASER | CC BY-SA 4.0 | 1,364,565 |
| web | ParaCrawl web pages | CC0 | 369,604 |

Cleaning (details and counts in `data/data/mix-v3/manifest.json`): markup, URLs and mojibake;
untranslated copies; a language check with function words; matching numbers on both sides; whole
sentences only from mined sources; and a translation check with a bilingual word list learned from
the human-translated sources. Mined pairs need half their content words matched. Human translations
are often free ("¡Menuda patraña!" and "What utter humbug!" share no word), so only long ones with
almost no overlap (misalignments) are removed there. Pairs are deduplicated across sources, and every
test sentence is removed from training by both sides.

A spot check with a multilingual sentence model (400 random pairs per pool) gives a median
similarity of 0.91 to 0.96, with at most 1.2% under 0.5, mostly idioms translated by meaning
("Cada oveja con su pareja" and "Birds of a feather flock together"). Known limit: ParaCrawl has a
little adult spam (under 0.2% of its lines).

`configs/mix-v3-es-en.yaml` and `configs/mix-v3-en-es.yaml` train run 5's model on about 1.05M of
these pairs, 16 epochs, and score the four test sets above plus 500 new pairs each from globalvoices,
wiki and web. On those three new sets (greedy), Spanish to English scores 32.8, 34.7 and 33.6, and
English to Spanish 31.8, 34.1 and 29.5. Averaging the last five epochs' weights scored slightly lower
than the last epoch alone in both directions, as validation BLEU was still rising at epoch 16.

## Running it

```bash
pip install -r requirements.txt
python build_mix.py --out data/data/mix-v2          # after downloading the OPUS corpora (URLs inside)
python main.py --config configs/mix-v2.yaml         # trains, then scores the four test sets
python build_mix_v3.py                              # the commercial-licence mix (sources listed inside)
python main.py --config configs/mix-v3-en-es.yaml   # English to Spanish on it
python -m pytest -q tests                           # resuming, the mix-v3 filters, and its data once built
python translate.py --model <run>/model "Llegué tarde porque se me olvidó el despertador."
python eval.py --model <run>/model --clean           # the 1,800 sentences above, greedy and beam
```

After every epoch the full training state is saved to `<output_dir>/resume`. If a run is cut off, run the
same command again and it carries on from the last finished epoch, as if it had never stopped. To train again from the beginning, delete that folder. The two files in it (2.3 GB each) are only
needed until the run is done.

Training needs a GPU (I use Colab); translating and scoring run on a CPU. `average_last: 5` in a
config also saves the average of the last five epochs' weights. `space/` builds a Gradio demo
(`python space/build.py --model <run>/model`, then `python space/build/app.py` to run it locally).

**Licence:** the code is MIT ([LICENSE](LICENSE)). Runs 1 to 5 were trained on TED2020 (CC BY-NC-ND)
and OpenSubtitles (research use), so their weights are for non-commercial use. Models trained on
mix-v3 can be used commercially, crediting Tatoeba, GlobalVoices and Wikipedia. Whether weights
trained on CC BY-SA text must themselves be CC BY-SA is not settled, so get advice before selling
the weights themselves. Next steps, including a challenge set of Spanish phenomena (pro-drop, *se*
constructions, *ser/estar*, false friends), are in [ROADMAP.md](ROADMAP.md).
