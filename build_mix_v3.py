"""Build mix-v3: a Spanish-English mix whose every source allows commercial use, for training in
either direction (configs/mix-v3-es-en.yaml and configs/mix-v3-en-es.yaml), plus fixed eval sets.

    python build_mix_v3.py                   # writes data/data/mix-v3/ (an hour or two, about 4 GB of RAM)

Sources (downloaded into data/data/opus/ beforehand; URLs in SOURCES):
  tatoeba       everyday sentences, human-translated            CC BY 2.0 FR
  europarl      European Parliament proceedings                  free (statmt.org: no known restrictions)
  globalvoices  citizen journalism and blogs, human-translated   CC BY 3.0
  wiki          Wikipedia articles translated with Wikimedia's Content Translation tool   CC BY-SA 4.0
  wikimatrix    Wikipedia sentences mined with LASER (margin 1.06 or more)                 CC BY-SA 4.0
  web           ParaCrawl v9 web pages, the first 1.2M pairs (the file isn't sorted)       CC0

TED2020 (CC BY-NC-ND) and OpenSubtitles (research use) are not trained on, so a model trained on this
mix can be used commercially, with attribution for the CC BY sources. Their mix-v2 eval sets are kept,
so runs on this mix are scored on the same 1,800 sentences as runs 1 to 5, plus three new sets.

Cleaning, in order (counts per reason go to manifest.json):
  1. build_mix.py's filters: markup stripped, non-empty, not identical, length ratio, letters;
     GlobalVoices' " · Global Voices" headline tag removed
  2. junk: URLs, wiki markup and citation marks, mojibake, untranslated copies (same words both sides)
  3. language: the Spanish side has to look Spanish and the English side English (function words;
     words both languages use, like "no" and "he", count for either side)
  4. numbers: the digits on both sides must match (1.000 and 1,000 count as the same)
  5. mined sources (wiki, wikimatrix, web) only: full sentences of 4 words or more
  6. translation check: a bilingual word list is learned from the human-translated sources
     (tatoeba, europarl, globalvoices); a pair is kept when enough of each side's content words have
     a translation on the other side. Mined pairs need 0.5. Human translations are often free, so only
     long ones under 0.1 go (misalignments), and Tatoeba is exempt.
  7. dedupe within and across sources, by the Spanish and by the English side. Tatoeba keeps its
     alternative translations of one sentence (tú and usted, synonyms), which an en-es model needs.
  8. every eval sentence removed from every pool, by both sides

Output (data/data/mix-v3/):
  pools/<domain>.es|.en   training pairs, shuffled; a run takes the first max_pairs of each
  eval/<domain>.es|.en    europarl, ted, subtitles, tatoeba (copied from mix-v2) and globalvoices,
                          wiki, web (500 new held-out pairs each, from the best-scoring pairs)
  manifest.json           sources, licences, filters, counts, thresholds
  samples.md              random pairs from each pool and from what the translation check removed,
                          for a human spot check
"""
import argparse
import gzip
import io
import json
import random
import re
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path

from build_mix import clean, keep, norm

SOURCES = {
    "tatoeba": {"zip": "Tatoeba.zip", "files": ("Tatoeba.en-es.es", "Tatoeba.en-es.en"),
                "url": "https://object.pouta.csc.fi/OPUS-Tatoeba/v2026-07-08/moses/en-es.txt.zip",
                "license": "CC BY 2.0 FR", "kind": "human", "variants": True},
    "europarl": {"raw": ("europarl-v7.es-en.es", "europarl-v7.es-en.en"),
                 "url": "https://www.statmt.org/europarl/", "license": "free (statmt.org)", "kind": "human"},
    "globalvoices": {"zip": "GlobalVoices.zip", "files": ("GlobalVoices.en-es.es", "GlobalVoices.en-es.en"),
                     "url": "https://object.pouta.csc.fi/OPUS-GlobalVoices/v2018q4/moses/en-es.txt.zip",
                     "license": "CC BY 3.0 (globalvoices.org)", "kind": "human"},   # see TAIL_TAG
    "wiki": {"zip": "wikimedia.zip", "files": ("wikimedia.en-es.es", "wikimedia.en-es.en"),
             "url": "https://object.pouta.csc.fi/OPUS-wikimedia/v20230407/moses/en-es.txt.zip",
             "license": "CC BY-SA 4.0", "kind": "mined"},
    "wikimatrix": {"tsv": "wikimatrix/WikiMatrix.en-es.top104.tsv.gz", "min_margin": 1.06,
                   "url": "https://dl.fbaipublicfiles.com/laser/WikiMatrix/v1/WikiMatrix.en-es.tsv.gz",
                   "license": "CC BY-SA 4.0", "kind": "mined"},
    "web": {"gz": ("paracrawl-v9-sample/ParaCrawl.sample.es.gz", "paracrawl-v9-sample/ParaCrawl.sample.en.gz"),
            "url": "https://object.pouta.csc.fi/OPUS-ParaCrawl/v9/moses/en-es.txt.zip",
            "license": "CC0", "kind": "mined"},
}
# Earlier sources win when a sentence appears in several (human translations before mined ones).
PRIORITY = ["tatoeba", "europarl", "globalvoices", "wiki", "wikimatrix", "web"]
NEW_EVAL = ["globalvoices", "wiki", "web"]          # 500 held-out pairs each
LEGACY_EVAL = ["europarl", "ted", "subtitles", "tatoeba"]   # copied from mix-v2, never trained on

# ---- 2. junk ------------------------------------------------------------------------------------
JUNK = re.compile(r"https?://|www\.|\S+@\S+\.\w|\[\d+\]|\[citation|\||\{\{|\}\}|==|_{3,}|\.{4,}|\bREDIRECT\b"
                  r"|\bRetrieved\b|Consultado el|\bISBN\b|Ã.|â€|�")
WORD = re.compile(r"\w+", re.UNICODE)
# GlobalVoices headlines end in " · Global Voices" on the English side only (13,000 pairs); left in, a
# model learns to add the site's name to Spanish headlines. The 8 "· Delete" / "· Borrar" are page chrome.
TAIL_TAG = re.compile(r"\s*·\s*(?:Global Voices|Delete|Borrar)\s*$")

# ---- 3. language: frequent function words that the other language doesn't share ------------------
ES_WORDS = set("""de la que el en y los se del las un por con una su para es al lo como más pero sus le ya
este porque esta entre cuando muy sobre también hasta hay donde quien desde todo nos durante todos uno
les ni contra otros ese eso ante ellos esto antes algunos qué unos yo otro otras otra él tanto esa estos
mucho quienes nada muchos cual poco ella estar estas algunas algo nosotros mi mis tú te ti tu tus ellas
vosotros os está están estás estoy estaba era fue han ha había ser soy eres tiene tengo tienes puede
puedo hace así cómo dónde cuándo porqué aquí ahora siempre nunca bien sí voy va vas vamos quiero""".split())
# Words are split at apostrophes, so "didn't" arrives as "didn" and "t".
EN_WORDS = set("""the of and to in is that it for was on with as be at by this had not are but from or have an
they which you were her she there would their we him his been when who will more if out so said what up
its about into than them can only other some could these may then do does any my now such like our over
even most made after also did many before must through back where much your way well down should because
each just those how why too very make still own see get here both being under never same another know
while might us off since against go came right take i am didn doesn isn wasn aren weren haven hasn
couldn wouldn shouldn""".split())
# Words both languages use ("No voy a ir" and "No problem"; "He decidido" and "He is"; Spanish "has" and
# "son"): they count for either side and never against it. Before this list, "He didn't reveal his
# secret" failed as English and 5,600 good Tatoeba pairs were dropped.
SHARED = {"a", "no", "he", "has", "son", "sin", "me", "don"}


def tokens(s: str) -> list[str]:
    return WORD.findall(s.lower())


def looks_like(s: str, own: set, other: set) -> bool:
    toks = tokens(s)
    hits, wrong = sum(t in own or t in SHARED for t in toks), sum(t in other for t in toks)
    if len(toks) >= 5 and hits == 0:   # a sentence of five words or more always has a function word
        return False
    return hits >= wrong


# ---- 4. numbers -----------------------------------------------------------------------------------
def digits(s: str) -> Counter:
    return Counter(re.findall(r"\d+", re.sub(r"(?<=\d)[.,  ](?=\d)", "", s)))


def untranslated(es: str, en: str) -> bool:
    a, b = set(tokens(es)), set(tokens(en))
    return len(a | b) >= 4 and len(a & b) / len(a | b) > 0.6


SENTENCE_END = re.compile(r"[.!?…»\"”')]$")


def reject_reason(es: str, en: str, kind: str, max_chars: int) -> str | None:
    """Why a pair is dropped, or None to keep it (steps 1 to 5)."""
    if not keep(es, en, max_chars):
        return "basic"
    if JUNK.search(es) or JUNK.search(en):
        return "junk"
    if untranslated(es, en):
        return "untranslated"
    if not looks_like(es, ES_WORDS, EN_WORDS) or not looks_like(en, EN_WORDS, ES_WORDS):
        return "language"
    if digits(es) != digits(en):
        return "numbers"
    if kind == "mined":
        if len(es.split()) < 4 or len(en.split()) < 4:
            return "fragment"
        if not (es[0].isupper() or es[0] in "¿¡«\"“") or not SENTENCE_END.search(es) or not SENTENCE_END.search(en):
            return "fragment"
    return None


# ---- 6. the translation check -------------------------------------------------------------------
def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def content(s: str, stop: set) -> list[str]:
    return [t for t in dict.fromkeys(tokens(s)) if len(t) > 2 and t not in stop and t not in SHARED and not t.isdigit()]


class Lexicon:
    """A bilingual word list from sentence co-occurrence (Dice coefficient), the cheap core of tools
    like Bicleaner: word e translates word s when they turn up in the same sentence pairs far more
    often than chance. Identical strings (names) and shared 5-letter beginnings ("nation" and
    "nación" after accents are removed) also count as translations."""

    def __init__(self, pairs, min_count=3, min_dice=0.08, max_words=10):
        import numpy as np
        from array import array

        sents = [(content(es, ES_WORDS)[:max_words], content(en, EN_WORDS)[:max_words]) for es, en in pairs]
        ces = Counter(w for a, _ in sents for w in a)
        cen = Counter(w for _, b in sents for w in b)
        es_ids = {w: i for i, w in enumerate(w for w, n in ces.items() if n >= min_count)}
        en_ids = {w: i for i, w in enumerate(w for w, n in cen.items() if n >= min_count)}
        # Every co-occurring (Spanish id, English id) as one int64; a Counter of tens of millions of
        # pairs would need gigabytes, a numpy sort of the same keys a few hundred megabytes.
        keys = array("q")
        for a, b in sents:
            ia = [es_ids[w] for w in a if w in es_ids]
            ib = [en_ids[w] for w in b if w in en_ids]
            keys.extend(x * 1_000_000 + y for x in ia for y in ib)
        uniq, counts = np.unique(np.frombuffer(keys, dtype=np.int64), return_counts=True)
        del keys
        es_words, en_words = list(es_ids), list(en_ids)
        es_n = np.array([ces[w] for w in es_words])
        en_n = np.array([cen[w] for w in en_words])
        x, y = uniq // 1_000_000, uniq % 1_000_000
        dice = 2 * counts / (es_n[x] + en_n[y])
        good = (counts >= min_count) & (dice >= min_dice)
        self.es2en: dict[str, set] = {}
        self.en2es: dict[str, set] = {}
        for i, j in zip(x[good].tolist(), y[good].tolist()):
            self.es2en.setdefault(es_words[i], set()).add(en_words[j])
            self.en2es.setdefault(en_words[j], set()).add(es_words[i])
        self.size = int(good.sum())

    @staticmethod
    def _covered(words, other_words, table) -> float:
        if not words:
            return 1.0
        other = set(other_words)
        other_stems = {strip_accents(w)[:5] for w in other_words if len(w) >= 5}
        hit = 0
        for w in words:
            if w in other or (table.get(w, set()) & other) or (len(w) >= 5 and strip_accents(w)[:5] in other_stems):
                hit += 1
        return hit / len(words)

    def score(self, es: str, en: str) -> float:
        """The lower of the two coverages: the share of Spanish content words with a translation in
        the English, and the other way round."""
        a, b = content(es, ES_WORDS), content(en, EN_WORDS)
        return min(self._covered(a, b, self.es2en), self._covered(b, a, self.en2es))


# ---- reading ------------------------------------------------------------------------------------
def read_pairs(name: str, opus: Path, raw: Path, europarl_lines: int):
    src = SOURCES[name]
    if "raw" in src:
        handles = [open(raw / f, encoding="utf-8", errors="replace") for f in src["raw"]]
        for i, (es, en) in enumerate(zip(*handles)):
            if i >= europarl_lines:
                break
            yield clean(es), clean(en)
    elif "zip" in src:
        z = zipfile.ZipFile(opus / src["zip"])
        handles = [io.TextIOWrapper(z.open(f), encoding="utf-8", errors="replace") for f in src["files"]]
        for es, en in zip(*handles):
            yield TAIL_TAG.sub("", clean(es)), TAIL_TAG.sub("", clean(en))
    elif "gz" in src:
        handles = [gzip.open(opus / f, "rt", encoding="utf-8", errors="replace") for f in src["gz"]]
        for es, en in zip(*handles):
            yield clean(es), clean(en)
    else:  # WikiMatrix: margin score, English, Spanish; sorted from the best score down
        with gzip.open(opus / src["tsv"], "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 3 or float(parts[0]) < src["min_margin"]:
                    continue
                yield clean(parts[2]), clean(parts[1])


def write(out: Path, split: str, name: str, pairs) -> None:
    with open(out / split / f"{name}.es", "w", encoding="utf-8") as f_es, \
         open(out / split / f"{name}.en", "w", encoding="utf-8") as f_en:
        for es, en in pairs:
            f_es.write(es + "\n")
            f_en.write(en + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/data/mix-v3")
    ap.add_argument("--opus-dir", default="data/data/opus")
    ap.add_argument("--raw-dir", default="data/data/raw")
    ap.add_argument("--legacy-eval", default="data/data/mix-v2/eval", help="mix-v2's four fixed eval sets")
    ap.add_argument("--europarl-lines", type=int, default=900000)
    ap.add_argument("--eval-size", type=int, default=500)
    ap.add_argument("--max-chars", type=int, default=200)
    ap.add_argument("--min-coverage", type=float, default=0.5, help="translation check threshold, mined sources")
    ap.add_argument("--min-coverage-human", type=float, default=0.1,
                    help="the same for europarl and globalvoices, applied only to pairs with 3 or more content words a side")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out, rng = Path(args.out), random.Random(args.seed)
    opus, raw = Path(args.opus_dir), Path(args.raw_dir)
    for split in ("pools", "eval"):
        (out / split).mkdir(parents=True, exist_ok=True)

    # Steps 1 to 5, and exact-pair dedupe within each source.
    pools, stats = {}, {}
    for name in PRIORITY:
        seen, kept, reasons, read = set(), [], Counter(), 0
        for es, en in read_pairs(name, opus, raw, args.europarl_lines):
            read += 1
            why = reject_reason(es, en, SOURCES[name]["kind"], args.max_chars)
            if why:
                reasons[why] += 1
            elif (es, en) in seen:
                reasons["duplicate"] += 1
            else:
                seen.add((es, en))
                kept.append((es, en))
        rng.shuffle(kept)
        pools[name] = kept
        stats[name] = {"read": read, "rejected": dict(reasons.most_common()), "after_filters": len(kept)}
        print(f"{name}: {read:,} read, {len(kept):,} pass steps 1-5  {dict(reasons.most_common())}", flush=True)

    # Step 6: learn the word list from the human-translated sources, then score everything.
    lex = Lexicon(pair for name in ("tatoeba", "europarl", "globalvoices") for pair in pools[name])
    print(f"lexicon: {lex.size:,} word pairs", flush=True)
    removed = {}
    def fails(name, s, es, en):
        if name == "tatoeba":
            # Short, checked by hand: a two-word line can fail coverage by missing one rare word. Its
            # numbers, language and junk checks still apply.
            return False
        if SOURCES[name]["kind"] == "mined":
            return s < args.min_coverage
        # Human translations are often free ("¡Menuda patraña!" and "What utter humbug!" share no word
        # the list knows), so only long pairs with next to no overlap go: those are misalignments. At
        # 0.5, as for mined text, 180,000 mostly good Europarl and GlobalVoices pairs were removed.
        return s < args.min_coverage_human and min(len(content(es, ES_WORDS)), len(content(en, EN_WORDS))) >= 3

    for name in PRIORITY:
        scored = [(lex.score(es, en), es, en) for es, en in pools[name]]
        pools[name] = [(s, es, en) for s, es, en in scored if not fails(name, s, es, en)]
        removed[name] = [(s, es, en) for s, es, en in scored if fails(name, s, es, en)]
        stats[name]["translation_check_removed"] = len(removed[name])
        print(f"{name}: translation check removed {len(removed[name]):,}", flush=True)

    # Fixed eval sets: the legacy four, plus 500 of the best new pairs (6 to 40 words, high coverage).
    evals = {}
    legacy = Path(args.legacy_eval)
    for name in LEGACY_EVAL:
        es = (legacy / f"{name}.es").read_text(encoding="utf-8").splitlines()
        en = (legacy / f"{name}.en").read_text(encoding="utf-8").splitlines()
        evals[name] = list(zip(es, en))
    for name in NEW_EVAL:
        ok = [i for i, (s, es, en) in enumerate(pools[name])
              if s >= 0.8 and 6 <= len(es.split()) <= 40 and 6 <= len(en.split()) <= 40]
        pick = set(ok[:args.eval_size])   # the pool is already shuffled
        evals[name] = [(es, en) for i, (s, es, en) in enumerate(pools[name]) if i in pick]
        pools[name] = [p for i, p in enumerate(pools[name]) if i not in pick]
    held_es = {norm(es) for pairs in evals.values() for es, _ in pairs}
    held_en = {norm(en) for pairs in evals.values() for _, en in pairs}

    # Step 7 and 8: cross-source dedupe by both sides, eval sentences removed everywhere.
    taken_es, taken_en = set(), set()
    for name in PRIORITY:
        pool, dup, ev = [], 0, 0
        # A source with "variants" is checked against earlier sources only, and within itself by the
        # whole pair, so "I'm hungry." keeps both "Tengo hambre." and "Estoy hambriento.".
        variants = SOURCES[name].get("variants", False)
        own_es, own_en, own_pairs = set(), set(), set()
        for s, es, en in pools[name]:
            k_es, k_en = norm(es), norm(en)
            if k_es in held_es or k_en in held_en:
                ev += 1
                continue
            if k_es in taken_es or k_en in taken_en or (k_es, k_en) in own_pairs:
                dup += 1
                continue
            if variants:
                own_pairs.add((k_es, k_en))
            (own_es if variants else taken_es).add(k_es)
            (own_en if variants else taken_en).add(k_en)
            pool.append((es, en))
        taken_es |= own_es
        taken_en |= own_en
        pools[name] = pool
        stats[name].update(duplicates_across=dup, removed_as_eval=ev, pool=len(pool),
                           eval=len(evals.get(name, [])) if name in NEW_EVAL else 0)
        write(out, "pools", name, pool)
        print(f"{name}: pool {len(pool):,}", flush=True)
    for name, pairs in evals.items():
        write(out, "eval", name, pairs)

    # A human spot check: random kept pairs, and random pairs the translation check removed.
    lines = ["# mix-v3 samples\n", "Random pairs from each pool, then pairs the translation check removed.\n"]
    for name in PRIORITY:
        lines.append(f"\n## {name}: kept\n")
        lines += [f"- ES: {es}\n  EN: {en}\n" for es, en in rng.sample(pools[name], min(15, len(pools[name])))]
        if removed[name]:
            lines.append(f"\n## {name}: removed by the translation check\n")
            lines += [f"- ({s:.2f}) ES: {es}\n  EN: {en}\n"
                      for s, es, en in rng.sample(removed[name], min(8, len(removed[name])))]
    (out / "samples.md").write_text("".join(lines), encoding="utf-8")

    manifest = {
        "built_by": "build_mix_v3.py", "seed": args.seed, "max_chars": args.max_chars,
        "europarl_lines": args.europarl_lines, "min_coverage": args.min_coverage,
        "min_coverage_human": args.min_coverage_human, "lexicon_pairs": lex.size,
        "commercial_use": "yes: every training source allows it (CC0, CC BY, CC BY-SA, Europarl's terms); "
                          "credit the CC BY and CC BY-SA sources in the model card",
        "eval_sets": {"legacy (from mix-v2, not trained on)": LEGACY_EVAL, "new": NEW_EVAL},
        "sources": {n: {"url": SOURCES[n]["url"], "license": SOURCES[n]["license"], **stats[n]} for n in PRIORITY},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"\nWrote {out}/pools, {out}/eval, manifest.json and samples.md")


if __name__ == "__main__":
    main()
