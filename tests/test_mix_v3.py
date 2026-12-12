"""Checks on build_mix_v3.py: the filters on hand-made pairs (fast, no data needed), and, once
data/data/mix-v3 exists, that its eval sets never leak into training and its sources are all
commercially usable. Run from the project folder: venv/bin/python -m pytest -q tests"""
import json
import random
from pathlib import Path

import pytest

from build_mix import norm
from build_mix_v3 import LEGACY_EVAL, TAIL_TAG, Lexicon, digits, reject_reason

MIX = Path("data/data/mix-v3")


@pytest.mark.parametrize("es,en,why", [
    ("Visite https://ejemplo.com para más información.", "Visit https://example.com for more information.", "junk"),
    ("El informe tiene 12 páginas.", "The report has 21 pages.", "numbers"),
    ("Hippach Restaurants Hotel Tirol", "Hippach Restaurants Hotel Tirol", "basic"),
    ("This is the English sentence again here.", "This is the English sentence again here, really.", "untranslated"),
    ("The cat is on the table in the kitchen.", "El gato está en la mesa de la cocina.", "language"),
])
def test_bad_pairs_are_rejected_for_the_right_reason(es, en, why):
    assert reject_reason(es, en, "mined", 200) == why


def test_good_pairs_pass():
    assert reject_reason("Llegué tarde porque se me olvidó el despertador.", "I was late because I forgot the alarm.", "mined", 200) is None
    assert reject_reason("Hola.", "Hello.", "human", 200) is None          # short lines are fine from human sources
    assert reject_reason("Hola amigos", "Hello friends", "mined", 200) == "fragment"   # but not from mined ones


@pytest.mark.parametrize("es,en", [
    ("Él no reveló su secreto.", "He didn't reveal his secret."),          # "his", "didn"
    ("No voy a ir a Boston contigo.", "I'm not going to go to Boston with you."),   # "no", "a"
    ("He decidido no estudiar francés.", "I decided not to study French."),  # Spanish "he"
    ("No hay problema.", "No problem."),                                     # English "no"
    ("¿Has visto a mi hijo?", "Have you seen my son?"),                      # Spanish "has", English "son"
])
def test_words_both_languages_use_count_for_either_side(es, en):
    """Each of these was dropped as the wrong language before the SHARED list (5,600 Tatoeba pairs)."""
    assert reject_reason(es, en, "human", 200) is None


def test_wrong_language_is_still_caught():
    assert reject_reason("La casa es grande y bonita.", "La casa es grande y bonita, de verdad que sí.", "human", 200) == "language"
    assert reject_reason("Ele não revelou seu segredo ontem.", "He didn't reveal his secret yesterday.", "human", 200) == "language"


def test_global_voices_headline_tag_is_removed():
    assert TAIL_TAG.sub("", "Lebanon: Condoleezza Rice's Surprise Visit · Global Voices") == "Lebanon: Condoleezza Rice's Surprise Visit"
    assert TAIL_TAG.sub("", "Global Voices can help explain Catalonia.") == "Global Voices can help explain Catalonia."


def test_number_formats_count_as_the_same_number():
    assert digits("Cuesta 1.000,50 euros") == digits("It costs 1,000.50 euros")
    assert digits("a las 10:30") == digits("at 10:30")


def test_lexicon_scores_translations_above_unrelated_pairs():
    pairs = [("El perro come carne roja.", "The dog eats red meat."), ("La casa es muy grande.", "The house is very big."),
             ("Mi hermana vive en Madrid.", "My sister lives in Madrid."), ("El perro duerme en la casa.", "The dog sleeps in the house."),
             ("Mi hermana come mucho.", "My sister eats a lot."), ("La carne está fría.", "The meat is cold.")] * 5
    lex = Lexicon(pairs, min_count=2, min_dice=0.2)
    assert lex.score("El perro come en la casa.", "The dog eats in the house.") > 0.6
    assert lex.score("El perro come en la casa.", "Prices rose sharply in October.") < 0.3


needs_data = pytest.mark.skipif(not (MIX / "manifest.json").exists(), reason="build data/data/mix-v3 first")


@needs_data
def test_every_file_has_matching_line_counts_and_no_blank_lines():
    for split in ("pools", "eval"):
        for es_file in (MIX / split).glob("*.es"):
            es = es_file.read_text(encoding="utf-8").splitlines()
            en = es_file.with_suffix(".en").read_text(encoding="utf-8").splitlines()
            assert len(es) == len(en) > 0, es_file
            sample = random.Random(0).sample(range(len(es)), min(5000, len(es)))
            assert all(es[i].strip() and en[i].strip() for i in sample), es_file


@needs_data
def test_no_eval_sentence_is_in_any_training_pool():
    held_es, held_en = set(), set()
    for es_file in (MIX / "eval").glob("*.es"):
        held_es |= {norm(s) for s in es_file.read_text(encoding="utf-8").splitlines()}
        held_en |= {norm(s) for s in es_file.with_suffix(".en").read_text(encoding="utf-8").splitlines()}
    for es_file in (MIX / "pools").glob("*.es"):
        assert not held_es & {norm(s) for s in es_file.read_text(encoding="utf-8").splitlines()}, es_file
        assert not held_en & {norm(s) for s in es_file.with_suffix(".en").read_text(encoding="utf-8").splitlines()}, es_file


@needs_data
def test_no_headline_tags_and_tatoeba_keeps_alternative_translations():
    en = (MIX / "pools" / "globalvoices.en").read_text(encoding="utf-8").splitlines()
    assert not [s for s in en if s.endswith("· Global Voices")]
    tatoeba_en = (MIX / "pools" / "tatoeba.en").read_text(encoding="utf-8").splitlines()
    assert len(tatoeba_en) - len({norm(s) for s in tatoeba_en}) > 10000   # one English, several Spanish


@needs_data
def test_training_sources_are_all_commercially_usable_and_ted_subtitles_are_eval_only():
    manifest = json.loads((MIX / "manifest.json").read_text())
    for name, src in manifest["sources"].items():
        assert not any(bad in src["license"] for bad in ("NC", "research", "ND")), name
    pools = {p.stem for p in (MIX / "pools").glob("*.es")}
    assert not pools & {"ted", "subtitles"}
    for name in LEGACY_EVAL:   # the legacy eval sets are mix-v2's, unchanged
        assert (MIX / "eval" / f"{name}.es").read_text() == Path(f"data/data/mix-v2/eval/{name}.es").read_text()
