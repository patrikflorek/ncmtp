"""Unit tests for deterministic fairy-tale cleaning, chunking, and proper-noun tokiponization."""

from __future__ import annotations

import pytest

from ncmtp.data import (
    build_proper_noun_map,
    chunk_paragraphs,
    clean_and_chunk_text,
    normalize_typography,
    split_sentences,
    strip_editorial_artifacts,
    strip_gutenberg_boilerplate,
    tokiponize_name,
    unwrap_paragraphs,
)
from ncmtp.tokenizer import TokiPonaTokenizer


@pytest.fixture(scope="module")
def tokenizer():
    return TokiPonaTokenizer()


def test_strip_gutenberg_and_archive_boilerplate():
    pg_raw = (
        "The Project Gutenberg eBook of Grimms' Fairy Tales\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK GRIMMS' FAIRY TALES ***\n\n"
        "Once upon a time there was a king.\n\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK GRIMMS' FAIRY TALES ***\n"
        "Project Gutenberg License footer text."
    )
    assert strip_gutenberg_boilerplate(pg_raw) == "Once upon a time there was a king."

    archive_raw = (
        "Google\n"
        "This is a digital copy of a book that was preserved for generations.\n"
        "Usage guidelines\n"
        "+ Make non-commercial use of the file.\n\n"
        "Kde bolo, tam bolo, žil raz jeden kráľ."
    )
    assert (
        strip_gutenberg_boilerplate(archive_raw)
        == "Kde bolo, tam bolo, žil raz jeden kráľ."
    )


def test_strip_editorial_artifacts_and_normalize_typography_preserves_slovak():
    raw = (
        "[Illustration: The king in the forest]\n"
        "- 42 -\n"
        "“Kde bolo, tam bolo,” povedal _kráľ_ [1]—žiarivý príbeh…\n"
        "‘Ďakujem,’ odpovedal Janko Hraško, ‘mám ﬂašu a ﬁgu.’\n"
        "* * * * *\n"
        "Page 43\n"
    )
    cleaned = normalize_typography(strip_editorial_artifacts(raw))
    assert "[Illustration" not in cleaned
    assert "[1]" not in cleaned
    assert "42" not in cleaned
    assert "Page 43" not in cleaned
    assert "* * *" not in cleaned
    assert "_kráľ_" not in cleaned
    assert '"Kde bolo, tam bolo," povedal kráľ - žiarivý príbeh...' in cleaned
    assert "'Ďakujem,' odpovedal Janko Hraško, 'mám flašu a figu.'" in cleaned


def test_unwrap_paragraphs_and_optional_dehyphenation():
    ocr_text = (
        "Once upon a time a poor wood-\n"
        "cutter walked through the dark\n"
        "forest.\n\n"
        "He met a red fox near a\n"
        "clear river."
    )
    assert unwrap_paragraphs(ocr_text, dehyphenate_linebreaks=False) == [
        "Once upon a time a poor wood- cutter walked through the dark forest.",
        "He met a red fox near a clear river.",
    ]
    assert unwrap_paragraphs(ocr_text, dehyphenate_linebreaks=True) == [
        "Once upon a time a poor woodcutter walked through the dark forest.",
        "He met a red fox near a clear river.",
    ]


def test_split_sentences_handles_dialogue_abbreviations_and_ellipses():
    text = (
        'Mr. Fox bowed low. "Stop!" cried the crow. "Give me that cheese!" '
        "Wait... he paused silently. Then H. C. Andersen wrote another tale."
    )
    sents = split_sentences(text)
    assert sents == [
        "Mr. Fox bowed low.",
        '"Stop!" cried the crow.',
        '"Give me that cheese!"',
        "Wait... he paused silently.",
        "Then H. C. Andersen wrote another tale.",
    ]


def test_chunk_paragraphs_splits_long_and_merges_short_paragraphs():
    # Six short dialogue lines should merge cleanly into ~40-100 word chunks
    short_lines = [
        '"Where are you going, little girl?" asked the grey wolf softly.',
        '"I am carrying sweet bread and warm milk to my grandmother," she replied.',
        '"Does she live deep inside the tall green forest?" asked the wolf.',
        '"Yes, right beside the three old oak trees near the clear stream," she said.',
        '"Then run along quickly before the sun sets behind the dark hill," smiled the wolf.',
    ]
    merged = chunk_paragraphs(short_lines, min_words=40, target_words=75, max_words=100)
    assert len(merged) == 1
    assert 40 <= len(merged[0].split()) <= 100

    # An overlong 160-word paragraph should split cleanly on sentence boundaries
    sent = "The brave prince rode through the dark forest looking for the golden bird."
    long_para = " ".join([sent] * 12)  # 156 words
    split_out = chunk_paragraphs(
        [long_para], min_words=40, target_words=75, max_words=100
    )
    assert len(split_out) == 2
    assert all(len(c.split()) <= 100 for c in split_out)
    assert all(c.endswith(".") for c in split_out)

    # End-to-end clean_and_chunk_text
    raw_pg = (
        "*** START OF THIS PROJECT GUTENBERG EBOOK TEST ***\n\n"
        "[Illustration: A wolf]\n\n"
        + "\n\n".join(short_lines)
        + "\n\n*** END OF THIS PROJECT GUTENBERG EBOOK TEST ***"
    )
    e2e = clean_and_chunk_text(raw_pg)
    assert len(e2e) == 1
    assert "PROJECT GUTENBERG" not in e2e[0]
    assert "[Illustration" not in e2e[0]


def test_tokiponize_name_produces_tokenizer_verified_proper_nouns(tokenizer):
    expected = {
        "Momotaro": "Momotalo",
        "Elena": "Elena",
        "Aladdin": "Alasin",
        "Janko Hraško": "Janko Lasiko",
        "Cinderella": "Sintelela",
        "Božena": "Posena",
    }
    for orig, want in expected.items():
        got = tokiponize_name(orig, tokenizer=tokenizer)
        assert got == want
        for part in got.split():
            assert tokenizer.syllabify_proper_noun(part)

    # Tricky phonotactic stress cases (ji/ti/wo/wu, clusters, nn/nm, diacritics, hiatus)
    tricky = [
        "Wolfgang",
        "Wulfric",
        "Jiro",
        "Timo",
        "Popolvár",
        "Mahuliena",
        "Červená Čiapočka",
        "Anna-Maria",
        "Scheherazade",
        "Krzysztof",
    ]
    noun_map = build_proper_noun_map(tricky, tokenizer=tokenizer)
    assert set(noun_map.keys()) == set(tricky)
    for orig, tp_name in noun_map.items():
        assert tp_name, f"Empty tokiponization for {orig!r}"
        for part in tp_name.split():
            sylls = tokenizer.syllabify_proper_noun(part)
            assert sylls
            encoded = tokenizer.encode(f"jan {part}")
            assert tokenizer.decode(encoded) == f"jan {part}"

    with pytest.raises(ValueError, match="non-alphabetic"):
        tokiponize_name("12345", tokenizer=tokenizer)

    with pytest.raises(ValueError, match="at least one letter"):
        tokiponize_name("   ", tokenizer=tokenizer)
