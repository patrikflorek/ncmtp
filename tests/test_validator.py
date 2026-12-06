"""Comprehensive test suite for TokiPonaValidator (phonotactics + Lark CFG + degeneracy)."""

import pytest

from ncmtp.tokenizer.validator import TokiPonaValidator


@pytest.fixture
def validator():
    return TokiPonaValidator()


def test_valid_sentences_pass(validator):
    good_samples = [
        "jan lili li moku e kili lili.",
        "mi moku e pan suwi.",
        "mi moku li lape.",
        "mi mute li pona.",
        "mi en sina li tawa.",
        "sina sona ala sona e ni?",
        "sina wile e pan anu seme?",
        "tomo pi telo nasa li suli mute.",
        "jan Alasin en meli Jan li jan pona mi.",
        'ona li toki e ni: "mi tawa ma Elopa."',
        'ona li toki e ni: "mi wile moku. sina jo e pan anu seme?"',
        '"mi tawa," ona li toki.',
        '"pona!"',
        '"seme?"',
        "tenpo ni la o tawa!",
        "tenpo pini suli la, jan lili wan li lon.",
        "suno li pini la mi lape.",
        "jan Alasin o!",
        "jan Alasin o, o kute e mi!",
        "jan Alasin o kute e mi!",
        "taso, ona li kama ala.",
        "ona li toki e te mi tawa to.",
        "mi tawa (tawa tomo).",
        "pona a!",
        "ala.",
    ]
    for s in good_samples:
        res = validator.validate(s)
        assert res.valid, f"Expected {s!r} to be valid, but got errors: {res.errors}"
        assert res.parse_tree is not None


def test_mi_li_and_sina_li_rejected(validator):
    bad_samples = [
        "mi li moku.",
        "sina li pona.",
        "jan li toki: mi li wile lape.",
        "tenpo ni la mi li tawa.",
        'ona li toki e ni: "sina li ike."',
    ]
    for s in bad_samples:
        res = validator.validate(s)
        assert not res.valid, f"Expected {s!r} to fail"
        assert any("Grammar error" in err and "'li'" in err for err in res.errors), (
            res.errors
        )


def test_missing_li_and_fragments_rejected(validator):
    bad_samples = [
        "jan suli moku e kili.",
        "jan suli moku.",
        "tomo suli kili laso.",
        "mi en sina moku.",
        "ona tawa.",
    ]
    for s in bad_samples:
        res = validator.validate(s)
        assert not res.valid, f"Expected {s!r} to fail"
        assert any("Grammar error" in err for err in res.errors), res.errors


def test_en_and_e_misplacement_rejected(validator):
    bad_samples = [
        "mi moku e pan en kili.",
        "jan e pan li pona.",
        "mi e pan.",
    ]
    for s in bad_samples:
        res = validator.validate(s)
        assert not res.valid, f"Expected {s!r} to fail"
        assert any("Grammar error" in err for err in res.errors), res.errors


def test_pi_errors_rejected(validator):
    bad_samples = [
        "tomo pi telo li suli.",
        "pi telo nasa li suli.",
        "mi lukin e tomo pi telo.",
    ]
    for s in bad_samples:
        res = validator.validate(s)
        assert not res.valid, f"Expected {s!r} to fail"
        assert any("Grammar error" in err for err in res.errors), res.errors


def test_consecutive_and_dangling_particles_rejected(validator):
    bad_samples = [
        "jan li e moku.",
        "kili li li pona.",
        "ona li toki e pi tomo.",
        "mi moku e.",
        "ona li toki tawa jan ni li.",
        "tenpo ni la.",
        "la mi tawa.",
        "jan o li tawa.",
    ]
    for s in bad_samples:
        res = validator.validate(s)
        assert not res.valid, f"Expected {s!r} to fail"
        assert any("Grammar error" in err for err in res.errors), res.errors


def test_unbalanced_delimiters_and_bare_proper_nouns_rejected(validator):
    bad_samples = [
        'ona li toki e ni: "mi tawa.',
        "ona li toki e te mi tawa.",
        "ona li toki to.",
        "mi tawa (tawa tomo.",
        "Alasin li pona.",
    ]
    for s in bad_samples:
        res = validator.validate(s)
        assert not res.valid, f"Expected {s!r} to fail"
        assert any("Grammar error" in err for err in res.errors), res.errors


def test_illegal_words_and_syllables_rejected(validator):
    res = validator.validate("jan li eat e kili.")
    assert not res.valid
    assert any("Tokenization error" in err for err in res.errors)

    res = validator.validate("jan Tiko li pona.")
    assert not res.valid
    assert any("Tokenization error" in err for err in res.errors)


def test_degenerate_repetitions_rejected(validator):
    word_loop = "pona pona pona pona pona pona pona pona."
    res = validator.validate(word_loop, max_repeat_ngram=3)
    assert not res.valid
    assert any("Degeneracy error" in err for err in res.errors)

    grammatical_loop = "mi moku e pan. mi moku e pan. mi moku e pan. mi moku e pan."
    res = validator.validate(grammatical_loop, max_repeat_ngram=3)
    assert not res.valid
    assert any("Degeneracy error" in err for err in res.errors)
