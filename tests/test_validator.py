"""Comprehensive test suite for TokiPonaValidator."""

import pytest
from ncmtp.tokenizer.validator import TokiPonaValidator


@pytest.fixture
def validator():
    return TokiPonaValidator()


def test_valid_sentences_pass(validator):
    good_samples = [
        "jan lili li moku e kili lili.",
        "mi moku e pan suwi.",  # Correct: no 'li' with sole 'mi'
        "sina sona ala sona e ni?",  # Correct: no 'li' with sole 'sina'
        "tomo pi telo nasa li suli mute.",  # Correct: 'pi' followed by 2 modifiers ('telo nasa')
        "jan Alasin en meli Jan li jan pona mi.",  # Valid compound subject
        'ona li toki e ni: "mi tawa ma Elopa."',
    ]
    for s in good_samples:
        res = validator.validate(s)
        assert res.valid, f"Expected {s!r} to be valid, but got errors: {res.errors}"


def test_mi_li_and_sina_li_rejected(validator):
    bad_samples = [
        "mi li moku.",
        "sina li pona.",
        "jan li toki: mi li wile lape.",
    ]
    for s in bad_samples:
        res = validator.validate(s)
        assert not res.valid
        assert any("sole subject" in err for err in res.errors)


def test_bare_pi_rejected(validator):
    # 'tomo pi telo' is a classic Toki Pona calque error (should be 'tomo telo')
    res = validator.validate("tomo pi telo li suli.")
    assert not res.valid
    assert any("Bare 'pi'" in err for err in res.errors)


def test_consecutive_particles_rejected(validator):
    bad_samples = [
        "jan li e moku.",
        "kili li li pona.",
        "ona li toki e pi tomo.",
    ]
    for s in bad_samples:
        res = validator.validate(s)
        assert not res.valid
        assert any("Consecutive particles" in err for err in res.errors)


def test_dangling_particles_rejected(validator):
    bad_samples = [
        "mi moku e.",
        "ona li toki tawa jan ni li.",
    ]
    for s in bad_samples:
        res = validator.validate(s)
        assert not res.valid
        assert any("Dangling particle" in err for err in res.errors)


def test_illegal_words_and_syllables_rejected(validator):
    # English word
    res = validator.validate("jan li eat e kili.")
    assert not res.valid
    assert any("Tokenization error" in err for err in res.errors)

    # Illegal syllable 'Ti'
    res = validator.validate("jan Tiko li pona.")
    assert not res.valid
    assert any("Tokenization error" in err for err in res.errors)


def test_degenerate_repetitions_rejected(validator):
    # Excessive repetition (e.g. model loop collapse)
    loop = "pona pona pona pona pona pona pona pona."
    res = validator.validate(loop, max_repeat_ngram=3)
    assert not res.valid
    assert any("Degeneracy error" in err for err in res.errors)
