"""Comprehensive tests for TokiPonaTokenizer."""

import pytest

from ncmtp.tokenizer.tokipona_tokenizer import TokiPonaTokenizer


@pytest.fixture
def tokenizer():
    return TokiPonaTokenizer()


def test_vocab_size_and_special_tokens(tokenizer):
    # Check special tokens
    assert tokenizer.pad_token_id == 0
    assert tokenizer.eos_token_id == 1
    assert tokenizer.vocab[0] == "<PAD>"
    assert tokenizer.vocab[1] == "<EOS>"

    # Check both ale and ali are distinct tokens
    assert "ale" in tokenizer.words_set
    assert "ali" in tokenizer.words_set
    assert tokenizer.token_to_id["ale"] != tokenizer.token_to_id["ali"]

    # Vocab size should be compact (~350)
    assert 340 <= tokenizer.vocab_size <= 370
    print(f"TokiPonaTokenizer total vocab_size = {tokenizer.vocab_size}")


def test_forbidden_syllables_not_in_vocab(tokenizer):
    for bad in ["Ji", "Ti", "Wo", "Wu", "##ji", "##ti", "##wo", "##wu"]:
        assert bad not in tokenizer.token_to_id


def test_basic_sentence_roundtrip(tokenizer):
    text = "jan lili li moku e kili lili."
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)
    assert decoded == text


def test_proper_nouns_syllabification_roundtrip(tokenizer):
    # Jan Alasin (A + ##la + ##sin)
    # ma Elopa (E + ##lo + ##pa)
    # ilo Jutu (Ju + ##tu)
    text = "jan Alasin li tawa ma Elopa kepeken ilo Jutu."
    ids = tokenizer.encode(text)
    raw = tokenizer.tokenize_raw(text)

    assert "Alasin" not in raw
    assert "A" in raw and "##la" in raw and "##sin" in raw
    assert "E" in raw and "##lo" in raw and "##pa" in raw

    decoded = tokenizer.decode(ids)
    assert decoded == text


def test_nasal_lookahead_syllabification(tokenizer):
    # In "Jan A" vs "Jana", "Jana" -> Ja + ##na (not Jan + a because hiatus is illegal)
    raw = tokenizer.tokenize_raw("jan Jana li pona.")
    assert "Ja" in raw and "##na" in raw


def test_punctuation_and_quotes_roundtrip(tokenizer):
    text = 'jan Sonja li toki e ni: "sina pona ala pona?" ona li toki e ni: "mi pona!"'
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)
    assert decoded == text

    paren_text = 'mi tawa (tawa tomo). ona li toki ("pona!").'
    assert tokenizer.decode(tokenizer.encode(paren_text)) == paren_text


def test_ku_words_roundtrip(tokenizer):
    # Testing ku suli and ku lili words
    text = "kijetesantakalu soko li soto li teje li isipin e linluwi."
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)
    assert decoded == text


def test_unknown_word_raises_error(tokenizer):
    with pytest.raises(ValueError, match="Unknown Toki Pona word"):
        tokenizer.encode("jan li eat e bread.")


def test_illegal_proper_noun_syllable_raises_error(tokenizer):
    # 'Tiko' contains forbidden 'Ti'
    with pytest.raises(ValueError):
        tokenizer.encode("jan Tiko li pona.")

    # 'Wotan' contains forbidden 'Wo'
    with pytest.raises(ValueError):
        tokenizer.encode("jan Wotan li pona.")

    # Double 'nn' coda cluster
    with pytest.raises(ValueError):
        tokenizer.encode("jan Panna li pona.")
