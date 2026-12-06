"""Strict lossless Toki Pona Word + Syllable Tokenizer for NCM.

Vocab layout (~354 tokens):
- Special tokens: <PAD> (0), <EOS> (1)
- Whole words: pu (121 incl ale/ali) + ku suli (17) + legal ku lili/su (29) = 167
- Proper-noun initial syllables: 92 (A, An, Ka, Kan, ..., We, Wen; excluding Ji, Ti, Wo, Wu)
- Proper-noun continuation syllables: 82 (##ka, ##kan, ..., ##we, ##wen)
- Punctuation & formatting: 11 ('.', ',', ':', '?', '!', '"', '(', ')', '-', ';', '\n')
"""

from __future__ import annotations

import json
from pathlib import Path

try:
    from tokenization.tokenizer import Tokenizer
except ImportError:

    class Tokenizer:
        def encode(self, text: str) -> list[int]:
            raise NotImplementedError

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            raise NotImplementedError

        @classmethod
        def from_config(cls, config):
            raise NotImplementedError


DEFAULT_LEXICON_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "lexicon" / "v1.json"
)

PUNCT_TOKENS = [".", ",", ":", "?", "!", '"', "(", ")", "-", ";", "\n"]


def build_syllable_sets(
    vowels: list[str], consonants: list[str], forbidden_syllables: list[str]
) -> tuple[list[str], list[str]]:
    """Build legal capitalized initial and lowercase continuation syllables."""
    init_sylls: list[str] = []
    cont_sylls: list[str] = []

    # 1. Vowel-initial (only legal at word start)
    for v in vowels:
        init_sylls.append(v.upper())
        init_sylls.append(v.upper() + "n")

    # 2. Consonant-initial
    for c in consonants:
        for v in vowels:
            cv = c + v
            if cv in forbidden_syllables:
                continue
            init_sylls.append(cv.capitalize())
            init_sylls.append(cv.capitalize() + "n")
            cont_sylls.append(f"##{cv}")
            cont_sylls.append(f"##{cv}n")

    return init_sylls, cont_sylls


class TokiPonaTokenizer(Tokenizer):
    """Strict lossless Toki Pona tokenizer compliant with HazyResearch/ncm Tokenizer API."""

    def __init__(self, lexicon_path: str | Path | None = None):
        super().__init__()
        lex_path = Path(lexicon_path) if lexicon_path else DEFAULT_LEXICON_PATH
        with open(lex_path, "r", encoding="utf-8") as f:
            lex_data = json.load(f)

        self.lexicon_version = lex_data.get("version", "1.0")
        phonemes = lex_data["legal_phonemes"]
        self.vowels = phonemes["vowels"]
        self.consonants = phonemes["consonants"]
        self.forbidden_syllables = set(phonemes["forbidden_syllables"])
        self.forbidden_coda_clusters = set(
            phonemes.get("forbidden_coda_clusters", ["nn", "nm"])
        )

        # Build word list
        words_cfg = lex_data["words"]
        pu_words = words_cfg.get("pu", [])
        ku_suli = words_cfg.get("ku_suli", [])
        ku_lili = words_cfg.get("ku_lili", [])
        self.words = sorted(list(dict.fromkeys(pu_words + ku_suli + ku_lili)))
        self.words_set = set(self.words)

        # Build syllables
        self.init_sylls, self.cont_sylls = build_syllable_sets(
            self.vowels, self.consonants, list(self.forbidden_syllables)
        )
        self.init_sylls_set = set(self.init_sylls)
        self.cont_sylls_set = set(self.cont_sylls)

        # Construct vocabulary table
        self.special_tokens = ["<PAD>", "<EOS>"]
        self.vocab: list[str] = (
            self.special_tokens
            + self.words
            + self.init_sylls
            + self.cont_sylls
            + PUNCT_TOKENS
        )
        self.token_to_id = {tok: idx for idx, tok in enumerate(self.vocab)}
        self.id_to_token = {idx: tok for idx, tok in enumerate(self.vocab)}

        # IDs for quick reference
        self.pad_token_id = self.token_to_id["<PAD>"]
        self.eos_token_id = self.token_to_id["<EOS>"]
        self.vocab_size = len(self.vocab)

    @classmethod
    def from_config(cls, config=None):
        lex_path = getattr(config, "lexicon_path", None) if config else None
        return cls(lexicon_path=lex_path)

    def syllabify_proper_noun(self, word: str) -> list[str]:
        """Parse a capitalized Toki Pona proper noun into [InitSyl, ##ContSyl, ...].

        Raises ValueError if word contains illegal phonotactics or foreign letters.
        """
        if not word or not word[0].isupper():
            raise ValueError(f"Proper noun must start with a capital letter: {word!r}")

        # Check for forbidden coda clusters (nn, nm)
        w_lower = word.lower()
        for bad_cluster in self.forbidden_coda_clusters:
            if bad_cluster in w_lower:
                raise ValueError(
                    f"Illegal cluster {bad_cluster!r} in proper noun: {word!r}"
                )

        sylls: list[str] = []
        i = 0
        n = len(word)

        while i < n:
            is_initial = i == 0
            # Maximum syllable length is 4 (e.g. "kwan" if w, but here C+V+n is <=3)
            # Lengths can be: V (1), Vn (2), CV (2), CVn (3)
            matched = None
            for length in (3, 2, 1):
                if i + length > n:
                    continue
                piece = word[i : i + length]
                candidate = piece if is_initial else f"##{piece.lower()}"
                target_set = self.init_sylls_set if is_initial else self.cont_sylls_set
                if candidate in target_set:
                    # Lookahead: don't consume 'n' if it is followed by a vowel (it's the next onset)
                    if (
                        length in (2, 3)
                        and piece.endswith(("n", "N"))
                        and i + length < n
                    ):
                        next_char = word[i + length].lower()
                        if next_char in self.vowels:
                            continue  # The 'n' belongs to the next syllable (e.g. Jan + a -> Ja + na)
                    matched = candidate
                    i += length
                    break

            if matched is None:
                raise ValueError(
                    f"Cannot parse syllable starting at index {i} in proper noun {word!r}"
                )
            sylls.append(matched)

        return sylls

    def tokenize_raw(self, text: str) -> list[str]:
        """Convert a Toki Pona text string into a list of vocabulary tokens."""
        tokens: list[str] = []
        i = 0
        n = len(text)

        while i < n:
            ch = text[i]

            # 1. Skip spaces/tabs/carriage returns
            if ch in (" ", "\t", "\r"):
                i += 1
                continue

            # 2. Newline is a token
            if ch == "\n":
                tokens.append("\n")
                i += 1
                continue

            # 3. Punctuation
            if ch in PUNCT_TOKENS:
                tokens.append(ch)
                i += 1
                continue

            # 4. Words & Proper Nouns (letters)
            if ch.isalpha():
                start = i
                while i < n and text[i].isalpha():
                    i += 1
                chunk = text[start:i]

                if chunk[0].isupper():
                    # Proper noun -> syllabify
                    sylls = self.syllabify_proper_noun(chunk)
                    tokens.extend(sylls)
                else:
                    # Common word
                    w = chunk.lower()
                    if w not in self.words_set:
                        raise ValueError(
                            f"Unknown Toki Pona word: {w!r} at index {start}"
                        )
                    tokens.append(w)
                continue

            # 5. Unsupported character
            raise ValueError(
                f"Unsupported character in Toki Pona text: {ch!r} at index {i}"
            )

        return tokens

    def encode(self, text: str) -> list[int]:
        """Encode text to token IDs. Raises ValueError on unknown words/illegal syllables."""
        raw_tokens = self.tokenize_raw(text)
        return [self.token_to_id[t] for t in raw_tokens]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        """Decode token IDs back into natural Toki Pona text."""
        parts: list[str] = []
        no_space_before_punct = {".", ",", ":", "?", "!", ")", ";"}
        in_quote = False
        just_opened_quote = False

        for idx in ids:
            if idx not in self.id_to_token:
                raise ValueError(f"Invalid token ID: {idx}")
            tok = self.id_to_token[idx]

            if skip_special_tokens and tok in self.special_tokens:
                continue

            if tok.startswith("##"):
                # Continuation syllable: attach directly
                parts.append(tok[2:])
                just_opened_quote = False
            elif tok == '"':
                # Distinguish opening quote from closing quote
                if not in_quote:
                    # Opening quote: needs leading space unless at start or after ( or \n
                    if not parts or parts[-1] in {"(", " (", "\n"}:
                        parts.append('"')
                    else:
                        parts.append(' "')
                    in_quote = True
                    just_opened_quote = True
                else:
                    # Closing quote: attach directly to preceding token
                    parts.append('"')
                    in_quote = False
                    just_opened_quote = False
            elif tok == "(":
                if not parts or parts[-1] in {"\n", '"'} or just_opened_quote:
                    parts.append("(")
                else:
                    parts.append(" (")
                just_opened_quote = False
            elif tok in no_space_before_punct:
                parts.append(tok)
                just_opened_quote = False
            elif just_opened_quote:
                # First token inside quote: attaches right after " with no space
                parts.append(tok)
                just_opened_quote = False
            elif not parts or parts[-1] in {"(", " (", "\n"}:
                parts.append(tok)
            elif tok == "\n":
                parts.append("\n")
                just_opened_quote = False
            else:
                parts.append(" " + tok)
                just_opened_quote = False

        return "".join(parts)
