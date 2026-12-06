"""Deterministic Toki Pona phonotactic, Lark CFG grammatical, and degeneracy validator.

Used across:
- Phase 2: LLM fairy-tale translation verification and auto-repair.
- Phase 5: Action schema and environment telemetry verification.
- Phase 6: Experimenter wiretap integrity telemetry.
- Phase 7: Preference optimization quality filtering.
- Phase 8: Evolved agent wiretap fitness gating (anti-steganography / anti-drift).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lark import Lark, Token, UnexpectedEOF, UnexpectedInput, UnexpectedToken
from lark.lexer import Lexer

from ncmtp.tokenizer.tokipona_tokenizer import TokiPonaTokenizer

DEFAULT_GRAMMAR_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "grammar" / "tokipona.lark"
)

_PARTICLE_MAP: dict[str, str] = {
    "li": "LI",
    "e": "E",
    "pi": "PI",
    "la": "LA",
    "o": "O",
    "en": "EN",
    "anu": "ANU",
    "te": "TE",
    "to": "TO",
    "mi": "MI_SINA",
    "sina": "MI_SINA",
    "taso": "TASO",
    "a": "INTERJ",
    "n": "INTERJ",
    "oke": "INTERJ",
    "wa": "INTERJ",
}

_PUNCT_MAP: dict[str, str] = {
    ".": "DOT",
    "!": "BANG",
    "?": "QMARK",
    ",": "COMMA",
    ":": "COLON",
    ";": "SEMI",
    "-": "DASH",
    "(": "LPAREN",
    ")": "RPAREN",
    "\n": "NEWLINE",
}

_PUNCT_TYPES = set(_PUNCT_MAP.values()) | {"OPEN_QUOTE", "CLOSE_QUOTE"}

_PARSER_CACHE: dict[tuple[Path, str], Lark] = {}


class _TokenStreamLexer(Lexer):
    """Pass pre-classified Toki Pona lark.Token streams straight into Lark."""

    def __init__(self, lexer_conf: Any):
        pass

    def lex(self, data: list[Token]):
        yield from data


def _get_parser(grammar_path: Path, start: str = "start") -> Lark:
    key = (grammar_path.resolve(), start)
    if key not in _PARSER_CACHE:
        grammar_text = grammar_path.read_text(encoding="utf-8")
        _PARSER_CACHE[key] = Lark(
            grammar_text,
            start=start,
            parser="earley",
            lexer=_TokenStreamLexer,
        )
    return _PARSER_CACHE[key]


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)
    normalized_text: str = ""
    token_count: int = 0
    parse_tree: Any | None = None


class TokiPonaValidator:
    """Three-layer deterministic Toki Pona validator (phonotactics -> Lark CFG -> degeneracy)."""

    def __init__(
        self,
        tokenizer: TokiPonaTokenizer | None = None,
        grammar_path: str | Path | None = None,
    ):
        self.tokenizer = tokenizer or TokiPonaTokenizer()
        self.grammar_path = Path(grammar_path) if grammar_path else DEFAULT_GRAMMAR_PATH
        self._prose_parser = _get_parser(self.grammar_path, start="start")

    def normalize(self, text: str) -> str:
        """Strip redundant whitespace while preserving valid punctuation and newlines."""
        lines = []
        for line in text.split("\n"):
            line = re.sub(r"[ \t]+", " ", line).strip()
            if line:
                lines.append(line)
        return "\n".join(lines)

    def _to_lark_tokens(self, raw_tokens: list[str]) -> list[Token]:
        """Map TokiPonaTokenizer raw tokens into typed Lark terminal tokens."""
        lark_tokens: list[Token] = []
        in_quote = False
        line_no = 1
        col_no = 1
        i = 0
        n = len(raw_tokens)

        while i < n:
            tok = raw_tokens[i]

            if tok == '"':
                tok_type = "CLOSE_QUOTE" if in_quote else "OPEN_QUOTE"
                in_quote = not in_quote
                lark_tokens.append(
                    Token(
                        tok_type,
                        '"',
                        start_pos=len(lark_tokens),
                        line=line_no,
                        column=col_no,
                    )
                )
                col_no += 1
                i += 1
                continue

            if tok in _PUNCT_MAP:
                tok_type = _PUNCT_MAP[tok]
                lark_tokens.append(
                    Token(
                        tok_type,
                        tok,
                        start_pos=len(lark_tokens),
                        line=line_no,
                        column=col_no,
                    )
                )
                if tok == "\n":
                    line_no += 1
                    col_no = 1
                else:
                    col_no += 1
                i += 1
                continue

            if tok[0].isupper():
                # Merge capitalized initial syllable + following ##continuation syllables
                parts = [tok]
                i += 1
                while i < n and raw_tokens[i].startswith("##"):
                    parts.append(raw_tokens[i][2:])
                    i += 1
                proper_name = "".join(parts)
                lark_tokens.append(
                    Token(
                        "PROPER",
                        proper_name,
                        start_pos=len(lark_tokens),
                        line=line_no,
                        column=col_no,
                    )
                )
                col_no += 1
                continue

            tok_type = _PARTICLE_MAP.get(tok, "CONTENT")
            lark_tokens.append(
                Token(
                    tok_type,
                    tok,
                    start_pos=len(lark_tokens),
                    line=line_no,
                    column=col_no,
                )
            )
            col_no += 1
            i += 1

        return lark_tokens

    @staticmethod
    def _format_parse_error(exc: UnexpectedInput) -> str:
        expected_raw = getattr(exc, "expected", None) or set()
        expected = sorted("<EOF>" if e == "$END" else str(e) for e in expected_raw)
        exp_str = ", ".join(expected) if expected else "valid Toki Pona syntax"

        if isinstance(exc, UnexpectedEOF):
            return f"Grammar error: Unexpected end of text; expected one of: {exp_str}."

        if isinstance(exc, UnexpectedToken):
            tok = exc.token
            if tok is None or tok.type == "$END":
                return f"Grammar error: Unexpected end of text; expected one of: {exp_str}."
            pos = (tok.start_pos + 1) if tok.start_pos is not None else "?"
            return (
                f"Grammar error: Unexpected token {tok.value!r} ({tok.type}) "
                f"at token #{pos}; expected one of: {exp_str}."
            )

        return f"Grammar error: {exc}"

    def validate(
        self,
        text: str,
        max_repeat_ngram: int = 3,
        mode: str = "prose",
    ) -> ValidationResult:
        """Run complete three-layer validation suite on input text.

        Layers:
        1. Strict tokenizer pass (lexicon + proper-noun phonotactics) & lossless round-trip.
        2. Sentence-level Lark CFG syntax parse (`configs/grammar/tokipona.lark`).
        3. Degenerate n-gram repetition detection.
        """
        if mode != "prose":
            raise ValueError(
                f"Unsupported validation mode {mode!r}; currently only 'prose' is implemented."
            )

        errors: list[str] = []
        norm_text = self.normalize(text)

        if not norm_text:
            return ValidationResult(valid=False, errors=["Text is empty."])

        # Layer 1: Phonotactics, Lexicon & Tokenization
        try:
            raw_tokens = self.tokenizer.tokenize_raw(norm_text)
            ids = self.tokenizer.encode(norm_text)
        except ValueError as e:
            return ValidationResult(
                valid=False,
                errors=[f"Tokenization error: {e}"],
                normalized_text=norm_text,
            )

        decoded = self.tokenizer.decode(ids)
        if decoded != norm_text:
            errors.append(
                f"Decode mismatch: decoded {decoded!r} != normalized {norm_text!r}"
            )

        # Layer 2: Lark Particle-Skeleton CFG Syntax Check
        lark_tokens = self._to_lark_tokens(raw_tokens)
        parse_tree = None
        try:
            parse_tree = self._prose_parser.parse(lark_tokens)
        except UnexpectedInput as exc:
            errors.append(self._format_parse_error(exc))

        # Layer 3: Degenerate n-gram Repetition Detection (1- to 4-grams)
        content_words = [t.value for t in lark_tokens if t.type not in _PUNCT_TYPES]
        for n in range(1, 5):
            if len(content_words) >= n * (max_repeat_ngram + 1):
                for i in range(len(content_words) - n * (max_repeat_ngram + 1) + 1):
                    target_gram = content_words[i : i + n]
                    repeats = 1
                    pos = i + n
                    while (
                        pos + n <= len(content_words)
                        and content_words[pos : pos + n] == target_gram
                    ):
                        repeats += 1
                        pos += n
                    if repeats > max_repeat_ngram:
                        rep_str = " ".join(target_gram)
                        errors.append(
                            f"Degeneracy error: n-gram {rep_str!r} repeated {repeats} times consecutively."
                        )
                        break

        return ValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            normalized_text=norm_text,
            token_count=len(ids),
            parse_tree=parse_tree,
        )
