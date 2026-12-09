"""Deterministic, zero-API-cost cleaning, chunking, and tokiponization for fairy tales.

Implements Phase 2 (Section 4.1) preprocessing utilities shared across English Project
Gutenberg HTML/text volumes and non-English public-domain scans (e.g., 19th-century
Slovak Dobšinský editions):
- Project Gutenberg & Internet Archive boilerplate stripping.
- Editorial artifact removal (illustrations, footnotes, emphasis underscores, dividers).
- Unicode-letter-preserving typography normalization and paragraph unwrapping.
- Dialogue- and abbreviation-aware sentence splitting and 40-100 word chunking.
- Deterministic proper-noun tokiponizer verified against TokiPonaTokenizer.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence

from ncmtp.tokenizer.tokipona_tokenizer import TokiPonaTokenizer

_PG_START_RE = re.compile(
    r"(?im)^\*{3}\s*START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\*{3}[ \t]*$"
)
_PG_END_RE = re.compile(
    r"(?im)^\*{3}\s*END OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\*{3}[ \t]*$"
)
_GOOGLE_ARCHIVE_START_RE = re.compile(
    r"(?is)^.*?(?:this\s+is\s+a\s*digital\s+copy|google\s+book\s+search)"
    r".*?(?:about\s+google\s+book\s+sc?arch|usage\s+guidelines|non[\s-]+commercial\s+use|automated\s+querying)"
    r"[^\n]*(?:\n[^\n]+)*?(?:\n[ \t]*\n+)"
)

_BRACKET_ARTIFACT_RE = re.compile(
    r"\[(?:Illustration|Footnote|Transcriber['’]s Note|Editor['’]s Note|Sidenote|Page)[^\]]{0,500}\]",
    re.IGNORECASE,
)
_INLINE_FOOTNOTE_RE = re.compile(r"(?:\[\d{1,3}\]|\{\d{1,3}\})")
_UNDERSCORE_EMPHASIS_RE = re.compile(r"(?<!\w)_([^_\n]+?)_(?!\w)")
_DIVIDER_LINE_RE = re.compile(
    r"(?im)^[ \t]*(?:"
    r"[-—–_=*·•]{3,}"
    r"|(?:\*[ \t]+){2,}\*"
    r"|[-–—]?[ \t]*(?:page|p\.|pp\.)[ \t]*\d+[ \t]*[-–—]?"
    r"|[-–—][ \t]*\d+[ \t]*[-–—]"
    r")[ \t]*$"
)

_TYPOGRAPHY_TABLE = str.maketrans(
    {
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u00ab": '"',
        "\u00bb": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u2026": "...",
        "\u2013": "-",
        "\u00a0": " ",
        "\u2000": " ",
        "\u2001": " ",
        "\u2002": " ",
        "\u2003": " ",
        "\u2004": " ",
        "\u2005": " ",
        "\u2006": " ",
        "\u2007": " ",
        "\u2008": " ",
        "\u2009": " ",
        "\u200a": " ",
        "\u200b": "",
        "\ufeff": "",
        "\u00ad": "",
    }
)
_LIGATURES: tuple[tuple[str, str], ...] = (
    ("\ufb00", "ff"),
    ("\ufb01", "fi"),
    ("\ufb02", "fl"),
    ("\ufb03", "ffi"),
    ("\ufb04", "ffl"),
)
_EM_DASH_RE = re.compile(r"[ \t]*(?:\u2014|--+)[ \t]*")
_DEHYPHENATE_RE = re.compile(
    r"([^\W\d_]+)-[ \t]*\n[ \t]*([a-z\u00df-\u00ff\u0100-\u024f])"
)
_SENTENCE_END_RE = re.compile(r'([.!?]+)(["\')\]]*)(?=\s+|$)')
_WORD_BEFORE_DOT_RE = re.compile(r"([^\W\d_]+)$")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[;:,])\s+|\s+-\s+")

_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "st",
        "prof",
        "sr",
        "jr",
        "no",
        "vol",
        "ch",
        "sv",
        "str",
        "p",
        "pp",
        "vs",
        "etc",
        "fig",
        "rev",
        "capt",
        "gen",
        "col",
        "maj",
    }
)

_SPECIAL_CHAR_MAP: dict[str, str] = {
    "č": "s",
    "š": "s",
    "ž": "s",
    "ť": "t",
    "ď": "t",
    "ľ": "l",
    "ĺ": "l",
    "ŕ": "l",
    "ř": "l",
    "ł": "l",
    "ň": "n",
    "ô": "o",
    "ä": "e",
    "ý": "i",
    "ß": "s",
    "æ": "e",
    "œ": "e",
    "ø": "o",
    "ð": "t",
    "þ": "t",
}
_DIGRAPH_MAP: tuple[tuple[str, str], ...] = (
    ("sh", "s"),
    ("ch", "s"),
    ("zh", "s"),
    ("ts", "s"),
    ("tz", "s"),
    ("dz", "s"),
    ("dj", "s"),
    ("ph", "p"),
    ("th", "t"),
    ("ck", "k"),
    ("ng", "n"),
    ("qu", "kw"),
    ("wh", "w"),
    ("wr", "l"),
    ("kn", "n"),
)
_SINGLE_CHAR_MAP: dict[str, str] = {
    "a": "a",
    "e": "e",
    "i": "i",
    "o": "o",
    "u": "u",
    "b": "p",
    "c": "k",
    "d": "t",
    "f": "p",
    "g": "k",
    "h": "",
    "j": "j",
    "k": "k",
    "l": "l",
    "m": "m",
    "n": "n",
    "p": "p",
    "q": "k",
    "r": "l",
    "s": "s",
    "t": "t",
    "v": "w",
    "w": "w",
    "x": "ks",
    "z": "s",
}
_TP_VOWELS: frozenset[str] = frozenset({"a", "e", "i", "o", "u"})
_FORBIDDEN_CV_INIT: dict[str, str] = {
    "ji": "si",
    "ti": "si",
    "wo": "o",
    "wu": "u",
}
_FORBIDDEN_CV_CONT: dict[str, str] = {
    "ji": "si",
    "ti": "si",
    "wo": "po",
    "wu": "pu",
}


def strip_gutenberg_boilerplate(text: str) -> str:
    """Remove Project Gutenberg START/END wrappers and Google/Archive scan preambles."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")

    start_match = _PG_START_RE.search(cleaned)
    if start_match:
        cleaned = cleaned[start_match.end() :]

    end_match = _PG_END_RE.search(cleaned)
    if end_match:
        cleaned = cleaned[: end_match.start()]

    # Conservatively strip Google Books / Internet Archive digitization preface at file start
    head = cleaned[:6000]
    archive_match = _GOOGLE_ARCHIVE_START_RE.match(head)
    if archive_match:
        cleaned = cleaned[archive_match.end() :]

    return cleaned.strip()


def strip_editorial_artifacts(text: str) -> str:
    """Strip illustration tags, footnotes, emphasis underscores, and divider/page lines."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _BRACKET_ARTIFACT_RE.sub("", cleaned)
    cleaned = _INLINE_FOOTNOTE_RE.sub("", cleaned)
    cleaned = _DIVIDER_LINE_RE.sub("", cleaned)
    cleaned = _UNDERSCORE_EMPHASIS_RE.sub(r"\1", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def normalize_typography(text: str) -> str:
    """Normalize punctuation and ligatures while preserving Unicode letters (e.g. Slovak)."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    for lig, repl in _LIGATURES:
        if lig in cleaned:
            cleaned = cleaned.replace(lig, repl)
    cleaned = cleaned.translate(_TYPOGRAPHY_TABLE)
    cleaned = _EM_DASH_RE.sub(" - ", cleaned)

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]
    return "\n".join(lines).strip()


def unwrap_paragraphs(
    text: str,
    *,
    dehyphenate_linebreaks: bool = False,
) -> list[str]:
    """Split text on blank lines and unwrap hard line breaks into clean paragraphs."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    paragraphs: list[str] = []
    for block in re.split(r"\n[ \t]*\n+", normalized):
        chunk = block.strip()
        if not chunk:
            continue
        if dehyphenate_linebreaks:
            chunk = _DEHYPHENATE_RE.sub(r"\1\2", chunk)
        chunk = re.sub(r"[ \t]*\n[ \t]*", " ", chunk)
        chunk = re.sub(r"[ \t]+", " ", chunk).strip()
        if chunk:
            paragraphs.append(chunk)
    return paragraphs


def _word_count(text: str) -> int:
    return len(text.split())


def split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking on abbreviations or dialogue attributions."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    sentences: list[str] = []
    start = 0
    n = len(cleaned)

    for match in _SENTENCE_END_RE.finditer(cleaned):
        punct = match.group(1)
        end_pos = match.end()

        if end_pos >= n:
            continue

        # Look ahead past whitespace and opening quotes/parens to inspect the next character
        look = end_pos
        while look < n and cleaned[look] in " \t\"'([":
            look += 1
        if look >= n:
            continue
        next_char = cleaned[look]

        # Do not split before lowercase dialogue attribution (e.g., '"Stop!" cried the fox.')
        # or lowercase continuation after an ellipsis ('Wait... he paused.').
        if next_char.islower():
            continue

        # Protect common abbreviations and single-letter initials (e.g., 'Mr. Fox', 'H. C. Andersen')
        if punct == ".":
            prefix = cleaned[start : match.start()]
            word_match = _WORD_BEFORE_DOT_RE.search(prefix)
            if word_match:
                prev_word = word_match.group(1)
                if prev_word.lower() in _ABBREVIATIONS or (
                    len(prev_word) == 1 and prev_word.isupper()
                ):
                    continue

        piece = cleaned[start:end_pos].strip()
        if piece:
            sentences.append(piece)
        start = end_pos
        while start < n and cleaned[start].isspace():
            start += 1

    tail = cleaned[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _split_oversized_sentence(sentence: str, max_words: int) -> list[str]:
    """Fallback splitter for rare 19th-century run-on sentences exceeding hard_max_words."""
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
    if len(clauses) > 1:
        packed: list[str] = []
        current = ""
        for clause in clauses:
            if not current:
                current = clause
            elif _word_count(current) + _word_count(clause) <= max_words:
                current = f"{current} {clause}"
            else:
                packed.append(current)
                current = clause
        if current:
            packed.append(current)
        if all(_word_count(p) <= max_words for p in packed):
            return packed

    words = sentence.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def chunk_paragraphs(
    paragraphs: Sequence[str],
    *,
    min_words: int = 40,
    target_words: int = 75,
    max_words: int = 100,
    hard_max_words: int = 140,
) -> list[str]:
    """Re-chunk paragraphs on sentence boundaries to ~40-100 words for context_length=64."""
    if not (0 < min_words <= target_words <= max_words <= hard_max_words):
        raise ValueError(
            "Expected 0 < min_words <= target_words <= max_words <= hard_max_words, "
            f"got ({min_words}, {target_words}, {max_words}, {hard_max_words})"
        )

    # Step 1: Split overlong paragraphs on sentence boundaries
    split_chunks: list[str] = []
    for raw_para in paragraphs:
        para = " ".join(raw_para.split())
        if not para:
            continue
        if _word_count(para) <= max_words:
            split_chunks.append(para)
            continue

        sentences = split_sentences(para)
        expanded: list[str] = []
        for sent in sentences:
            if _word_count(sent) > hard_max_words:
                expanded.extend(_split_oversized_sentence(sent, max_words))
            else:
                expanded.append(sent)

        current = ""
        for unit in expanded:
            if not current:
                current = unit
            elif _word_count(current) + _word_count(unit) <= max_words:
                current = f"{current} {unit}"
            else:
                split_chunks.append(current)
                current = unit
        if current:
            split_chunks.append(current)

    if not split_chunks:
        return []

    # Step 2: Merge consecutive short paragraphs (e.g., rapid dialogue lines)
    merged: list[str] = []
    buf = ""
    for chunk in split_chunks:
        if not buf:
            buf = chunk
            continue
        combined_words = _word_count(buf) + _word_count(chunk)
        if (_word_count(buf) < min_words and combined_words <= max_words) or (
            _word_count(chunk) < min_words and combined_words <= target_words
        ):
            buf = f"{buf} {chunk}"
        else:
            merged.append(buf)
            buf = chunk
    if buf:
        if (
            merged
            and _word_count(buf) < min_words
            and _word_count(merged[-1]) + _word_count(buf) <= max_words
        ):
            merged[-1] = f"{merged[-1]} {buf}"
        else:
            merged.append(buf)

    return merged


def clean_and_chunk_text(
    raw_text: str,
    *,
    dehyphenate_linebreaks: bool = False,
    min_words: int = 40,
    target_words: int = 75,
    max_words: int = 100,
    hard_max_words: int = 140,
) -> list[str]:
    """Run full deterministic cleaning, typography normalization, unwrapping, and chunking."""
    text = strip_gutenberg_boilerplate(raw_text)
    text = strip_editorial_artifacts(text)
    text = normalize_typography(text)
    paragraphs = unwrap_paragraphs(text, dehyphenate_linebreaks=dehyphenate_linebreaks)
    return chunk_paragraphs(
        paragraphs,
        min_words=min_words,
        target_words=target_words,
        max_words=max_words,
        hard_max_words=hard_max_words,
    )


def _phonetic_map_word(word: str) -> str:
    """Fold diacritics and foreign letters into Toki Pona's 14-letter phoneme alphabet."""
    lowered = word.lower()
    pre_mapped: list[str] = []
    for ch in lowered:
        if ch in _SPECIAL_CHAR_MAP:
            pre_mapped.append(_SPECIAL_CHAR_MAP[ch])
        else:
            decomposed = unicodedata.normalize("NFKD", ch)
            for part in decomposed:
                if "a" <= part <= "z":
                    pre_mapped.append(part)
    ascii_word = "".join(pre_mapped)

    # Apply multi-letter digraph rules before single-character mapping
    for src, dst in _DIGRAPH_MAP:
        ascii_word = ascii_word.replace(src, dst)

    out: list[str] = []
    n = len(ascii_word)
    for idx, ch in enumerate(ascii_word):
        next_ch = ascii_word[idx + 1] if idx + 1 < n else ""
        if ch == "c" and next_ch in {"e", "i", "y"}:
            out.append("s")
        elif ch == "y":
            out.append("j" if next_ch in _TP_VOWELS else "i")
        else:
            out.append(_SINGLE_CHAR_MAP.get(ch, ""))

    # Collapse immediate duplicate letters (e.g., ll -> l, nn -> n, aa -> a)
    deduped: list[str] = []
    for ch in "".join(out):
        if not deduped or deduped[-1] != ch:
            deduped.append(ch)
    return "".join(deduped)


def _fix_cv(cons: str, vowel: str, is_initial: bool) -> str:
    if not cons:
        return vowel
    cv = cons + vowel
    table = _FORBIDDEN_CV_INIT if is_initial else _FORBIDDEN_CV_CONT
    return table.get(cv, cv)


def _tokiponize_single_word(word: str, tokenizer: TokiPonaTokenizer) -> str:
    mapped = _phonetic_map_word(word)
    if not mapped:
        raise ValueError(f"Cannot tokiponize non-alphabetic name part: {word!r}")

    syllables: list[str] = []
    i = 0
    n = len(mapped)

    while i < n:
        cons_start = i
        while i < n and mapped[i] not in _TP_VOWELS:
            i += 1
        cons = mapped[cons_start:i]

        vow_start = i
        while i < n and mapped[i] in _TP_VOWELS:
            i += 1
        vows = mapped[vow_start:i]

        # Trailing consonants at word end
        if not vows:
            if cons == "n" and syllables and not syllables[-1].endswith("n"):
                syllables[-1] = syllables[-1] + "n"
            elif not syllables:
                c0 = cons[0]
                syllables.append(_fix_cv(c0, "a", is_initial=True))
            break

        # If cluster starts with 'n' after an open syllable and continues with a legal non-nasal
        # consonant (not 'n' or 'm'), attach 'n' as coda of the preceding syllable (e.g. Jan-ko).
        if (
            syllables
            and len(cons) >= 2
            and cons[0] == "n"
            and cons[1] not in {"n", "m"}
            and not syllables[-1].endswith("n")
        ):
            syllables[-1] = syllables[-1] + "n"
            cons = cons[1:]

        # Break any remaining consonant cluster with an epenthetic vowel
        if len(cons) >= 2:
            for extra_c in cons[:-1]:
                ep_v = "i" if extra_c == "s" else vows[0]
                syllables.append(
                    _fix_cv(extra_c, ep_v, is_initial=(len(syllables) == 0))
                )
            cons = cons[-1]

        # Emit primary syllable for the first vowel
        first_v = vows[0]
        if not cons and syllables:
            # Avoid vowel hiatus across syllable boundaries
            prev_v = syllables[-1][-1]
            glide = "j" if prev_v in {"i", "e"} else "w"
            candidate = _fix_cv(glide, first_v, is_initial=False)
            if candidate != first_v:
                syllables.append(candidate)
        else:
            syllables.append(_fix_cv(cons, first_v, is_initial=(len(syllables) == 0)))

        # Resolve remaining vowels in a hiatus cluster (e.g., 'ie' -> 'i-je', 'ua' -> 'u-wa')
        prev_v = first_v
        for extra_v in vows[1:]:
            if extra_v == prev_v:
                continue
            glide = "j" if prev_v in {"i", "e"} else "w"
            if (glide + extra_v) in _FORBIDDEN_CV_CONT:
                # Collapse weak hiatus that would form illegal ji/wo/wu
                continue
            syllables.append(glide + extra_v)
            prev_v = extra_v

    # Enforce no 'nn' or 'nm' across adjacent syllables
    for idx in range(len(syllables) - 1):
        if syllables[idx].endswith("n") and syllables[idx + 1][0] in {"n", "m"}:
            syllables[idx] = syllables[idx][:-1]

    result = "".join(syllables).capitalize()
    tokenizer.syllabify_proper_noun(result)
    return result


def tokiponize_name(
    name: str,
    tokenizer: TokiPonaTokenizer | None = None,
) -> str:
    """Deterministically convert a proper name into a tokenizer-verified Toki Pona proper noun."""
    tok = tokenizer or TokiPonaTokenizer()
    parts = [p for p in re.split(r"[\s\-]+", name.strip()) if p]
    if not parts:
        raise ValueError(f"Proper name must contain at least one letter: {name!r}")
    return " ".join(_tokiponize_single_word(part, tok) for part in parts)


def build_proper_noun_map(
    names: Iterable[str],
    tokenizer: TokiPonaTokenizer | None = None,
) -> dict[str, str]:
    """Build a deterministic {original_name: tokiponized_name} map verified against the tokenizer."""
    tok = tokenizer or TokiPonaTokenizer()
    mapping: dict[str, str] = {}
    for raw in names:
        cleaned = " ".join(raw.split())
        if not cleaned or cleaned in mapping:
            continue
        mapping[cleaned] = tokiponize_name(cleaned, tokenizer=tok)
    return mapping
