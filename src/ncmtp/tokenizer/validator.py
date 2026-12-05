"""Deterministic Toki Pona phonotactic, grammatical, and degeneracy validator.

Used across:
- Phase 2: LLM fairy-tale translation verification and auto-repair.
- Phase 5: Action schema and environment telemetry verification.
- Phase 7: Preference optimization quality filtering.
- Phase 8: Evolved agent wiretap fitness gating (anti-steganography / anti-drift).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from ncmtp.tokenizer.tokipona_tokenizer import TokiPonaTokenizer


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)
    normalized_text: str = ""
    token_count: int = 0


class TokiPonaValidator:
    """Rigorous rule-based Toki Pona validator."""

    def __init__(self, tokenizer: Optional[TokiPonaTokenizer] = None):
        self.tokenizer = tokenizer or TokiPonaTokenizer()

    def normalize(self, text: str) -> str:
        """Strip redundant whitespace while preserving valid punctuation and newlines."""
        lines = []
        for line in text.split("\n"):
            # Collapse multiple spaces
            line = re.sub(r"[ \t]+", " ", line).strip()
            if line:
                lines.append(line)
        return "\n".join(lines)

    def validate(self, text: str, max_repeat_ngram: int = 3) -> ValidationResult:
        """Run complete validation suite on input text.

        Checks:
        1. Non-empty text.
        2. Strict tokenizer pass (lexicon + proper-noun phonotactics + supported chars).
        3. Lossless decode round-trip match.
        4. Standard Toki Pona grammar rules:
           - 'mi li' / 'sina li' subject rule
           - Bare 'pi' rule (pi followed by only 1 modifier before particle/end)
           - Consecutive particle errors (li li, e e, pi pi, etc.)
           - Dangling particles before punctuation
        5. Degenerate n-gram repetition detection.
        """
        errors: list[str] = []
        norm_text = self.normalize(text)

        if not norm_text:
            return ValidationResult(valid=False, errors=["Text is empty."])

        # 1. Phonotactics & Tokenization
        try:
            tokens = self.tokenizer.tokenize_raw(norm_text)
            ids = self.tokenizer.encode(norm_text)
        except ValueError as e:
            return ValidationResult(valid=False, errors=[f"Tokenization error: {e}"], normalized_text=norm_text)

        # 2. Lossless Roundtrip Invariant
        decoded = self.tokenizer.decode(ids)
        if decoded != norm_text:
            errors.append(f"Decode mismatch: decoded {decoded!r} != normalized {norm_text!r}")

        # 3. Grammatical & Structural Checks
        # Filter content/particle words (ignoring syllables and punctuation) for syntactic parsing
        words_only: list[str] = []
        for t in tokens:
            if t in {".", ",", ":", "?", "!", '"', "(", ")", "-", ";", "\n"}:
                words_only.append(t)  # Keep sentence boundaries
            elif not t.startswith("##") and not t[0].isupper():
                words_only.append(t)  # Toki Pona common word
            elif t[0].isupper():
                words_only.append("PROPER_NOUN")

        # A. Check for 'mi li' and 'sina li' (forbidden when sole subject)
        for i in range(len(words_only) - 1):
            curr, nxt = words_only[i], words_only[i + 1]
            if curr in ("mi", "sina") and nxt == "li":
                # Check if preceding token was start of sentence or punctuation
                if i == 0 or words_only[i - 1] in {".", "!", "?", ":", "\n", '"', "("}:
                    errors.append(f"Grammar error: '{curr} li' is invalid; sole subject '{curr}' forbids 'li'.")

        # B. Check for consecutive particles
        particles = {"li", "e", "pi", "la", "o", "en", "anu"}
        for i in range(len(words_only) - 1):
            curr, nxt = words_only[i], words_only[i + 1]
            if curr in particles and nxt in particles:
                errors.append(f"Grammar error: Consecutive particles '{curr} {nxt}'.")

        # C. Check for dangling particles right before sentence boundary
        boundary_punct = {".", "!", "?", ";", "\n"}
        for i in range(len(words_only) - 1):
            curr, nxt = words_only[i], words_only[i + 1]
            if curr in {"li", "e", "pi", "la", "en"} and nxt in boundary_punct:
                errors.append(f"Grammar error: Dangling particle '{curr}' before punctuation '{nxt}'.")

        # D. Check for bare 'pi' (must be followed by at least two modifier tokens before particle/end)
        for i, w in enumerate(words_only):
            if w == "pi":
                # Count modifier tokens following pi until next particle or punctuation
                followers: list[str] = []
                for j in range(i + 1, len(words_only)):
                    following_tok = words_only[j]
                    if following_tok in particles or following_tok in {".", ",", ":", "?", "!", ";", "\n", '"', ")"}:
                        break
                    followers.append(following_tok)
                if len(followers) < 2:
                    phrase = " ".join(followers) if followers else "<none>"
                    errors.append(
                        f"Grammar error: Bare 'pi' followed by only {len(followers)} word(s) ({phrase!r}); "
                        "'pi' requires at least 2 modifier words."
                    )

        # 4. Degenerate n-gram Repetition Detection
        # Check unigram, bigram, and trigram excessive repetitions
        content_words = [w for w in words_only if w not in boundary_punct and w != '"']
        for n in range(1, 4):
            if len(content_words) >= n * (max_repeat_ngram + 2):
                for i in range(len(content_words) - n * (max_repeat_ngram + 1) + 1):
                    target_gram = content_words[i : i + n]
                    repeats = 1
                    pos = i + n
                    while pos + n <= len(content_words) and content_words[pos : pos + n] == target_gram:
                        repeats += 1
                        pos += n
                    if repeats > max_repeat_ngram:
                        rep_str = " ".join(target_gram)
                        errors.append(f"Degeneracy error: n-gram {rep_str!r} repeated {repeats} times consecutively.")
                        break

        is_valid = len(errors) == 0
        return ValidationResult(
            valid=is_valid,
            errors=errors,
            normalized_text=norm_text,
            token_count=len(ids),
        )
