"""Guided fairy-tale LLM translation pipeline with Lark CFG validator auto-repair.

Implements Phase 2 (Section 4.2) of PLAN.md:
- 100% static system prompt (maximizing automatic prompt caching) containing the exact
  v1.json lexicon, canonical fairy-tale glossary, grammar/phonotactic rules, and
  validator-checked Toki Pona exemplars.
- Provider-agnostic TranslatorClient protocol + lazy-imported OpenAICompatibleClient
  (OpenAI, OpenRouter, Gemini OpenAI-compat) with cached/prompt/completion token tracking.
- Paragraph-by-paragraph validator gate and auto-repair loop feeding exact Tokenization
  and Lark CFG diagnostics back to the model, plus a tiny back_translate spot-check helper.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, runtime_checkable

from ncmtp.data.dataset import StoryRecord
from ncmtp.tokenizer.tokipona_tokenizer import TokiPonaTokenizer
from ncmtp.tokenizer.validator import TokiPonaValidator

logger = logging.getLogger(__name__)

# Canonical fairy-tale concept glossary: (English concept, strict Toki Pona phrase).
# Every phrase uses only v1.json words and is unit-tested against TokiPonaTokenizer
# and TokiPonaValidator.
FAIRY_TALE_GLOSSARY: tuple[tuple[str, str], ...] = (
    ("king", "jan lawa suli"),
    ("queen", "meli lawa suli"),
    ("prince", "mije lili pi jan lawa"),
    ("princess", "meli lili pi jan lawa"),
    ("servant", "jan pali anpa"),
    ("witch / wizard", "jan usawi"),
    ("fairy / spirit", "kon usawi"),
    ("giant / monster", "monsuta suli"),
    ("dragon", "akesi suli seli"),
    ("wolf", "soweli alasa pimeja"),
    ("fox", "soweli loje sona"),
    ("raven / crow", "waso pimeja"),
    ("magic / spell", "usawi"),
    ("curse", "usawi ike"),
    ("forest / woods", "ma kasi suli"),
    ("castle / palace", "tomo kiwen suli"),
    ("cottage / hut", "tomo lili kasi"),
    ("village", "kulupu tomo lili"),
    ("mountain", "nena ma suli"),
    ("river", "nasin telo"),
    ("flower", "kasi suwi"),
    ("mirror", "ilo jasima"),
    ("crown", "len lawa mani"),
    ("sword", "ilo utala palisa"),
    ("gold / treasure", "kiwen jelo mani"),
    ("potion / medicine", "telo misikeke"),
    ("ring", "sike luka mani"),
    ("key", "ilo open lupa"),
)

# High-quality Toki Pona fairy-tale exemplars: (English source, strict Toki Pona).
# Every exemplar is automatically unit-tested against TokiPonaValidator (mode="prose").
FAIRY_TALE_EXEMPLARS: tuple[tuple[str, str], ...] = (
    (
        (
            "Once upon a time, a young girl named Elena lived near a great forest. "
            "On a tall mountain stood a stone castle where a great king ruled."
        ),
        (
            "tenpo pini suli la, meli lili Elena li lon poka pi ma kasi suli. "
            "tomo kiwen suli li lon nena ma suli. jan lawa suli li lawa e ma ni."
        ),
    ),
    (
        (
            'The witch looked into her magic mirror and said, "Mirror, tell me the truth! '
            'Who is the wisest person in this land?"'
        ),
        (
            "jan usawi li lukin lon ilo jasima usawi ona li toki e ni: "
            '"ilo jasima o, o toki e sona lon tawa mi! jan seme li sona mute lon ma ni?"'
        ),
    ),
    (
        (
            "When night fell, a great fire dragon came out of the dark cave. "
            "The prince and his brave friend took their swords and protected the village."
        ),
        (
            "tenpo pimeja li kama la, akesi suli seli li kama weka tan lupa pimeja. "
            "mije lili pi jan lawa en jan pona wawa ona li lanpan e ilo utala palisa "
            "li awen pona e kulupu tomo lili."
        ),
    ),
    (
        (
            '"I found three sweet fruits by the river," said the clever red fox. '
            '"However, I will not share them with a lazy wolf."'
        ),
        (
            '"mi lukin e kili suwi tu wan lon poka pi nasin telo," soweli loje sona li toki. '
            '"taso, mi pana ala e ona tawa soweli alasa pimeja."'
        ),
    ),
    (
        (
            "Old mother Tomasina brewed a healing potion from forest mushrooms and gave it "
            "to the child. Because of her kindness, everyone lived in peace."
        ),
        (
            "mama majuna Tomasina li pali e telo misikeke tan soko pi ma kasi suli "
            "li pana e ona tawa jan lili. tan pilin pona ona la, jan ale li lon pona."
        ),
    ),
)

BACK_TRANSLATE_SYSTEM_PROMPT = (
    "You are an accurate Toki Pona to English translator. "
    "Translate the given Toki Pona fairy-tale passage into clear, literal English. "
    "Preserve the actual meaning of the Toki Pona text without inventing extra plot details. "
    "Output ONLY the English translation."
)

_CODE_FENCE_RE = re.compile(r"^```(?:[a-zA-Z0-9_-]+)?\s*\n(.*?)\n```$", re.DOTALL)


def _clean_model_output(text: str) -> str:
    cleaned = text.strip()
    match = _CODE_FENCE_RE.match(cleaned)
    if match:
        cleaned = match.group(1).strip()
    return cleaned


def build_system_prompt(tokenizer: TokiPonaTokenizer | None = None) -> str:
    """Build a 100% static system prompt for fairy-tale translation.

    The returned prompt depends strictly on the lexicon manifest and static constants so
    provider-side automatic prompt caching hits across every paragraph and repair turn.
    """
    tok = tokenizer or TokiPonaTokenizer()
    word_list = ", ".join(tok.words)
    glossary_lines = "\n".join(f"- {en} -> {tp}" for en, tp in FAIRY_TALE_GLOSSARY)
    exemplar_blocks = "\n\n".join(
        f"Example {idx}:\nEnglish: {en}\nToki Pona: {tp}"
        for idx, (en, tp) in enumerate(FAIRY_TALE_EXEMPLARS, start=1)
    )

    return (
        "You are an expert literary translator translating world fairy tales and fables "
        "into natural, strictly valid Toki Pona prose.\n"
        "Output ONLY the Toki Pona translation of the target paragraph. Do not include "
        "English explanations, notes, headings, or markdown code fences.\n\n"
        f"ALLOWED LEXICON ({len(tok.words)} lowercase words — use ONLY these words plus "
        "legal tokiponized proper nouns):\n"
        f"{word_list}\n\n"
        "CANONICAL FAIRY-TALE GLOSSARY (use consistently across the story):\n"
        f"{glossary_lines}\n\n"
        "STRICT TOKI PONA GRAMMAR & PHONOTACTIC RULES:\n"
        "1. Bare 'mi' or 'sina' as the sole subject MUST NOT take 'li' ('mi moku.', never "
        "'mi li moku.'). Compound predicates after the first predicate DO use 'li' ('mi moku li lape.').\n"
        "2. All third-person subjects, modified 'mi'/'sina' ('mi mute', 'sina ale'), and "
        "compound subjects ('mi en sina') MUST take 'li' (or 'o').\n"
        "3. Use 'en' ONLY to join subjects with NO commas between items "
        "('soweli en waso en kala', never 'soweli, waso, en kala'); repeat 'e' for multiple "
        "direct objects ('e pan e kili').\n"
        "4. Use 'e' ONLY for direct objects inside predicates, never inside subjects.\n"
        "5. Use 'pi' ONLY after a head word and ONLY before two or more modifiers "
        "('tomo pi telo nasa', never 'tomo pi telo' and never at phrase start).\n"
        "6. Proper nouns (character/place names) MUST be capitalized, MUST follow a head noun "
        "('jan Elena', 'ma Elopa', never bare 'Elena'), and MUST obey Toki Pona phonotactics: "
        "only letters a e i o u j k l m n p s t w (replace r -> l, e.g., Momotaro -> Momotalo); "
        "syllables (C)V(n); NO ji, ti, wo, wu (never Momotawo); NO nn or nm; NO adjacent vowels.\n"
        "7. NEVER use digits (0-9). Express numbers with Toki Pona words ('wan', 'tu', 'tu wan', "
        "'luka', 'mute', 'ale').\n"
        '8. Use ONLY ASCII punctuation from: . , : ? ! " ( ) - ; and keep all double quotes '
        '"..." (or te ... to) and parentheses balanced. End independent sentences with . ! ? or ; '
        "— NEVER join two independent clauses with a comma splice. Do NOT use apostrophes, curly "
        "quotes, em-dashes, or ellipses (...).\n"
        "9. Keep sentences idiomatic and varied; never repeat the same phrase in a loop.\n\n"
        "VERIFIED FAIRY-TALE EXAMPLES:\n"
        f"{exemplar_blocks}"
    )


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, other: TokenUsage) -> None:
        self.prompt_tokens += other.prompt_tokens
        self.cached_tokens += other.cached_tokens
        self.completion_tokens += other.completion_tokens


@dataclass
class LLMResponse:
    text: str
    usage: TokenUsage = field(default_factory=TokenUsage)


@runtime_checkable
class TranslatorClient(Protocol):
    def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float | None = 0.2,
        max_tokens: int | None = None,
    ) -> LLMResponse: ...


def _resolve_api_key(api_key: str | None, api_key_env: str) -> str:
    if api_key:
        return api_key
    env_val = os.environ.get(api_key_env)
    if env_val:
        return env_val
    try:
        from google.colab import userdata  # type: ignore[import-not-found]
    except ImportError:
        userdata = None

    if userdata is not None:
        colab_errors = (
            getattr(userdata, "SecretNotFoundError", LookupError),
            getattr(userdata, "NotebookAccessError", PermissionError),
            getattr(userdata, "TimeoutException", TimeoutError),
            RuntimeError,
            OSError,
        )
        try:
            secret_val = userdata.get(api_key_env)
        except colab_errors as exc:
            logger.debug("Colab userdata lookup failed for %s: %s", api_key_env, exc)
        else:
            if secret_val:
                return str(secret_val)
    raise ValueError(
        f"Missing API key: set environment variable {api_key_env!r} "
        "(or add it to Colab Secrets) before calling OpenAICompatibleClient."
    )


def _get_field(obj: Any, name: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _extract_usage(raw_usage: Any) -> TokenUsage:
    if raw_usage is None:
        return TokenUsage()
    prompt_tokens = int(_get_field(raw_usage, "prompt_tokens") or 0)
    completion_tokens = int(_get_field(raw_usage, "completion_tokens") or 0)
    details = _get_field(raw_usage, "prompt_tokens_details")
    cached_tokens = int(_get_field(details, "cached_tokens") or 0) if details else 0
    return TokenUsage(
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=completion_tokens,
    )


class OpenAICompatibleClient:
    """Provider-agnostic OpenAI-compatible chat client with lazy SDK import & token tracking.

    Works with OpenAI (`gpt-4.1-mini`, `gpt-5-mini`), OpenRouter, or Gemini's OpenAI-compat
    endpoint by configuring `model`, `base_url`, and `api_key_env`.
    """

    def __init__(
        self,
        model: str = "gpt-4.1-mini",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float | None = 60.0,
        use_max_completion_tokens: bool = False,
        extra_body: dict[str, Any] | None = None,
    ):
        self.model = model
        self._api_key = api_key
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.use_max_completion_tokens = use_max_completion_tokens
        self.extra_body = dict(extra_body) if extra_body else None
        self.usage = TokenUsage()
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from openai import OpenAI  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "The 'openai' package is required for OpenAICompatibleClient. "
                    "Install it with `pip install 'ncmtp[data]'` or `pip install openai`."
                ) from exc
            resolved_key = _resolve_api_key(self._api_key, self.api_key_env)
            kwargs: dict[str, Any] = {"api_key": resolved_key}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            if self.timeout is not None:
                kwargs["timeout"] = self.timeout
            self._client = OpenAI(**kwargs)
        return self._client

    def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float | None = 0.2,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        client = self._get_client()
        req: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
        }
        if temperature is not None:
            req["temperature"] = temperature
        if max_tokens is not None:
            key = (
                "max_completion_tokens"
                if self.use_max_completion_tokens
                else "max_tokens"
            )
            req[key] = max_tokens
        if self.extra_body:
            req["extra_body"] = self.extra_body

        completion = client.chat.completions.create(**req)
        text = completion.choices[0].message.content or ""
        call_usage = _extract_usage(getattr(completion, "usage", None))
        self.usage.add(call_usage)
        return LLMResponse(text=text, usage=call_usage)


@dataclass
class ParagraphTranslation:
    source_text: str
    toki_pona_text: str | None
    valid: bool
    attempts: int
    first_pass_valid: bool
    errors: list[str] = field(default_factory=list)
    token_count: int = 0
    usage: TokenUsage = field(default_factory=TokenUsage)


@dataclass
class TranslationStats:
    total_paragraphs: int = 0
    first_pass_valid: int = 0
    repaired_valid: int = 0
    failed_paragraphs: int = 0
    total_attempts: int = 0
    total_toki_pona_tokens: int = 0
    usage: TokenUsage = field(default_factory=TokenUsage)

    @property
    def valid_paragraphs(self) -> int:
        return self.first_pass_valid + self.repaired_valid

    @property
    def first_pass_rate(self) -> float:
        if self.total_paragraphs == 0:
            return 0.0
        return self.first_pass_valid / self.total_paragraphs

    @property
    def post_repair_rate(self) -> float:
        if self.total_paragraphs == 0:
            return 0.0
        return self.valid_paragraphs / self.total_paragraphs

    def record(self, result: ParagraphTranslation) -> None:
        self.total_paragraphs += 1
        self.total_attempts += result.attempts
        self.usage.add(result.usage)
        if result.valid:
            if result.first_pass_valid:
                self.first_pass_valid += 1
            else:
                self.repaired_valid += 1
            self.total_toki_pona_tokens += result.token_count
        else:
            self.failed_paragraphs += 1

    def merge(self, other: TranslationStats) -> None:
        self.total_paragraphs += other.total_paragraphs
        self.first_pass_valid += other.first_pass_valid
        self.repaired_valid += other.repaired_valid
        self.failed_paragraphs += other.failed_paragraphs
        self.total_attempts += other.total_attempts
        self.total_toki_pona_tokens += other.total_toki_pona_tokens
        self.usage.add(other.usage)


@dataclass
class StoryTranslationResult:
    record: StoryRecord
    paragraphs: list[ParagraphTranslation]
    stats: TranslationStats
    dropped_indices: list[int] = field(default_factory=list)


def _build_user_prompt(
    source_paragraph: str,
    previous_source: str | None = None,
    previous_toki_pona: str | None = None,
    proper_noun_map: Mapping[str, str] | None = None,
) -> str:
    sections: list[str] = []
    if proper_noun_map:
        noun_lines = [
            "STORY PROPER-NOUN MAP (use these exact tokiponized names consistently):"
        ]
        for orig, tp_name in proper_noun_map.items():
            noun_lines.append(f"- {orig} -> {tp_name}")
        sections.append("\n".join(noun_lines))
    if previous_source or previous_toki_pona:
        ctx_lines = [
            (
                "PREVIOUS PARAGRAPH CONTEXT (for character name & continuity consistency ONLY; "
                "do NOT re-translate):"
            )
        ]
        if previous_source:
            ctx_lines.append(f"English: {previous_source.strip()}")
        if previous_toki_pona:
            ctx_lines.append(f"Toki Pona: {previous_toki_pona.strip()}")
        sections.append("\n".join(ctx_lines))
    sections.append(
        "Translate the following paragraph into strictly valid Toki Pona:\n"
        f"{source_paragraph.strip()}"
    )
    return "\n\n".join(sections)


def _build_repair_prompt(errors: Sequence[str]) -> str:
    diag_lines = "\n".join(f"- {err}" for err in errors)
    return (
        "Your Toki Pona translation failed strict validation with these exact diagnostics:\n"
        f"{diag_lines}\n\n"
        "Fix every reported issue while preserving the original meaning and allowed lexicon. "
        "Output ONLY the corrected Toki Pona paragraph."
    )


def translate_paragraph_with_repair(
    source_paragraph: str,
    client: TranslatorClient,
    validator: TokiPonaValidator,
    *,
    system_prompt: str | None = None,
    previous_source: str | None = None,
    previous_toki_pona: str | None = None,
    proper_noun_map: Mapping[str, str] | None = None,
    max_retries: int = 2,
    temperature: float | None = 0.2,
    max_tokens: int | None = None,
    mode: str = "prose",
) -> ParagraphTranslation:
    """Translate one source paragraph and auto-repair validator failures up to max_retries."""
    if max_retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {max_retries}")
    cleaned_source = source_paragraph.strip()
    if not cleaned_source:
        raise ValueError("source_paragraph must be non-empty")

    sys_prompt = (
        system_prompt
        if system_prompt is not None
        else build_system_prompt(validator.tokenizer)
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": _build_user_prompt(
                cleaned_source,
                previous_source=previous_source,
                previous_toki_pona=previous_toki_pona,
                proper_noun_map=proper_noun_map,
            ),
        },
    ]

    total_usage = TokenUsage()
    last_errors: list[str] = []

    for attempt in range(1, max_retries + 2):
        response = client.complete(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        total_usage.add(response.usage)
        candidate = _clean_model_output(response.text)
        val = validator.validate(candidate, mode=mode)

        if val.valid:
            return ParagraphTranslation(
                source_text=cleaned_source,
                toki_pona_text=val.normalized_text,
                valid=True,
                attempts=attempt,
                first_pass_valid=(attempt == 1),
                errors=[],
                token_count=val.token_count,
                usage=total_usage,
            )

        last_errors = list(val.errors)
        if attempt <= max_retries:
            messages.append({"role": "assistant", "content": candidate})
            messages.append(
                {"role": "user", "content": _build_repair_prompt(last_errors)}
            )

    return ParagraphTranslation(
        source_text=cleaned_source,
        toki_pona_text=None,
        valid=False,
        attempts=max_retries + 1,
        first_pass_valid=False,
        errors=last_errors,
        token_count=0,
        usage=total_usage,
    )


def translate_story(
    record: StoryRecord,
    client: TranslatorClient,
    validator: TokiPonaValidator,
    *,
    system_prompt: str | None = None,
    max_retries: int = 2,
    use_previous_context: bool = True,
    temperature: float | None = 0.2,
    max_tokens: int | None = None,
    mode: str = "prose",
) -> StoryTranslationResult:
    """Translate a StoryRecord paragraph-by-paragraph with validator auto-repair.

    Returns a new StoryRecord populated with validated toki_pona_paragraphs and exact
    token_count, along with per-paragraph results, TranslationStats, and dropped indices.
    """
    record.validate_metadata()
    sys_prompt = (
        system_prompt
        if system_prompt is not None
        else build_system_prompt(validator.tokenizer)
    )

    stats = TranslationStats()
    paragraphs: list[ParagraphTranslation] = []
    tp_paragraphs: list[str] = []
    dropped_indices: list[int] = []

    prev_source: str | None = None
    prev_tp: str | None = None
    input_paragraphs = record.translation_input_paragraphs()
    noun_map = record.proper_noun_map or None

    for idx, src_para in enumerate(input_paragraphs):
        if not src_para.strip():
            dropped_indices.append(idx)
            continue
        res = translate_paragraph_with_repair(
            src_para,
            client,
            validator,
            system_prompt=sys_prompt,
            previous_source=prev_source if use_previous_context else None,
            previous_toki_pona=prev_tp if use_previous_context else None,
            proper_noun_map=noun_map,
            max_retries=max_retries,
            temperature=temperature,
            max_tokens=max_tokens,
            mode=mode,
        )
        paragraphs.append(res)
        stats.record(res)
        if res.valid and res.toki_pona_text is not None:
            tp_paragraphs.append(res.toki_pona_text)
            prev_source = res.source_text
            prev_tp = res.toki_pona_text
        else:
            dropped_indices.append(idx)

    joined_tp = "\n".join(tp_paragraphs)
    token_count = len(validator.tokenizer.encode(joined_tp)) if joined_tp else 0
    model_name = getattr(client, "model", "") or record.translator_model

    translated_record = replace(
        record,
        source_paragraphs=list(record.source_paragraphs),
        modern_english_paragraphs=list(record.modern_english_paragraphs),
        toki_pona_paragraphs=tp_paragraphs,
        dropped_paragraph_indices=list(dropped_indices),
        proper_noun_map=dict(record.proper_noun_map),
        translator_model=str(model_name),
        token_count=token_count,
    )
    return StoryTranslationResult(
        record=translated_record,
        paragraphs=paragraphs,
        stats=stats,
        dropped_indices=dropped_indices,
    )


def back_translate(
    toki_pona_text: str,
    client: TranslatorClient,
    *,
    temperature: float | None = 0.0,
    max_tokens: int | None = None,
) -> LLMResponse:
    """Translate Toki Pona back to English for 2-5% semantic spot-checks (PLAN.md Section 4.2)."""
    cleaned = toki_pona_text.strip()
    if not cleaned:
        raise ValueError("toki_pona_text must be non-empty")
    messages = [
        {"role": "system", "content": BACK_TRANSLATE_SYSTEM_PROMPT},
        {"role": "user", "content": cleaned},
    ]
    response = client.complete(
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return LLMResponse(text=_clean_model_output(response.text), usage=response.usage)
