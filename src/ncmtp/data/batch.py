"""English modernization pass and OpenAI Batch API driver for fairy-tale translation.

Implements Session 4D Step 4D-3 from PLAN.md (Sections 4.1 & 4.2):
- 100% static modernization system prompt converting archaic English and non-English
  public-domain scans (e.g., 19th-century Slovak Dobšinský OCR) into clean, natural
  contemporary English (`StoryRecord.modern_english_paragraphs`).
- Synchronous `modernize_story()` helper for small 3-5 tale faithfulness spot-checks.
- Deterministic OpenAI Batch API JSONL request builders (with automatic 40k-request
  sharding for Preset S/M corpora) for both modernization and Toki Pona translation.
- Multi-round `TokiPonaValidator` CFG auto-repair loop over Batch API outputs, feeding
  exact tokenization & Lark diagnostics into subsequent repair rounds while keeping
  the 100% static system prompt for automatic prompt caching.
- Lazy-imported `OpenAIBatchDriver` wrapping file upload, batch submission, polling,
  and output/error JSONL downloads without requiring network access for offline tests.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ncmtp.data.clean import normalize_typography
from ncmtp.data.dataset import StoryRecord
from ncmtp.data.translate import (
    TokenUsage,
    TranslationStats,
    TranslatorClient,
    _build_repair_prompt,
    _build_user_prompt,
    _clean_model_output,
    _extract_usage,
    _resolve_api_key,
    build_system_prompt,
)
from ncmtp.tokenizer.validator import TokiPonaValidator

BATCH_ENDPOINT = "/v1/chat/completions"
DEFAULT_MAX_REQUESTS_PER_FILE = 40_000

_LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "sk": "Slovak",
    "cs": "Czech",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "no": "Norwegian",
    "ja": "Japanese",
    "zh": "Chinese",
}

_TERMINAL_BATCH_STATUSES: frozenset[str] = frozenset(
    {"completed", "failed", "expired", "cancelled"}
)


def build_modernize_system_prompt() -> str:
    """Build a 100% static system prompt for modernizing/unifying fairy-tale paragraphs.

    Depends on no per-story variables so OpenAI automatic prompt caching hits across
    every paragraph of every source collection (English and non-English alike).
    """
    return (
        "You are an expert literary editor preparing public-domain world fairy tales and "
        "fables for a clean modern English corpus and downstream Toki Pona translation.\n"
        "Rewrite (or translate into English if the source is in another language, such as "
        "19th-century Slovak) the target paragraph into clear, natural, contemporary English.\n\n"
        "STRICT EDITORIAL RULES:\n"
        "1. Preserve every plot event, character action, emotional nuance, and dialogue meaning "
        "faithfully. Do NOT add new plot details, morals, or modern slang.\n"
        "2. Replace archaic English phrasing (e.g., 'quoth he', 'prithee', 'betook himself', "
        "'thee/thou', 'wherefore') with crisp, natural modern English.\n"
        "3. When the source comes from a historical OCR scan (e.g., 19th-century Slovak "
        "folklore), silently repair obvious OCR character errors from context while keeping "
        "the authentic folkloric meaning.\n"
        "4. Preserve character and place names consistently (using clean standard Latin "
        "spelling without stray OCR artifacts).\n"
        "5. Output ONLY a single clean paragraph in modern English using plain ASCII "
        'punctuation (. , : ; ? ! " \' -). Do NOT include headings, commentary, notes, '
        "bullet points, or markdown code fences."
    )


def build_modernize_user_prompt(
    source_paragraph: str,
    *,
    source_language: str = "en",
    title: str | None = None,
    previous_source: str | None = None,
) -> str:
    """Build the per-paragraph user message for modernization/translation to modern English."""
    lang_code = source_language.strip().lower() or "en"
    lang_label = _LANGUAGE_NAMES.get(lang_code, lang_code)
    sections: list[str] = []

    meta_parts = [f"Source language: {lang_label} ({lang_code})"]
    if title:
        meta_parts.append(f"Story title: {title.strip()}")
    sections.append(" | ".join(meta_parts))

    if previous_source and previous_source.strip():
        sections.append(
            "PREVIOUS PARAGRAPH CONTEXT (for name/pronoun continuity ONLY; do NOT rewrite):\n"
            f"{previous_source.strip()}"
        )

    action = (
        "Rewrite the following paragraph into clear, natural modern English:"
        if lang_code == "en"
        else f"Translate and modernize the following {lang_label} paragraph into clear, natural modern English:"
    )
    sections.append(f"{action}\n{source_paragraph.strip()}")
    return "\n\n".join(sections)


@dataclass
class StoryModernizationResult:
    record: StoryRecord
    usage: TokenUsage = field(default_factory=TokenUsage)


def modernize_story(
    record: StoryRecord,
    client: TranslatorClient,
    *,
    system_prompt: str | None = None,
    use_previous_context: bool = True,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> StoryModernizationResult:
    """Synchronously modernize one StoryRecord's paragraphs for quick 3-5 tale spot-checks."""
    record.validate_metadata()
    sys_prompt = (
        system_prompt if system_prompt is not None else build_modernize_system_prompt()
    )
    usage = TokenUsage()
    modern_paras: list[str] = []
    prev_src: str | None = None

    for para in record.source_paragraphs:
        cleaned_src = para.strip()
        if not cleaned_src:
            modern_paras.append("")
            continue
        messages = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": build_modernize_user_prompt(
                    cleaned_src,
                    source_language=record.source_language,
                    title=record.title,
                    previous_source=prev_src if use_previous_context else None,
                ),
            },
        ]
        resp = client.complete(messages, temperature=temperature, max_tokens=max_tokens)
        usage.add(resp.usage)
        mod_text = " ".join(normalize_typography(_clean_model_output(resp.text)).split())
        modern_paras.append(mod_text)
        prev_src = cleaned_src

    updated = replace(
        record,
        source_paragraphs=list(record.source_paragraphs),
        modern_english_paragraphs=modern_paras,
        toki_pona_paragraphs=list(record.toki_pona_paragraphs),
        dropped_paragraph_indices=list(record.dropped_paragraph_indices),
        proper_noun_map=dict(record.proper_noun_map),
    )
    updated.validate_metadata()
    return StoryModernizationResult(record=updated, usage=usage)


def make_custom_id(
    stage: str,
    story_id: str,
    para_idx: int,
    round_idx: int = 0,
) -> str:
    """Create a deterministic OpenAI Batch API custom_id for a single paragraph."""
    if not stage or "::" in stage:
        raise ValueError(f"Invalid batch stage name: {stage!r}")
    if not story_id or "::" in story_id:
        raise ValueError(f"Invalid story_id for batch custom_id: {story_id!r}")
    if para_idx < 0 or round_idx < 0:
        raise ValueError(
            f"para_idx and round_idx must be >= 0, got ({para_idx}, {round_idx})"
        )
    return f"{stage}::{story_id}::p{para_idx:04d}::r{round_idx}"


def parse_custom_id(custom_id: str) -> tuple[str, str, int, int]:
    """Parse a custom_id created by make_custom_id into (stage, story_id, para_idx, round_idx)."""
    parts = custom_id.split("::")
    if len(parts) != 4 or not parts[2].startswith("p") or not parts[3].startswith("r"):
        raise ValueError(f"Malformed batch custom_id: {custom_id!r}")
    stage, story_id = parts[0], parts[1]
    try:
        para_idx = int(parts[2][1:])
        round_idx = int(parts[3][1:])
    except ValueError as exc:
        raise ValueError(f"Malformed batch custom_id indices: {custom_id!r}") from exc
    return stage, story_id, para_idx, round_idx


def build_chat_batch_request(
    custom_id: str,
    model: str,
    messages: Sequence[dict[str, str]],
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    use_max_completion_tokens: bool | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Build one OpenAI Batch API `/v1/chat/completions` JSONL request object."""
    body: dict[str, Any] = {
        "model": model,
        "messages": [dict(m) for m in messages],
    }
    if temperature is not None:
        body["temperature"] = temperature
    if max_tokens is not None:
        use_mct = (
            use_max_completion_tokens
            if use_max_completion_tokens is not None
            else (not model.startswith("gpt-4"))
        )
        body["max_completion_tokens" if use_mct else "max_tokens"] = max_tokens
    if reasoning_effort and not model.startswith("gpt-4"):
        body["reasoning_effort"] = reasoning_effort

    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": BATCH_ENDPOINT,
        "body": body,
    }


def write_batch_jsonl(
    requests: Sequence[Mapping[str, Any]],
    output_path: str | Path,
    *,
    max_requests_per_file: int = DEFAULT_MAX_REQUESTS_PER_FILE,
) -> list[Path]:
    """Write Batch API requests to one or more UTF-8 JSONL files respecting OpenAI size caps."""
    if max_requests_per_file < 1:
        raise ValueError(
            f"max_requests_per_file must be >= 1, got {max_requests_per_file}"
        )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if not requests:
        out.write_text("", encoding="utf-8")
        return [out]

    if len(requests) <= max_requests_per_file:
        with out.open("w", encoding="utf-8") as f:
            for item in requests:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        return [out]

    written: list[Path] = []
    suffix = out.suffix or ".jsonl"
    stem = out.stem
    for part_idx, start in enumerate(range(0, len(requests), max_requests_per_file)):
        part_path = out.with_name(f"{stem}_part{part_idx:03d}{suffix}")
        with part_path.open("w", encoding="utf-8") as f:
            for item in requests[start : start + max_requests_per_file]:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        written.append(part_path)
    return written


@dataclass
class BatchResponseItem:
    custom_id: str
    text: str | None
    usage: TokenUsage = field(default_factory=TokenUsage)
    error: str | None = None
    status_code: int = 200


def parse_batch_output_jsonl(
    paths: str | Path | Sequence[str | Path],
) -> tuple[dict[str, BatchResponseItem], TokenUsage]:
    """Parse one or more OpenAI Batch API output/error JSONL files into indexed responses."""
    path_list = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    items: dict[str, BatchResponseItem] = {}
    total_usage = TokenUsage()

    for path in path_list:
        if not path.is_file():
            raise FileNotFoundError(f"Batch output JSONL not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                cid = str(row["custom_id"])
                err_obj = row.get("error")
                resp_obj = row.get("response") or {}
                status_code = int(resp_obj.get("status_code") or (500 if err_obj else 200))

                if err_obj is not None or status_code >= 400:
                    err_msg = (
                        json.dumps(err_obj, ensure_ascii=False)
                        if err_obj is not None
                        else f"HTTP {status_code}: {resp_obj.get('body')}"
                    )
                    items[cid] = BatchResponseItem(
                        custom_id=cid,
                        text=None,
                        usage=TokenUsage(),
                        error=err_msg,
                        status_code=status_code,
                    )
                    continue

                body = resp_obj.get("body") or {}
                choices = body.get("choices") or []
                content = ""
                if choices:
                    msg = choices[0].get("message") or {}
                    content = msg.get("content") or ""
                usage = _extract_usage(body.get("usage"))
                total_usage.add(usage)
                items[cid] = BatchResponseItem(
                    custom_id=cid,
                    text=content,
                    usage=usage,
                    error=None,
                    status_code=status_code,
                )

    return items, total_usage


def build_modernize_batch_requests(
    records: Sequence[StoryRecord],
    *,
    model: str = "gpt-6-luna",
    system_prompt: str | None = None,
    use_previous_context: bool = True,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = "low",
) -> list[dict[str, Any]]:
    """Build Batch API requests to modernize every source paragraph across records."""
    sys_prompt = (
        system_prompt if system_prompt is not None else build_modernize_system_prompt()
    )
    requests: list[dict[str, Any]] = []

    for rec in records:
        rec.validate_metadata()
        prev_src: str | None = None
        for idx, para in enumerate(rec.source_paragraphs):
            cleaned = para.strip()
            if not cleaned:
                continue
            cid = make_custom_id("mod", rec.story_id, idx, round_idx=0)
            messages = [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": build_modernize_user_prompt(
                        cleaned,
                        source_language=rec.source_language,
                        title=rec.title,
                        previous_source=prev_src if use_previous_context else None,
                    ),
                },
            ]
            requests.append(
                build_chat_batch_request(
                    cid,
                    model,
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                )
            )
            prev_src = cleaned

    return requests


def write_modernize_batch_requests(
    records: Sequence[StoryRecord],
    output_path: str | Path,
    *,
    model: str = "gpt-6-luna",
    system_prompt: str | None = None,
    use_previous_context: bool = True,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = "low",
    max_requests_per_file: int = DEFAULT_MAX_REQUESTS_PER_FILE,
) -> tuple[list[Path], int]:
    """Generate and write modernization Batch API JSONL file(s), returning (paths, count)."""
    reqs = build_modernize_batch_requests(
        records,
        model=model,
        system_prompt=system_prompt,
        use_previous_context=use_previous_context,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
    )
    paths = write_batch_jsonl(
        reqs, output_path, max_requests_per_file=max_requests_per_file
    )
    return paths, len(reqs)


@dataclass
class ModernizationBatchSummary:
    total_paragraphs: int = 0
    modernized_paragraphs: int = 0
    failed_paragraphs: int = 0
    usage: TokenUsage = field(default_factory=TokenUsage)
    failed_ids: list[str] = field(default_factory=list)


def apply_modernize_batch_results(
    records: Sequence[StoryRecord],
    output_jsonl_paths: str | Path | Sequence[str | Path],
    *,
    fallback_to_source_on_error: bool = False,
) -> tuple[list[StoryRecord], ModernizationBatchSummary]:
    """Merge modernization Batch API outputs into StoryRecord.modern_english_paragraphs."""
    responses, usage = parse_batch_output_jsonl(output_jsonl_paths)
    summary = ModernizationBatchSummary(usage=usage)
    updated_records: list[StoryRecord] = []

    for rec in records:
        mod_paras: list[str] = []
        story_ok = True
        for idx, src_para in enumerate(rec.source_paragraphs):
            cleaned_src = src_para.strip()
            if not cleaned_src:
                mod_paras.append("")
                continue
            summary.total_paragraphs += 1
            cid = make_custom_id("mod", rec.story_id, idx, round_idx=0)
            item = responses.get(cid)
            if item is not None and item.error is None and item.text and item.text.strip():
                mod_text = " ".join(
                    normalize_typography(_clean_model_output(item.text)).split()
                )
                mod_paras.append(mod_text)
                summary.modernized_paragraphs += 1
            else:
                summary.failed_paragraphs += 1
                summary.failed_ids.append(cid)
                if fallback_to_source_on_error:
                    mod_paras.append(cleaned_src)
                else:
                    story_ok = False
                    mod_paras.append("")

        if story_ok or fallback_to_source_on_error:
            updated = replace(
                rec,
                source_paragraphs=list(rec.source_paragraphs),
                modern_english_paragraphs=mod_paras,
                toki_pona_paragraphs=list(rec.toki_pona_paragraphs),
                dropped_paragraph_indices=list(rec.dropped_paragraph_indices),
                proper_noun_map=dict(rec.proper_noun_map),
            )
            updated.validate_metadata()
            updated_records.append(updated)
        else:
            # Leave modern_english_paragraphs empty on incomplete stories so callers can retry
            updated_records.append(replace(rec))

    return updated_records, summary


@dataclass
class ParagraphBatchState:
    """Tracks multi-round Batch API translation + CFG validator repair state per paragraph."""

    story_id: str
    para_idx: int
    source_text: str
    messages: list[dict[str, str]]
    valid: bool = False
    first_pass_valid: bool = False
    toki_pona_text: str | None = None
    token_count: int = 0
    attempts: int = 0
    errors: list[str] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)


def build_translate_batch_requests(
    records: Sequence[StoryRecord],
    *,
    model: str = "gpt-6-luna",
    system_prompt: str | None = None,
    use_previous_context: bool = True,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = "low",
) -> tuple[list[dict[str, Any]], dict[tuple[str, int], ParagraphBatchState]]:
    """Build Round-0 Toki Pona translation Batch API requests and initial paragraph states."""
    sys_prompt = (
        system_prompt if system_prompt is not None else build_system_prompt()
    )
    requests: list[dict[str, Any]] = []
    states: dict[tuple[str, int], ParagraphBatchState] = {}

    for rec in records:
        rec.validate_metadata()
        inputs = rec.translation_input_paragraphs()
        noun_map = rec.proper_noun_map or None
        prev_src: str | None = None

        for idx, para in enumerate(inputs):
            cleaned = para.strip()
            if not cleaned:
                continue
            messages = [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": _build_user_prompt(
                        cleaned,
                        previous_source=prev_src if use_previous_context else None,
                        previous_toki_pona=None,
                        proper_noun_map=noun_map,
                    ),
                },
            ]
            cid = make_custom_id("tp", rec.story_id, idx, round_idx=0)
            requests.append(
                build_chat_batch_request(
                    cid,
                    model,
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                )
            )
            states[(rec.story_id, idx)] = ParagraphBatchState(
                story_id=rec.story_id,
                para_idx=idx,
                source_text=cleaned,
                messages=messages,
            )
            prev_src = cleaned

    return requests, states


def write_translate_batch_requests(
    records: Sequence[StoryRecord],
    output_path: str | Path,
    *,
    model: str = "gpt-6-luna",
    system_prompt: str | None = None,
    use_previous_context: bool = True,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = "low",
    max_requests_per_file: int = DEFAULT_MAX_REQUESTS_PER_FILE,
) -> tuple[list[Path], dict[tuple[str, int], ParagraphBatchState]]:
    """Write Round-0 Toki Pona translation Batch API JSONL file(s) and return tracking state."""
    reqs, states = build_translate_batch_requests(
        records,
        model=model,
        system_prompt=system_prompt,
        use_previous_context=use_previous_context,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
    )
    paths = write_batch_jsonl(
        reqs, output_path, max_requests_per_file=max_requests_per_file
    )
    return paths, states


def process_translate_batch_round(
    states: dict[tuple[str, int], ParagraphBatchState],
    output_jsonl_paths: str | Path | Sequence[str | Path],
    validator: TokiPonaValidator,
    *,
    round_idx: int,
    model: str,
    max_retries: int = 2,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = "low",
    mode: str = "prose",
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Validate one round of Batch API Toki Pona outputs and build next-round repair requests.

    Mutates `states` in place to record validated paragraphs, token counts, usage, and
    conversation history for any paragraphs needing repair in `round_idx + 1`.
    """
    responses, _ = parse_batch_output_jsonl(output_jsonl_paths)
    repair_requests: list[dict[str, Any]] = []
    round_counts = {
        "processed": 0,
        "validated": 0,
        "queued_for_repair": 0,
        "exhausted_or_error": 0,
    }

    for (story_id, para_idx), st in states.items():
        if st.valid:
            continue
        cid = make_custom_id("tp", story_id, para_idx, round_idx=round_idx)
        item = responses.get(cid)
        if item is None:
            continue

        round_counts["processed"] += 1
        st.attempts += 1
        st.usage.add(item.usage)

        if item.error is not None or item.text is None:
            err_msg = item.error or "Empty response text"
            st.errors = [f"Batch API error: {err_msg}"]
            if round_idx < max_retries:
                next_cid = make_custom_id(
                    "tp", story_id, para_idx, round_idx=round_idx + 1
                )
                repair_requests.append(
                    build_chat_batch_request(
                        next_cid,
                        model,
                        st.messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        reasoning_effort=reasoning_effort,
                    )
                )
                round_counts["queued_for_repair"] += 1
            else:
                round_counts["exhausted_or_error"] += 1
            continue

        candidate = _clean_model_output(item.text)
        val = validator.validate(candidate, mode=mode)
        if val.valid:
            st.valid = True
            st.first_pass_valid = round_idx == 0
            st.toki_pona_text = val.normalized_text
            st.token_count = val.token_count
            st.errors = []
            round_counts["validated"] += 1
            continue

        st.errors = list(val.errors)
        if round_idx < max_retries:
            st.messages.append({"role": "assistant", "content": candidate})
            st.messages.append(
                {"role": "user", "content": _build_repair_prompt(st.errors)}
            )
            next_cid = make_custom_id(
                "tp", story_id, para_idx, round_idx=round_idx + 1
            )
            repair_requests.append(
                build_chat_batch_request(
                    next_cid,
                    model,
                    st.messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                )
            )
            round_counts["queued_for_repair"] += 1
        else:
            round_counts["exhausted_or_error"] += 1

    return repair_requests, round_counts


def assemble_translated_stories(
    records: Sequence[StoryRecord],
    states: Mapping[tuple[str, int], ParagraphBatchState],
    validator: TokiPonaValidator,
    *,
    translator_model: str = "",
) -> tuple[list[StoryRecord], TranslationStats]:
    """Assemble final validated StoryRecords and aggregate TranslationStats from batch states."""
    agg_stats = TranslationStats()
    assembled: list[StoryRecord] = []

    for rec in records:
        inputs = rec.translation_input_paragraphs()
        tp_paragraphs: list[str] = []
        dropped_indices: list[int] = []

        for idx, para in enumerate(inputs):
            if not para.strip():
                dropped_indices.append(idx)
                continue
            st = states.get((rec.story_id, idx))
            if st is None:
                dropped_indices.append(idx)
                agg_stats.total_paragraphs += 1
                agg_stats.failed_paragraphs += 1
                continue

            agg_stats.total_paragraphs += 1
            agg_stats.total_attempts += st.attempts
            agg_stats.usage.add(st.usage)

            if st.valid and st.toki_pona_text is not None:
                tp_paragraphs.append(st.toki_pona_text)
                if st.first_pass_valid:
                    agg_stats.first_pass_valid += 1
                else:
                    agg_stats.repaired_valid += 1
                agg_stats.total_toki_pona_tokens += st.token_count
            else:
                dropped_indices.append(idx)
                agg_stats.failed_paragraphs += 1

        joined_tp = "\n".join(tp_paragraphs)
        token_count = len(validator.tokenizer.encode(joined_tp)) if joined_tp else 0

        updated = replace(
            rec,
            source_paragraphs=list(rec.source_paragraphs),
            modern_english_paragraphs=list(rec.modern_english_paragraphs),
            toki_pona_paragraphs=tp_paragraphs,
            dropped_paragraph_indices=dropped_indices,
            proper_noun_map=dict(rec.proper_noun_map),
            translator_model=translator_model or rec.translator_model,
            token_count=token_count,
        )
        updated.validate_metadata()
        assembled.append(updated)

    return assembled, agg_stats


@dataclass
class BatchJobInfo:
    batch_id: str
    status: str
    input_file_id: str
    output_file_id: str | None = None
    error_file_id: str | None = None
    request_counts: dict[str, int] = field(default_factory=dict)

    @property
    def is_terminal(self) -> bool:
        return self.status in _TERMINAL_BATCH_STATUSES


def _parse_batch_job(raw_batch: Any) -> BatchJobInfo:
    counts_obj = getattr(raw_batch, "request_counts", None)
    counts: dict[str, int] = {}
    if counts_obj is not None:
        for key in ("total", "completed", "failed"):
            val = (
                counts_obj.get(key)
                if isinstance(counts_obj, dict)
                else getattr(counts_obj, key, None)
            )
            if val is not None:
                counts[key] = int(val)
    return BatchJobInfo(
        batch_id=str(getattr(raw_batch, "id")),
        status=str(getattr(raw_batch, "status")),
        input_file_id=str(getattr(raw_batch, "input_file_id", "")),
        output_file_id=getattr(raw_batch, "output_file_id", None),
        error_file_id=getattr(raw_batch, "error_file_id", None),
        request_counts=counts,
    )


class OpenAIBatchDriver:
    """Lazy-imported OpenAI Batch API lifecycle manager (upload, submit, poll, download)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float | None = 120.0,
    ):
        self._api_key = api_key
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.timeout = timeout
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from openai import OpenAI  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "The 'openai' package is required for OpenAIBatchDriver. "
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

    def submit_batch(
        self,
        input_jsonl_path: str | Path,
        *,
        completion_window: str = "24h",
        metadata: Mapping[str, str] | None = None,
    ) -> BatchJobInfo:
        """Upload a JSONL file and create an OpenAI Batch API job on /v1/chat/completions."""
        client = self._get_client()
        in_path = Path(input_jsonl_path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Batch input JSONL not found: {in_path}")

        with in_path.open("rb") as f:
            uploaded = client.files.create(file=f, purpose="batch")

        create_kwargs: dict[str, Any] = {
            "input_file_id": uploaded.id,
            "endpoint": BATCH_ENDPOINT,
            "completion_window": completion_window,
        }
        if metadata:
            create_kwargs["metadata"] = {str(k): str(v) for k, v in metadata.items()}

        raw_batch = client.batches.create(**create_kwargs)
        return _parse_batch_job(raw_batch)

    def get_batch(self, batch_id: str) -> BatchJobInfo:
        """Fetch current status and file IDs for a Batch API job."""
        client = self._get_client()
        return _parse_batch_job(client.batches.retrieve(batch_id))

    def wait_for_batch(
        self,
        batch_id: str,
        *,
        poll_interval: float = 30.0,
        timeout: float | None = None,
        on_poll: Callable[[BatchJobInfo], None] | None = None,
    ) -> BatchJobInfo:
        """Poll a Batch API job until it reaches a terminal status or timeout expires."""
        start = time.monotonic()
        while True:
            info = self.get_batch(batch_id)
            if on_poll is not None:
                on_poll(info)
            if info.is_terminal:
                return info
            if timeout is not None and (time.monotonic() - start) >= timeout:
                raise TimeoutError(
                    f"Batch {batch_id!r} still in status {info.status!r} after {timeout}s"
                )
            time.sleep(poll_interval)

    def _download_file(self, file_id: str, dest_path: Path) -> Path:
        client = self._get_client()
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        resp = client.files.content(file_id)
        data = resp.read() if hasattr(resp, "read") else bytes(resp.content)
        tmp = dest_path.with_suffix(dest_path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(dest_path)
        return dest_path

    def download_results(
        self,
        job: BatchJobInfo,
        output_path: str | Path,
        *,
        error_output_path: str | Path | None = None,
    ) -> tuple[Path | None, Path | None]:
        """Download completed Batch API output JSONL (and optional error JSONL)."""
        out_saved: Path | None = None
        err_saved: Path | None = None
        if job.output_file_id:
            out_saved = self._download_file(job.output_file_id, Path(output_path))
        if job.error_file_id and error_output_path is not None:
            err_saved = self._download_file(job.error_file_id, Path(error_output_path))
        return out_saved, err_saved

    def cancel_batch(self, batch_id: str) -> BatchJobInfo:
        """Cancel an in-progress Batch API job."""
        client = self._get_client()
        return _parse_batch_job(client.batches.cancel(batch_id))
