"""Binary uint16 token shard packer, manifest, and memmap reader for Toki Pona splits.

Implements Session 4D Step 4D-4 from PLAN.md:
- Packs validated Toki Pona `StoryRecord` Train/Val/Test splits into raw little-endian
  `uint16` binary token streams (`train.bin`, `val.bin`, `test.bin`) plus a self-contained
  `manifest.json`.
- Enforces Phase 2 invariants before writing bytes:
  - Zero `tale_family_id` or `story_id` leakage across splits.
  - Strict `TokiPonaValidator` CFG + phonotactic validation (enabled by default).
  - 100% lossless encode/decode round-trip per story.
  - `uint16` bounds check (`vocab_size <= 65536`) and SHA-256 tokenizer vocabulary
    fingerprint to prevent silent lexicon/ID drift across training stages.
- Provides `TokenShard` (zero-copy `np.memmap` reader) exposing:
  - Flat `(x, y)` next-token blocks for Session 5's AR reference LM.
  - Story-bounded right-padded windows for Stage-1 VQ-VAE random-offset training.
  - Paragraph-level token slices (split on `\\n` token ID) for Stage-2A NCM conditioning.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ncmtp.data.dataset import (
    DatasetSplit,
    StoryRecord,
    load_jsonl,
    verify_zero_family_leakage,
)
from ncmtp.tokenizer.tokipona_tokenizer import TokiPonaTokenizer
from ncmtp.tokenizer.validator import TokiPonaValidator

SHARD_SCHEMA_VERSION = 1
SHARD_DTYPE = np.dtype("<u2")  # Explicit little-endian uint16 for cross-platform safety
UINT16_MAX = int(np.iinfo(np.uint16).max)
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
MANIFEST_FILENAME = "manifest.json"


def compute_vocab_sha256(tokenizer: TokiPonaTokenizer) -> str:
    """Compute a deterministic SHA-256 fingerprint over the ordered vocabulary table."""
    payload = json.dumps(tokenizer.vocab, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _file_sha256(path: Path, chunk_bytes: int = 1 << 20) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            hasher.update(buf)
    return hasher.hexdigest()


def _paragraph_token_stats(lengths: Sequence[int]) -> dict[str, int | float]:
    if not lengths:
        return {"min": 0, "median": 0.0, "p95": 0.0, "max": 0, "mean": 0.0}
    arr = np.asarray(lengths, dtype=np.float64)
    return {
        "min": int(arr.min()),
        "median": round(float(np.median(arr)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": int(arr.max()),
        "mean": round(float(arr.mean()), 2),
    }


@dataclass(frozen=True)
class StorySpan:
    """Exact token span of one story inside a packed split `.bin` shard."""

    story_id: str
    tale_family_id: str
    offset: int
    length: int
    content_tokens: int
    num_paragraphs: int
    gold_checked: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "story_id": self.story_id,
            "tale_family_id": self.tale_family_id,
            "offset": self.offset,
            "length": self.length,
            "content_tokens": self.content_tokens,
            "num_paragraphs": self.num_paragraphs,
            "gold_checked": self.gold_checked,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StorySpan:
        return cls(
            story_id=str(data["story_id"]),
            tale_family_id=str(data["tale_family_id"]),
            offset=int(data["offset"]),
            length=int(data["length"]),
            content_tokens=int(data["content_tokens"]),
            num_paragraphs=int(data["num_paragraphs"]),
            gold_checked=bool(data.get("gold_checked", False)),
        )


@dataclass(frozen=True)
class TokenizerMeta:
    """Frozen tokenizer metadata embedded in `manifest.json` to prevent ID drift."""

    tokenizer_class: str
    lexicon_version: str
    vocab_size: int
    pad_token_id: int
    eos_token_id: int
    newline_token_id: int
    vocab_sha256: str

    @classmethod
    def from_tokenizer(cls, tokenizer: TokiPonaTokenizer) -> TokenizerMeta:
        if tokenizer.vocab_size > UINT16_MAX + 1:
            raise ValueError(
                f"Tokenizer vocab_size={tokenizer.vocab_size} exceeds uint16 capacity ({UINT16_MAX + 1})"
            )
        if "\n" not in tokenizer.token_to_id:
            raise ValueError("Tokenizer vocabulary must include '\\n' token")
        return cls(
            tokenizer_class=type(tokenizer).__name__,
            lexicon_version=str(tokenizer.lexicon_version),
            vocab_size=int(tokenizer.vocab_size),
            pad_token_id=int(tokenizer.pad_token_id),
            eos_token_id=int(tokenizer.eos_token_id),
            newline_token_id=int(tokenizer.token_to_id["\n"]),
            vocab_sha256=compute_vocab_sha256(tokenizer),
        )

    def assert_matches(self, tokenizer: TokiPonaTokenizer) -> None:
        current = TokenizerMeta.from_tokenizer(tokenizer)
        mismatches: list[str] = []
        for attr in (
            "vocab_size",
            "pad_token_id",
            "eos_token_id",
            "newline_token_id",
            "vocab_sha256",
        ):
            expected = getattr(self, attr)
            actual = getattr(current, attr)
            if expected != actual:
                mismatches.append(f"{attr}: shard={expected!r} != tokenizer={actual!r}")
        if mismatches:
            raise ValueError(
                "Tokenizer does not match shard manifest ("
                + "; ".join(mismatches)
                + ")"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokenizer_class": self.tokenizer_class,
            "lexicon_version": self.lexicon_version,
            "vocab_size": self.vocab_size,
            "pad_token_id": self.pad_token_id,
            "eos_token_id": self.eos_token_id,
            "newline_token_id": self.newline_token_id,
            "vocab_sha256": self.vocab_sha256,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TokenizerMeta:
        return cls(
            tokenizer_class=str(data["tokenizer_class"]),
            lexicon_version=str(data["lexicon_version"]),
            vocab_size=int(data["vocab_size"]),
            pad_token_id=int(data["pad_token_id"]),
            eos_token_id=int(data["eos_token_id"]),
            newline_token_id=int(data["newline_token_id"]),
            vocab_sha256=str(data["vocab_sha256"]),
        )


@dataclass
class SplitShardMeta:
    """Summary statistics, checksum, and story span index for one binary split shard."""

    split: str
    filename: str
    num_tokens: int
    num_content_tokens: int
    num_bytes: int
    sha256: str
    num_stories: int
    num_paragraphs: int
    num_families: int
    num_gold_stories: int
    min_story_tokens: int
    max_story_tokens: int
    mean_story_tokens: float
    paragraph_token_stats: dict[str, int | float] = field(default_factory=dict)
    regions: dict[str, int] = field(default_factory=dict)
    source_languages: dict[str, int] = field(default_factory=dict)
    translator_models: dict[str, int] = field(default_factory=dict)
    story_spans: list[StorySpan] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "filename": self.filename,
            "num_tokens": self.num_tokens,
            "num_content_tokens": self.num_content_tokens,
            "num_bytes": self.num_bytes,
            "sha256": self.sha256,
            "num_stories": self.num_stories,
            "num_paragraphs": self.num_paragraphs,
            "num_families": self.num_families,
            "num_gold_stories": self.num_gold_stories,
            "min_story_tokens": self.min_story_tokens,
            "max_story_tokens": self.max_story_tokens,
            "mean_story_tokens": self.mean_story_tokens,
            "paragraph_token_stats": dict(self.paragraph_token_stats),
            "regions": dict(self.regions),
            "source_languages": dict(self.source_languages),
            "translator_models": dict(self.translator_models),
            "story_spans": [s.to_dict() for s in self.story_spans],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SplitShardMeta:
        return cls(
            split=str(data["split"]),
            filename=str(data["filename"]),
            num_tokens=int(data["num_tokens"]),
            num_content_tokens=int(data["num_content_tokens"]),
            num_bytes=int(data["num_bytes"]),
            sha256=str(data["sha256"]),
            num_stories=int(data["num_stories"]),
            num_paragraphs=int(data["num_paragraphs"]),
            num_families=int(data["num_families"]),
            num_gold_stories=int(data["num_gold_stories"]),
            min_story_tokens=int(data["min_story_tokens"]),
            max_story_tokens=int(data["max_story_tokens"]),
            mean_story_tokens=float(data["mean_story_tokens"]),
            paragraph_token_stats=dict(data.get("paragraph_token_stats") or {}),
            regions={str(k): int(v) for k, v in (data.get("regions") or {}).items()},
            source_languages={
                str(k): int(v) for k, v in (data.get("source_languages") or {}).items()
            },
            translator_models={
                str(k): int(v) for k, v in (data.get("translator_models") or {}).items()
            },
            story_spans=[
                StorySpan.from_dict(s) for s in (data.get("story_spans") or [])
            ],
        )


@dataclass
class ShardManifest:
    """Top-level manifest (`manifest.json`) describing packed Train/Val/Test token shards."""

    schema_version: int
    dtype: str
    byte_order: str
    append_eos: bool
    paragraph_separator: str
    validated: bool
    validation_mode: str
    created_at: str
    tokenizer: TokenizerMeta
    splits: dict[str, SplitShardMeta]

    @property
    def total_tokens(self) -> int:
        return sum(s.num_tokens for s in self.splits.values())

    @property
    def total_stories(self) -> int:
        return sum(s.num_stories for s in self.splits.values())

    @property
    def total_families(self) -> int:
        return len(
            {
                span.tale_family_id
                for split_meta in self.splits.values()
                for span in split_meta.story_spans
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "dtype": self.dtype,
            "byte_order": self.byte_order,
            "append_eos": self.append_eos,
            "paragraph_separator": self.paragraph_separator,
            "validated": self.validated,
            "validation_mode": self.validation_mode,
            "created_at": self.created_at,
            "total_tokens": self.total_tokens,
            "total_stories": self.total_stories,
            "total_families": self.total_families,
            "tokenizer": self.tokenizer.to_dict(),
            "splits": {name: meta.to_dict() for name, meta in self.splits.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShardManifest:
        splits_raw = data.get("splits") or {}
        return cls(
            schema_version=int(data["schema_version"]),
            dtype=str(data["dtype"]),
            byte_order=str(data["byte_order"]),
            append_eos=bool(data["append_eos"]),
            paragraph_separator=str(data.get("paragraph_separator", "\n")),
            validated=bool(data.get("validated", True)),
            validation_mode=str(data.get("validation_mode", "prose")),
            created_at=str(data.get("created_at", "")),
            tokenizer=TokenizerMeta.from_dict(data["tokenizer"]),
            splits={
                str(name): SplitShardMeta.from_dict(meta)
                for name, meta in splits_raw.items()
            },
        )

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> ShardManifest:
        in_path = Path(path)
        if in_path.is_dir():
            in_path = in_path / MANIFEST_FILENAME
        if not in_path.is_file():
            raise FileNotFoundError(f"Shard manifest not found: {in_path}")
        return cls.from_dict(json.loads(in_path.read_text(encoding="utf-8")))


def _resolve_tokenizer_and_validator(
    tokenizer: TokiPonaTokenizer | None,
    validator: TokiPonaValidator | None,
    validate: bool,
) -> tuple[TokiPonaTokenizer, TokiPonaValidator | None]:
    if validator is not None:
        if tokenizer is not None and tokenizer is not validator.tokenizer:
            if compute_vocab_sha256(tokenizer) != compute_vocab_sha256(
                validator.tokenizer
            ):
                raise ValueError(
                    "Provided tokenizer and validator.tokenizer have different vocabularies"
                )
        return (tokenizer or validator.tokenizer), validator

    tok = tokenizer or TokiPonaTokenizer()
    val = TokiPonaValidator(tokenizer=tok) if validate else None
    return tok, val


def _normalize_whitespace(text: str) -> str:
    lines = [" ".join(line.split()) for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def pack_split(
    records: Sequence[StoryRecord],
    output_path: str | Path,
    *,
    split_name: str,
    tokenizer: TokiPonaTokenizer | None = None,
    validator: TokiPonaValidator | None = None,
    validate: bool = True,
    validation_mode: str = "prose",
    append_eos: bool = True,
    skip_empty: bool = False,
) -> SplitShardMeta:
    """Encode and pack one split of StoryRecords into a little-endian uint16 `.bin` shard."""
    tok, val = _resolve_tokenizer_and_validator(tokenizer, validator, validate)
    TokenizerMeta.from_tokenizer(tok)  # Enforces uint16 capacity and '\n' presence

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen_story_ids: set[str] = set()
    families: set[str] = set()
    regions: Counter[str] = Counter()
    source_languages: Counter[str] = Counter()
    translator_models: Counter[str] = Counter()
    story_spans: list[StorySpan] = []
    story_content_lengths: list[int] = []
    paragraph_lengths: list[int] = []

    offset = 0
    total_content_tokens = 0
    total_paragraphs = 0
    num_gold = 0
    hasher = hashlib.sha256()

    with out_path.open("wb") as f:
        for rec in records:
            rec.validate_metadata()
            if rec.story_id in seen_story_ids:
                raise ValueError(
                    f"Duplicate story_id {rec.story_id!r} in split {split_name!r}"
                )
            seen_story_ids.add(rec.story_id)

            raw_paras = [p for p in rec.toki_pona_paragraphs if p.strip()]
            if not raw_paras:
                if skip_empty:
                    continue
                raise ValueError(
                    f"Story {rec.story_id!r} in split {split_name!r} has no non-empty "
                    "toki_pona_paragraphs (pass skip_empty=True to omit empty records)"
                )

            norm_paras: list[str] = []
            for p_idx, para in enumerate(raw_paras):
                if validate:
                    assert val is not None
                    res = val.validate(para, mode=validation_mode)
                    if not res.valid:
                        raise ValueError(
                            f"Validation failed in split {split_name!r}, story "
                            f"{rec.story_id!r}, paragraph {p_idx}: {'; '.join(res.errors)}"
                        )
                    norm_paras.append(res.normalized_text)
                    paragraph_lengths.append(res.token_count)
                else:
                    norm_para = _normalize_whitespace(para)
                    para_ids = tok.encode(norm_para)
                    norm_paras.append(norm_para)
                    paragraph_lengths.append(len(para_ids))

            joined_story = "\n".join(norm_paras)
            content_ids = tok.encode(joined_story)

            # Verify strict uint16 bounds and 100% lossless round-trip
            for tid in content_ids:
                if tid < 0 or tid >= tok.vocab_size or tid > UINT16_MAX:
                    raise ValueError(
                        f"Token ID {tid} out of valid uint16 vocab range [0, {tok.vocab_size})"
                    )
            decoded = tok.decode(content_ids)
            if decoded != joined_story:
                raise ValueError(
                    f"Lossless round-trip failed for story {rec.story_id!r} in split "
                    f"{split_name!r}: decoded text differs from normalized story"
                )

            story_ids = (
                content_ids + [tok.eos_token_id] if append_eos else list(content_ids)
            )
            raw_bytes = np.asarray(story_ids, dtype=SHARD_DTYPE).tobytes()
            f.write(raw_bytes)
            hasher.update(raw_bytes)

            span_len = len(story_ids)
            content_len = len(content_ids)
            story_spans.append(
                StorySpan(
                    story_id=rec.story_id,
                    tale_family_id=rec.tale_family_id,
                    offset=offset,
                    length=span_len,
                    content_tokens=content_len,
                    num_paragraphs=len(norm_paras),
                    gold_checked=rec.gold_checked,
                )
            )

            offset += span_len
            total_content_tokens += content_len
            total_paragraphs += len(norm_paras)
            story_content_lengths.append(content_len)
            families.add(rec.tale_family_id)
            regions[rec.region] += 1
            source_languages[rec.source_language] += 1
            translator_models[rec.translator_model or "unknown"] += 1
            if rec.gold_checked:
                num_gold += 1

    num_stories = len(story_spans)
    return SplitShardMeta(
        split=split_name,
        filename=out_path.name,
        num_tokens=offset,
        num_content_tokens=total_content_tokens,
        num_bytes=offset * SHARD_DTYPE.itemsize,
        sha256=hasher.hexdigest(),
        num_stories=num_stories,
        num_paragraphs=total_paragraphs,
        num_families=len(families),
        num_gold_stories=num_gold,
        min_story_tokens=min(story_content_lengths) if story_content_lengths else 0,
        max_story_tokens=max(story_content_lengths) if story_content_lengths else 0,
        mean_story_tokens=(
            round(total_content_tokens / num_stories, 2) if num_stories else 0.0
        ),
        paragraph_token_stats=_paragraph_token_stats(paragraph_lengths),
        regions=dict(sorted(regions.items())),
        source_languages=dict(sorted(source_languages.items())),
        translator_models=dict(sorted(translator_models.items())),
        story_spans=story_spans,
    )


def pack_splits(
    split: DatasetSplit,
    output_dir: str | Path,
    *,
    tokenizer: TokiPonaTokenizer | None = None,
    validator: TokiPonaValidator | None = None,
    validate: bool = True,
    validation_mode: str = "prose",
    append_eos: bool = True,
    skip_empty: bool = False,
) -> ShardManifest:
    """Pack Train/Val/Test StoryRecord splits into uint16 `.bin` shards + `manifest.json`."""
    verify_zero_family_leakage(split.train, split.val, split.test)
    tok, val = _resolve_tokenizer_and_validator(tokenizer, validator, validate)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_records = {
        "train": split.train,
        "val": split.val,
        "test": split.test,
    }
    split_metas: dict[str, SplitShardMeta] = {}
    for name in SPLIT_NAMES:
        split_metas[name] = pack_split(
            split_records[name],
            out_dir / f"{name}.bin",
            split_name=name,
            tokenizer=tok,
            validator=val,
            validate=validate,
            validation_mode=validation_mode,
            append_eos=append_eos,
            skip_empty=skip_empty,
        )

    manifest = ShardManifest(
        schema_version=SHARD_SCHEMA_VERSION,
        dtype="uint16",
        byte_order="little",
        append_eos=append_eos,
        paragraph_separator="\n",
        validated=validate,
        validation_mode=validation_mode if validate else "none",
        created_at=datetime.now(timezone.utc).isoformat(),
        tokenizer=TokenizerMeta.from_tokenizer(tok),
        splits=split_metas,
    )
    manifest.save(out_dir / MANIFEST_FILENAME)
    return manifest


def pack_jsonl_splits(
    train_jsonl: str | Path,
    val_jsonl: str | Path,
    test_jsonl: str | Path,
    output_dir: str | Path,
    *,
    tokenizer: TokiPonaTokenizer | None = None,
    validator: TokiPonaValidator | None = None,
    validate: bool = True,
    validation_mode: str = "prose",
    append_eos: bool = True,
    skip_empty: bool = False,
) -> ShardManifest:
    """Load Train/Val/Test JSONL files and pack them into uint16 shards + `manifest.json`."""
    split = DatasetSplit(
        train=load_jsonl(train_jsonl),
        val=load_jsonl(val_jsonl),
        test=load_jsonl(test_jsonl),
    )
    return pack_splits(
        split,
        output_dir,
        tokenizer=tokenizer,
        validator=validator,
        validate=validate,
        validation_mode=validation_mode,
        append_eos=append_eos,
        skip_empty=skip_empty,
    )


def load_manifest(shard_dir_or_path: str | Path) -> ShardManifest:
    """Load `manifest.json` from a shard directory or direct file path."""
    return ShardManifest.load(shard_dir_or_path)


class TokenShard:
    """Zero-copy `np.memmap`-backed reader for a packed uint16 Toki Pona token shard.

    Supports both:
    - Flat causal next-token blocks (`get_ar_block`) for Session 5's AR reference LM.
    - Story-bounded windows (`extract_story_window`) and paragraph slices
      (`get_story_paragraphs`) for Stage-1 VQ-VAE and Stage-2A Base NCM.
    """

    def __init__(
        self,
        tokens: np.ndarray,
        meta: SplitShardMeta,
        manifest: ShardManifest,
        path: Path,
    ):
        self._tokens = tokens
        self.meta = meta
        self.manifest = manifest
        self.path = path
        self._story_id_to_index = {
            span.story_id: idx for idx, span in enumerate(meta.story_spans)
        }

    @property
    def tokens(self) -> np.ndarray:
        return self._tokens

    def __len__(self) -> int:
        return int(self._tokens.shape[0])

    @property
    def num_stories(self) -> int:
        return len(self.meta.story_spans)

    @property
    def pad_token_id(self) -> int:
        return self.manifest.tokenizer.pad_token_id

    @property
    def eos_token_id(self) -> int:
        return self.manifest.tokenizer.eos_token_id

    @property
    def newline_token_id(self) -> int:
        return self.manifest.tokenizer.newline_token_id

    def story_index(self, story_id: str) -> int:
        if story_id not in self._story_id_to_index:
            raise KeyError(
                f"story_id {story_id!r} not found in split {self.meta.split!r}"
            )
        return self._story_id_to_index[story_id]

    def get_story_span(self, story_idx: int) -> StorySpan:
        if story_idx < 0 or story_idx >= len(self.meta.story_spans):
            raise IndexError(
                f"story_idx {story_idx} out of range for {len(self.meta.story_spans)} stories"
            )
        return self.meta.story_spans[story_idx]

    def get_story_tokens(
        self, story_idx: int, *, include_eos: bool = False
    ) -> np.ndarray:
        """Return a 1-D uint16 view of one story's token IDs."""
        span = self.get_story_span(story_idx)
        end = span.offset + (span.length if include_eos else span.content_tokens)
        return self._tokens[span.offset : end]

    def get_story_paragraphs(self, story_idx: int) -> list[np.ndarray]:
        """Split one story's content tokens on `newline_token_id` into paragraph views."""
        content = self.get_story_tokens(story_idx, include_eos=False)
        if content.size == 0:
            return []
        nl_positions = np.flatnonzero(content == self.newline_token_id)
        if nl_positions.size == 0:
            return [content]
        paragraphs: list[np.ndarray] = []
        start = 0
        for pos in nl_positions.tolist():
            if pos > start:
                paragraphs.append(content[start:pos])
            start = pos + 1
        if start < content.size:
            paragraphs.append(content[start:])
        return paragraphs

    def decode_story(self, story_idx: int, tokenizer: TokiPonaTokenizer) -> str:
        """Decode one story back to its lossless Toki Pona text."""
        ids = self.get_story_tokens(story_idx, include_eos=False).tolist()
        return tokenizer.decode(ids)

    def extract_story_window(
        self,
        story_idx: int,
        start_offset: int,
        context_length: int,
        *,
        include_eos: bool = True,
    ) -> np.ndarray:
        """Extract a fixed-length uint16 window strictly inside one story, right-padded with PAD.

        Never crosses into an adjacent story, supporting Stage-1 VQ-VAE random-offset
        windowing (PLAN.md Section 5.2).
        """
        if context_length < 1:
            raise ValueError(f"context_length must be >= 1, got {context_length}")
        story = self.get_story_tokens(story_idx, include_eos=include_eos)
        if (
            start_offset < 0
            or (story.size == 0 and start_offset > 0)
            or (story.size > 0 and start_offset >= story.size)
        ):
            raise ValueError(
                f"start_offset {start_offset} out of range for story length {story.size}"
            )
        chunk = story[start_offset : start_offset + context_length]
        if chunk.size == context_length:
            return np.array(chunk, dtype=SHARD_DTYPE, copy=True)
        window = np.full(context_length, self.pad_token_id, dtype=SHARD_DTYPE)
        window[: chunk.size] = chunk
        return window

    def max_ar_start_offset(self, block_size: int) -> int:
        """Return the highest valid start offset for `get_ar_block(offset, block_size)`."""
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        return len(self) - block_size - 1

    def num_nonoverlapping_ar_blocks(self, block_size: int) -> int:
        """Return the number of non-overlapping `(x, y)` AR blocks of length `block_size`."""
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        if len(self) <= block_size:
            return 0
        return (len(self) - 1) // block_size

    def get_ar_block(
        self, offset: int, block_size: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return a shifted next-token `(x, y)` pair of shape `(block_size,)` from the flat stream."""
        max_offset = self.max_ar_start_offset(block_size)
        if max_offset < 0:
            raise ValueError(
                f"Shard {self.meta.split!r} has {len(self)} tokens; need at least "
                f"{block_size + 1} for block_size={block_size}"
            )
        if offset < 0 or offset > max_offset:
            raise ValueError(
                f"offset {offset} out of range [0, {max_offset}] for block_size={block_size}"
            )
        x = self._tokens[offset : offset + block_size]
        y = self._tokens[offset + 1 : offset + 1 + block_size]
        return x, y


def _open_memmap_uint16(path: Path, expected_tokens: int) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Token shard file not found: {path}")
    file_size = path.stat().st_size
    if file_size % SHARD_DTYPE.itemsize != 0:
        raise ValueError(
            f"Corrupted uint16 shard {path}: file size {file_size} is not a multiple of 2 bytes"
        )
    actual_tokens = file_size // SHARD_DTYPE.itemsize
    if actual_tokens != expected_tokens:
        raise ValueError(
            f"Shard {path} token count mismatch: file has {actual_tokens}, "
            f"manifest expects {expected_tokens}"
        )
    if actual_tokens == 0:
        arr = np.empty(0, dtype=SHARD_DTYPE)
        arr.flags.writeable = False
        return arr
    return np.memmap(path, dtype=SHARD_DTYPE, mode="r", shape=(actual_tokens,))


def load_shard(
    shard_dir: str | Path,
    split: str,
    *,
    tokenizer: TokiPonaTokenizer | None = None,
    verify_tokenizer: bool = True,
) -> TokenShard:
    """Memory-map one split (`train`, `val`, or `test`) from a packed shard directory."""
    base_dir = Path(shard_dir)
    manifest = load_manifest(base_dir)
    if manifest.schema_version != SHARD_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported shard schema_version={manifest.schema_version}; "
            f"expected {SHARD_SCHEMA_VERSION}"
        )
    if manifest.dtype != "uint16" or manifest.byte_order != "little":
        raise ValueError(
            f"Unsupported shard encoding dtype={manifest.dtype!r}, byte_order={manifest.byte_order!r}"
        )
    if verify_tokenizer:
        tok = tokenizer or TokiPonaTokenizer()
        manifest.tokenizer.assert_matches(tok)
    if split not in manifest.splits:
        raise KeyError(
            f"Split {split!r} not in manifest; available: {sorted(manifest.splits)}"
        )
    split_meta = manifest.splits[split]
    bin_path = base_dir / split_meta.filename
    tokens = _open_memmap_uint16(bin_path, split_meta.num_tokens)
    return TokenShard(tokens=tokens, meta=split_meta, manifest=manifest, path=bin_path)


def verify_shards(
    shard_dir: str | Path,
    *,
    tokenizer: TokiPonaTokenizer | None = None,
    check_sha256: bool = True,
    check_roundtrip: bool = False,
) -> ShardManifest:
    """Verify binary integrity, tokenizer match, span alignment, and zero family leakage."""
    base_dir = Path(shard_dir)
    manifest = load_manifest(base_dir)
    tok = tokenizer or TokiPonaTokenizer()
    manifest.tokenizer.assert_matches(tok)

    # 1. Cross-split family and story_id leakage check directly from manifest spans
    split_keys = list(manifest.splits.keys())
    for i in range(len(split_keys)):
        for j in range(i + 1, len(split_keys)):
            a, b = split_keys[i], split_keys[j]
            fams_a = {s.tale_family_id for s in manifest.splits[a].story_spans}
            fams_b = {s.tale_family_id for s in manifest.splits[b].story_spans}
            fam_overlap = fams_a & fams_b
            if fam_overlap:
                raise ValueError(
                    f"tale_family_id leakage in manifest between {a!r} and {b!r}: "
                    f"{sorted(fam_overlap)[:5]}"
                )
            ids_a = {s.story_id for s in manifest.splits[a].story_spans}
            ids_b = {s.story_id for s in manifest.splits[b].story_spans}
            id_overlap = ids_a & ids_b
            if id_overlap:
                raise ValueError(
                    f"story_id leakage in manifest between {a!r} and {b!r}: "
                    f"{sorted(id_overlap)[:5]}"
                )

    # 2. Per-split binary, checksum, bounds, span contiguity, and optional round-trip checks
    for split_name, split_meta in manifest.splits.items():
        shard = load_shard(base_dir, split_name, tokenizer=tok, verify_tokenizer=False)
        if shard.path.stat().st_size != split_meta.num_bytes:
            raise ValueError(
                f"Split {split_name!r} byte size mismatch: disk={shard.path.stat().st_size} "
                f"!= manifest={split_meta.num_bytes}"
            )
        if check_sha256:
            actual_sha = _file_sha256(shard.path)
            if actual_sha != split_meta.sha256:
                raise ValueError(
                    f"Split {split_name!r} SHA-256 mismatch: disk={actual_sha} "
                    f"!= manifest={split_meta.sha256}"
                )
        if len(shard) > 0:
            max_id = int(shard.tokens.max())
            if max_id >= manifest.tokenizer.vocab_size:
                raise ValueError(
                    f"Split {split_name!r} contains out-of-vocab token ID {max_id} "
                    f">= vocab_size {manifest.tokenizer.vocab_size}"
                )

        if len(split_meta.story_spans) != split_meta.num_stories:
            raise ValueError(
                f"Split {split_name!r} num_stories={split_meta.num_stories} "
                f"!= len(story_spans)={len(split_meta.story_spans)}"
            )

        cursor = 0
        for idx, span in enumerate(split_meta.story_spans):
            if span.offset != cursor:
                raise ValueError(
                    f"Split {split_name!r} story #{idx} ({span.story_id!r}) offset "
                    f"{span.offset} != expected {cursor}"
                )
            expected_len = span.content_tokens + (1 if manifest.append_eos else 0)
            if span.length != expected_len:
                raise ValueError(
                    f"Split {split_name!r} story {span.story_id!r} length {span.length} "
                    f"!= expected {expected_len}"
                )
            if manifest.append_eos:
                last_tok = int(shard.tokens[span.offset + span.length - 1])
                if last_tok != manifest.tokenizer.eos_token_id:
                    raise ValueError(
                        f"Split {split_name!r} story {span.story_id!r} does not end with "
                        f"EOS token {manifest.tokenizer.eos_token_id} (got {last_tok})"
                    )
            if check_roundtrip:
                content_ids = shard.get_story_tokens(idx, include_eos=False).tolist()
                re_encoded = tok.encode(tok.decode(content_ids))
                if re_encoded != content_ids:
                    raise ValueError(
                        f"Split {split_name!r} story {span.story_id!r} failed lossless round-trip"
                    )
            cursor += span.length

        if cursor != split_meta.num_tokens:
            raise ValueError(
                f"Split {split_name!r} story spans sum to {cursor} tokens "
                f"!= manifest num_tokens {split_meta.num_tokens}"
            )

    return manifest
