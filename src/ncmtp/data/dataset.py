"""Fairy-tale corpus schema, near-duplicate filtering, and tale-family splitting.

Enforces Phase 2 data invariants from PLAN.md:
- Every story carries (story_id, tale_family_id, region, era, source_license).
- Near-identical source texts or translations are deduplicated deterministically.
- Train / Val / Test splits are strictly disjoint by tale_family_id (zero leakage),
  with manually reviewed gold_checked families pinned to Test.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

_WORD_RE = re.compile(r"[a-zA-Z0-9]+")


@dataclass
class StoryRecord:
    story_id: str
    tale_family_id: str
    title: str
    region: str
    era: str
    source_license: str
    source_name: str = ""
    source_ref: str = ""
    source_language: str = "en"
    source_paragraphs: list[str] = field(default_factory=list)
    modern_english_paragraphs: list[str] = field(default_factory=list)
    toki_pona_paragraphs: list[str] = field(default_factory=list)
    dropped_paragraph_indices: list[int] = field(default_factory=list)
    proper_noun_map: dict[str, str] = field(default_factory=dict)
    translator_model: str = ""
    token_count: int = 0
    gold_checked: bool = False

    def validate_metadata(self) -> None:
        for attr in (
            "story_id",
            "tale_family_id",
            "title",
            "region",
            "era",
            "source_license",
            "source_language",
        ):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(
                    f"StoryRecord.{attr} must be a non-empty string, got {val!r}"
                )
        if (
            self.source_paragraphs
            and self.modern_english_paragraphs
            and len(self.modern_english_paragraphs) != len(self.source_paragraphs)
        ):
            raise ValueError(
                f"StoryRecord.modern_english_paragraphs length "
                f"({len(self.modern_english_paragraphs)}) must match "
                f"source_paragraphs length ({len(self.source_paragraphs)})"
            )
        if self.dropped_paragraph_indices:
            seen: set[int] = set()
            inputs = self.translation_input_paragraphs()
            for idx in self.dropped_paragraph_indices:
                if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
                    raise ValueError(
                        f"StoryRecord.dropped_paragraph_indices must contain non-negative ints, got {idx!r}"
                    )
                if idx in seen:
                    raise ValueError(
                        f"Duplicate index in StoryRecord.dropped_paragraph_indices: {idx}"
                    )
                if inputs and idx >= len(inputs):
                    raise ValueError(
                        f"StoryRecord.dropped_paragraph_indices index {idx} out of range for {len(inputs)} paragraphs"
                    )
                seen.add(idx)
            if inputs and self.toki_pona_paragraphs:
                expected_tp = len(inputs) - len(seen)
                if len(self.toki_pona_paragraphs) != expected_tp:
                    raise ValueError(
                        f"StoryRecord paragraph alignment mismatch: {len(inputs)} input paragraphs "
                        f"minus {len(seen)} dropped != {len(self.toki_pona_paragraphs)} toki_pona_paragraphs"
                    )

    def translation_input_paragraphs(self) -> list[str]:
        """Return modern_english_paragraphs if populated, otherwise source_paragraphs."""
        if self.modern_english_paragraphs:
            return self.modern_english_paragraphs
        return self.source_paragraphs

    def aligned_pairs(self, source_field: str = "auto") -> list[tuple[str, str]]:
        """Return 1-to-1 (english/source, toki_pona) paragraph pairs accounting for dropped indices."""
        if source_field == "auto":
            src_paras = self.translation_input_paragraphs()
        elif source_field == "modern_english":
            src_paras = self.modern_english_paragraphs
        elif source_field == "source":
            src_paras = self.source_paragraphs
        else:
            raise ValueError(
                f"Unsupported source_field {source_field!r}; expected 'auto', 'modern_english', or 'source'"
            )

        dropped = set(self.dropped_paragraph_indices)
        kept_src = [p for idx, p in enumerate(src_paras) if idx not in dropped]
        if len(kept_src) != len(self.toki_pona_paragraphs):
            raise ValueError(
                f"Cannot align {len(kept_src)} surviving {source_field!r} paragraphs "
                f"with {len(self.toki_pona_paragraphs)} toki_pona_paragraphs"
            )
        return list(zip(kept_src, self.toki_pona_paragraphs))

    def text(self, text_field: str = "toki_pona") -> str:
        if text_field == "toki_pona":
            return "\n".join(self.toki_pona_paragraphs)
        if text_field == "modern_english":
            return "\n".join(self.modern_english_paragraphs)
        if text_field == "source":
            return "\n".join(self.source_paragraphs)
        raise ValueError(
            f"Unsupported text_field {text_field!r}; expected 'toki_pona', 'modern_english', or 'source'"
        )

    def to_dict(self) -> dict:
        self.validate_metadata()
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> StoryRecord:
        raw_noun_map = data.get("proper_noun_map") or {}
        record = cls(
            story_id=str(data["story_id"]),
            tale_family_id=str(data["tale_family_id"]),
            title=str(data["title"]),
            region=str(data["region"]),
            era=str(data["era"]),
            source_license=str(data["source_license"]),
            source_name=str(data.get("source_name", "")),
            source_ref=str(data.get("source_ref", "")),
            source_language=str(data.get("source_language", "en")),
            source_paragraphs=[str(p) for p in data.get("source_paragraphs", [])],
            modern_english_paragraphs=[
                str(p) for p in data.get("modern_english_paragraphs", [])
            ],
            toki_pona_paragraphs=[str(p) for p in data.get("toki_pona_paragraphs", [])],
            dropped_paragraph_indices=[
                int(i) for i in data.get("dropped_paragraph_indices", [])
            ],
            proper_noun_map={str(k): str(v) for k, v in raw_noun_map.items()},
            translator_model=str(data.get("translator_model", "")),
            token_count=int(data.get("token_count", 0)),
            gold_checked=bool(data.get("gold_checked", False)),
        )
        record.validate_metadata()
        return record


@dataclass
class DatasetSplit:
    train: list[StoryRecord]
    val: list[StoryRecord]
    test: list[StoryRecord]

    def summary(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for name, subset in (
            ("train", self.train),
            ("val", self.val),
            ("test", self.test),
        ):
            out[name] = {
                "stories": len(subset),
                "families": len({r.tale_family_id for r in subset}),
                "tokens": sum(r.token_count for r in subset),
            }
        return out


def save_jsonl(records: Iterable[StoryRecord], path: str | Path) -> int:
    """Serialize StoryRecord items to UTF-8 JSONL and return number of rows written."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def load_jsonl(path: str | Path) -> list[StoryRecord]:
    """Load and validate StoryRecord items from a UTF-8 JSONL file."""
    in_path = Path(path)
    records: list[StoryRecord] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(StoryRecord.from_dict(json.loads(line)))
    return records


def _normalized_words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


def _word_shingles(words: list[str], k: int) -> frozenset[tuple[str, ...]]:
    if len(words) < k:
        return frozenset([tuple(words)]) if words else frozenset()
    return frozenset(tuple(words[i : i + k]) for i in range(len(words) - k + 1))


def deduplicate_stories(
    records: Sequence[StoryRecord],
    text_field: str = "toki_pona",
    shingle_size: int = 5,
    jaccard_threshold: float = 0.85,
) -> tuple[list[StoryRecord], list[str]]:
    """Remove exact and near-duplicate stories using word-shingle Jaccard similarity.

    Prefers keeping gold_checked records, then longer texts, then lexicographically
    earlier story_ids for deterministic output regardless of input order.

    Returns (kept_records, dropped_story_ids).
    """
    if not (0.0 < jaccard_threshold <= 1.0):
        raise ValueError(
            f"jaccard_threshold must be in (0, 1], got {jaccard_threshold}"
        )
    if shingle_size < 1:
        raise ValueError(f"shingle_size must be >= 1, got {shingle_size}")

    # Deterministic priority order: gold_checked first, longer text first, then story_id
    ordered = sorted(
        records,
        key=lambda r: (not r.gold_checked, -len(r.text(text_field)), r.story_id),
    )

    kept: list[StoryRecord] = []
    dropped_ids: list[str] = []
    seen_hashes: set[str] = set()
    kept_shingles: list[frozenset[tuple[str, ...]]] = []

    for rec in ordered:
        words = _normalized_words(rec.text(text_field))
        norm_key = " ".join(words)
        digest = hashlib.sha256(norm_key.encode("utf-8")).hexdigest()

        if digest in seen_hashes:
            dropped_ids.append(rec.story_id)
            continue

        shingles = _word_shingles(words, shingle_size)
        s_len = len(shingles)
        is_near_dup = False

        if s_len > 0:
            for prev in kept_shingles:
                p_len = len(prev)
                if p_len == 0:
                    continue
                # Exact mathematical upper bound on Jaccard before set intersection
                if min(s_len, p_len) / max(s_len, p_len) < jaccard_threshold:
                    continue
                inter = len(shingles & prev)
                union = s_len + p_len - inter
                if union > 0 and (inter / union) >= jaccard_threshold:
                    is_near_dup = True
                    break

        if is_near_dup:
            dropped_ids.append(rec.story_id)
            continue

        seen_hashes.add(digest)
        kept_shingles.append(shingles)
        kept.append(rec)

    return kept, dropped_ids


def verify_zero_family_leakage(
    train: Sequence[StoryRecord],
    val: Sequence[StoryRecord],
    test: Sequence[StoryRecord],
) -> None:
    """Raise ValueError if any tale_family_id or story_id appears in more than one split."""
    splits = {"train": train, "val": val, "test": test}
    names = ("train", "val", "test")

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            fam_overlap = {r.tale_family_id for r in splits[a]} & {
                r.tale_family_id for r in splits[b]
            }
            if fam_overlap:
                raise ValueError(
                    f"tale_family_id leakage between {a!r} and {b!r}: {sorted(fam_overlap)[:5]}"
                )
            id_overlap = {r.story_id for r in splits[a]} & {
                r.story_id for r in splits[b]
            }
            if id_overlap:
                raise ValueError(
                    f"story_id leakage between {a!r} and {b!r}: {sorted(id_overlap)[:5]}"
                )


def _record_weight(rec: StoryRecord, weight_by: str) -> int:
    if weight_by == "stories":
        return 1
    if weight_by == "tokens":
        if rec.token_count > 0:
            return rec.token_count
        tp_words = len(_normalized_words(rec.text("toki_pona")))
        if tp_words > 0:
            return tp_words
        mod_words = len(_normalized_words(rec.text("modern_english")))
        if mod_words > 0:
            return mod_words
        return max(1, len(_normalized_words(rec.text("source"))))
    raise ValueError(
        f"Unsupported weight_by {weight_by!r}; expected 'tokens' or 'stories'"
    )


def split_by_tale_family(
    records: Sequence[StoryRecord],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    weight_by: str = "tokens",
) -> DatasetSplit:
    """Split stories into Train / Val / Test with strict tale_family_id isolation.

    - All stories sharing a tale_family_id stay in the same split.
    - Any family containing a gold_checked=True story is pinned to Test.
    - Deterministic across arbitrary input ordering for a given seed.
    """
    if val_ratio < 0.0 or test_ratio < 0.0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError(
            f"Invalid split ratios: val_ratio={val_ratio}, test_ratio={test_ratio} (sum must be < 1.0)"
        )

    seen_ids: set[str] = set()
    by_family: dict[str, list[StoryRecord]] = defaultdict(list)
    for rec in records:
        rec.validate_metadata()
        if rec.story_id in seen_ids:
            raise ValueError(f"Duplicate story_id encountered: {rec.story_id!r}")
        seen_ids.add(rec.story_id)
        by_family[rec.tale_family_id].append(rec)

    # Sort stories inside each family for input-order invariance
    for recs in by_family.values():
        recs.sort(key=lambda r: r.story_id)

    family_weights = {
        fam: sum(_record_weight(r, weight_by) for r in recs)
        for fam, recs in by_family.items()
    }
    total_weight = sum(family_weights.values())
    val_target = total_weight * val_ratio
    test_target = total_weight * test_ratio

    train_recs: list[StoryRecord] = []
    val_recs: list[StoryRecord] = []
    test_recs: list[StoryRecord] = []

    pinned_test_fams: list[str] = []
    free_fams: list[str] = []
    for fam in sorted(by_family.keys()):
        if any(r.gold_checked for r in by_family[fam]):
            pinned_test_fams.append(fam)
        else:
            free_fams.append(fam)

    test_weight = 0
    for fam in pinned_test_fams:
        test_recs.extend(by_family[fam])
        test_weight += family_weights[fam]

    rng = random.Random(seed)
    rng.shuffle(free_fams)

    val_weight = 0
    remaining = len(free_fams)

    for fam in free_fams:
        w = family_weights[fam]
        remaining -= 1
        # Always reserve at least one free family for train when train is still empty
        can_leave_train = bool(train_recs) or remaining >= 1
        if test_ratio > 0 and test_weight < test_target and can_leave_train:
            test_recs.extend(by_family[fam])
            test_weight += w
        elif val_ratio > 0 and val_weight < val_target and can_leave_train:
            val_recs.extend(by_family[fam])
            val_weight += w
        else:
            train_recs.extend(by_family[fam])

    verify_zero_family_leakage(train_recs, val_recs, test_recs)
    return DatasetSplit(train=train_recs, val=val_recs, test=test_recs)
