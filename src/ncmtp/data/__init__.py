"""Fairy-tale dataset schema, deduplication, and family-level splitting utilities."""

from ncmtp.data.dataset import (
    DatasetSplit,
    StoryRecord,
    deduplicate_stories,
    load_jsonl,
    save_jsonl,
    split_by_tale_family,
    verify_zero_family_leakage,
)

__all__ = [
    "DatasetSplit",
    "StoryRecord",
    "deduplicate_stories",
    "load_jsonl",
    "save_jsonl",
    "split_by_tale_family",
    "verify_zero_family_leakage",
]
