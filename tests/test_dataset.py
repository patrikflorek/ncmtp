"""Unit tests for StoryRecord JSONL I/O, deduplication, and tale_family_id splitting."""

import pytest

from ncmtp.data import (
    StoryRecord,
    deduplicate_stories,
    load_jsonl,
    save_jsonl,
    split_by_tale_family,
    verify_zero_family_leakage,
)


def _make_story(
    story_id: str,
    family_id: str,
    tp_text: str = "jan lili li moku e kili lili. ona li tawa tomo.",
    token_count: int = 100,
    gold_checked: bool = False,
) -> StoryRecord:
    return StoryRecord(
        story_id=story_id,
        tale_family_id=family_id,
        title=f"Title {story_id}",
        region="europe",
        era="19th_century",
        source_license="public_domain",
        source_name="grimm",
        source_paragraphs=["Once upon a time."],
        toki_pona_paragraphs=[tp_text],
        token_count=token_count,
        gold_checked=gold_checked,
    )


def test_jsonl_roundtrip_and_metadata_validation(tmp_path):
    records = [
        _make_story("s1", "fam_cinderella", gold_checked=True),
        _make_story("s2", "fam_red_riding_hood", token_count=250),
    ]
    out_file = tmp_path / "stories.jsonl"
    written = save_jsonl(records, out_file)
    assert written == 2

    loaded = load_jsonl(out_file)
    assert loaded == records

    bad = _make_story("s3", "   ")
    with pytest.raises(ValueError, match="tale_family_id"):
        bad.validate_metadata()


def test_deduplicate_exact_and_near_duplicates():
    base_text = (
        "tenpo pini suli la jan lili wan li lon ma kasi suli. "
        "ona li lukin e soweli lili li pana e kili suwi tawa ona."
    )
    near_dup_text = (
        "tenpo pini suli la jan lili wan li lon ma kasi suli. "
        "ona li lukin e soweli lili li pana e kili pona tawa ona."
    )
    distinct_text = (
        "jan lawa suli li jo e tomo kiwen lon nena suli. "
        "akesi seli li kama li wile utala e jan ale pi ma ni."
    )

    r_exact_1 = _make_story("a_short", "fam_1", tp_text=base_text)
    r_exact_2 = _make_story("b_gold", "fam_1", tp_text=base_text, gold_checked=True)
    r_near = _make_story("c_near", "fam_1", tp_text=near_dup_text)
    r_distinct = _make_story("d_other", "fam_2", tp_text=distinct_text)

    kept, dropped = deduplicate_stories(
        [r_exact_1, r_exact_2, r_near, r_distinct],
        text_field="toki_pona",
        shingle_size=4,
        jaccard_threshold=0.7,
    )
    kept_ids = {r.story_id for r in kept}
    assert kept_ids == {"b_gold", "d_other"}
    assert set(dropped) == {"a_short", "c_near"}


def test_split_by_tale_family_zero_leakage_and_gold_pinning():
    records = [
        # Two Cinderella variants MUST stay in the same split
        _make_story("grimm_cinderella", "atu_510a", token_count=300),
        _make_story("perrault_cinderella", "atu_510a", token_count=300),
        # Gold-checked family MUST be pinned to Test
        _make_story("aesop_fox", "perry_015", token_count=200, gold_checked=True),
        _make_story("aesop_fox_v2", "perry_015", token_count=200),
    ]
    # Add 16 more independent families
    for i in range(16):
        records.append(_make_story(f"tale_{i:02d}", f"fam_{i:02d}", token_count=250))

    split = split_by_tale_family(records, val_ratio=0.15, test_ratio=0.15, seed=42)
    verify_zero_family_leakage(split.train, split.val, split.test)

    # All stories accounted for
    assert len(split.train) + len(split.val) + len(split.test) == len(records)
    assert len(split.train) > 0 and len(split.val) > 0 and len(split.test) > 0

    # Both Cinderella variants reside in the exact same split
    cinderella_splits = [
        name
        for name, subset in (
            ("train", split.train),
            ("val", split.val),
            ("test", split.test),
        )
        if any(r.tale_family_id == "atu_510a" for r in subset)
    ]
    assert len(cinderella_splits) == 1

    # Entire gold-checked family is pinned to Test
    test_ids = {r.story_id for r in split.test}
    assert {"aesop_fox", "aesop_fox_v2"}.issubset(test_ids)

    # Deterministic regardless of input order
    split_reversed = split_by_tale_family(
        list(reversed(records)), val_ratio=0.15, test_ratio=0.15, seed=42
    )
    assert [r.story_id for r in split.train] == [
        r.story_id for r in split_reversed.train
    ]
    assert [r.story_id for r in split.val] == [r.story_id for r in split_reversed.val]
    assert [r.story_id for r in split.test] == [r.story_id for r in split_reversed.test]

    summary = split.summary()
    assert (
        summary["train"]["families"]
        + summary["val"]["families"]
        + summary["test"]["families"]
        == 18
    )


def test_duplicate_story_id_and_leakage_verifier():
    r1 = _make_story("dup_id", "fam_1")
    r2 = _make_story("dup_id", "fam_2")
    with pytest.raises(ValueError, match="Duplicate story_id"):
        split_by_tale_family([r1, r2])

    a = _make_story("s1", "shared_fam")
    b = _make_story("s2", "shared_fam")
    with pytest.raises(ValueError, match="tale_family_id leakage"):
        verify_zero_family_leakage([a], [b], [])
