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


def test_story_record_multilingual_alignment_and_backward_compat(tmp_path):
    rec = StoryRecord(
        story_id="dobsinsky_001",
        tale_family_id="atu_700",
        title="Janko Hraško",
        region="central_europe",
        era="19th_century",
        source_license="public_domain",
        source_name="dobsinsky_povesti",
        source_ref="archive:prostonrodniesl01dobgoog",
        source_language="sk",
        source_paragraphs=[
            "Kde bolo, tam bolo, bol jeden chudobný človek.",
            "Chlapček bol malý ako hrášok.",
            "Jedného dňa sa vybral do sveta.",
        ],
        modern_english_paragraphs=[
            "Once upon a time, there was a poor man.",
            "The little boy was as small as a pea.",
            "One day he set out into the world.",
        ],
        toki_pona_paragraphs=[
            "tenpo pini la, jan pi mani ala li lon.",
            "tenpo suno wan la, ona li tawa ma ante.",
        ],
        dropped_paragraph_indices=[1],
        proper_noun_map={"Janko Hraško": "Janko Lasiko"},
        translator_model="gpt-6.1-terra",
        token_count=20,
    )

    out_file = tmp_path / "sk_stories.jsonl"
    save_jsonl([rec], out_file)
    loaded = load_jsonl(out_file)
    assert loaded == [rec]

    assert rec.translation_input_paragraphs() == rec.modern_english_paragraphs
    assert rec.text("modern_english") == "\n".join(rec.modern_english_paragraphs)
    assert rec.aligned_pairs() == [
        (
            "Once upon a time, there was a poor man.",
            "tenpo pini la, jan pi mani ala li lon.",
        ),
        (
            "One day he set out into the world.",
            "tenpo suno wan la, ona li tawa ma ante.",
        ),
    ]
    assert rec.aligned_pairs(source_field="source") == [
        (
            "Kde bolo, tam bolo, bol jeden chudobný človek.",
            "tenpo pini la, jan pi mani ala li lon.",
        ),
        (
            "Jedného dňa sa vybral do sveta.",
            "tenpo suno wan la, ona li tawa ma ante.",
        ),
    ]

    # Backward-compatible loading of legacy JSONL dict without new fields
    legacy_dict = {
        "story_id": "legacy_001",
        "tale_family_id": "fam_legacy",
        "title": "Legacy Tale",
        "region": "europe",
        "era": "19th_century",
        "source_license": "public_domain",
        "source_paragraphs": ["Once upon a time."],
    }
    legacy = StoryRecord.from_dict(legacy_dict)
    assert legacy.source_language == "en"
    assert legacy.source_ref == ""
    assert legacy.modern_english_paragraphs == []
    assert legacy.dropped_paragraph_indices == []
    assert legacy.proper_noun_map == {}
    assert legacy.translator_model == ""
    assert legacy.translation_input_paragraphs() == ["Once upon a time."]


def test_story_record_validation_catches_bad_language_and_misalignment():
    bad_lang = StoryRecord(
        story_id="s_lang",
        tale_family_id="fam_1",
        title="Bad Lang",
        region="europe",
        era="19th_century",
        source_license="public_domain",
        source_language="  ",
    )
    with pytest.raises(ValueError, match="source_language"):
        bad_lang.validate_metadata()

    bad_mod_len = StoryRecord(
        story_id="s_mod",
        tale_family_id="fam_1",
        title="Mod Len",
        region="europe",
        era="19th_century",
        source_license="public_domain",
        source_paragraphs=["p0", "p1"],
        modern_english_paragraphs=["m0"],
    )
    with pytest.raises(ValueError, match="modern_english_paragraphs length"):
        bad_mod_len.validate_metadata()

    bad_drop_oob = StoryRecord(
        story_id="s_oob",
        tale_family_id="fam_1",
        title="Drop OOB",
        region="europe",
        era="19th_century",
        source_license="public_domain",
        source_paragraphs=["p0", "p1"],
        dropped_paragraph_indices=[2],
    )
    with pytest.raises(ValueError, match="out of range"):
        bad_drop_oob.validate_metadata()

    bad_drop_dup = StoryRecord(
        story_id="s_dup",
        tale_family_id="fam_1",
        title="Drop Dup",
        region="europe",
        era="19th_century",
        source_license="public_domain",
        source_paragraphs=["p0", "p1"],
        dropped_paragraph_indices=[0, 0],
    )
    with pytest.raises(ValueError, match="Duplicate index"):
        bad_drop_dup.validate_metadata()

    bad_tp_align = StoryRecord(
        story_id="s_align",
        tale_family_id="fam_1",
        title="TP Align",
        region="europe",
        era="19th_century",
        source_license="public_domain",
        source_paragraphs=["p0", "p1", "p2"],
        toki_pona_paragraphs=["jan li lon."],
        dropped_paragraph_indices=[1],
    )
    with pytest.raises(ValueError, match="alignment mismatch"):
        bad_tp_align.validate_metadata()
