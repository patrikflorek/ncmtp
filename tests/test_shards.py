"""Unit tests for binary uint16 token shard packing, manifest, and memmap reading."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ncmtp.data import (
    MANIFEST_FILENAME,
    SHARD_DTYPE,
    DatasetSplit,
    StoryRecord,
    compute_vocab_sha256,
    load_manifest,
    load_shard,
    pack_jsonl_splits,
    pack_split,
    pack_splits,
    save_jsonl,
    verify_shards,
)
from ncmtp.tokenizer import TokiPonaTokenizer, TokiPonaValidator


def _make_story(
    story_id: str,
    family_id: str,
    paragraphs: list[str],
    *,
    region: str = "europe",
    source_language: str = "en",
    translator_model: str = "gpt-6-luna",
    gold_checked: bool = False,
) -> StoryRecord:
    return StoryRecord(
        story_id=story_id,
        tale_family_id=family_id,
        title=f"Title {story_id}",
        region=region,
        era="19th_century",
        source_license="public_domain",
        source_name="grimm",
        source_language=source_language,
        source_paragraphs=[f"Source paragraph {i}." for i in range(len(paragraphs))],
        toki_pona_paragraphs=paragraphs,
        translator_model=translator_model,
        gold_checked=gold_checked,
    )


def _sample_split() -> DatasetSplit:
    train = [
        _make_story(
            "grimm_001",
            "atu_510a",
            [
                "tenpo pini suli la jan lili wan li lon ma kasi suli.",
                'ona li toki e ni: "mi wile tawa tomo pi jan lawa suli!"',
                "soweli lili li kama li pana e kili suwi tawa ona.",
            ],
            region="europe",
            translator_model="gpt-6-luna",
        ),
        _make_story(
            "dobsinsky_001",
            "atu_700",
            [
                "jan Janko li lili mute. taso ona li wawa mute.",
                "tenpo suno wan la ona li tawa ma ante li lukin e nena suli.",
            ],
            region="central_europe",
            source_language="sk",
            translator_model="gpt-6-luna",
        ),
    ]
    val = [
        _make_story(
            "aesop_001",
            "perry_015",
            [
                "soweli li lukin e kili lon kasi suli. ona li ken ala jo e kili.",
            ],
            region="mediterranean",
            translator_model="gpt-6.1-terra",
        )
    ]
    test = [
        _make_story(
            "ozaki_001",
            "atu_302",
            [
                "jan Momotalo li tawa ma pi akesi ike.",
                "waso en soweli li kama poka ona li pona e ona.",
            ],
            region="east_asia",
            translator_model="gpt-6.1-terra",
            gold_checked=True,
        )
    ]
    return DatasetSplit(train=train, val=val, test=test)


def test_pack_splits_roundtrip_manifest_and_verify(tmp_path):
    tok = TokiPonaTokenizer()
    val = TokiPonaValidator(tokenizer=tok)
    split = _sample_split()

    manifest = pack_splits(split, tmp_path, tokenizer=tok, validator=val)

    # All expected files exist on disk
    for fname in ("train.bin", "val.bin", "test.bin", MANIFEST_FILENAME):
        assert (tmp_path / fname).is_file()

    assert manifest.dtype == "uint16"
    assert manifest.byte_order == "little"
    assert manifest.append_eos is True
    assert manifest.validated is True
    assert manifest.tokenizer.vocab_size == tok.vocab_size
    assert manifest.tokenizer.pad_token_id == tok.pad_token_id
    assert manifest.tokenizer.eos_token_id == tok.eos_token_id
    assert manifest.tokenizer.newline_token_id == tok.token_to_id["\n"]
    assert manifest.tokenizer.vocab_sha256 == compute_vocab_sha256(tok)

    assert manifest.total_stories == 4
    assert manifest.total_families == 4
    assert manifest.splits["train"].num_stories == 2
    assert manifest.splits["train"].num_paragraphs == 5
    assert manifest.splits["train"].source_languages == {"en": 1, "sk": 1}
    assert manifest.splits["train"].regions == {"central_europe": 1, "europe": 1}
    assert manifest.splits["test"].num_gold_stories == 1
    assert manifest.splits["test"].translator_models == {"gpt-6.1-terra": 1}

    # Verify manifest JSON round-trip and full shard verification (including round-trip decode)
    reloaded = load_manifest(tmp_path)
    assert reloaded.to_dict() == manifest.to_dict()
    verified = verify_shards(
        tmp_path, tokenizer=tok, check_sha256=True, check_roundtrip=True
    )
    assert verified.total_tokens == manifest.total_tokens

    # Inspect memmapped train shard: exact lossless decode, EOS placement, paragraph splitting
    train_shard = load_shard(tmp_path, "train", tokenizer=tok)
    assert train_shard.tokens.dtype == SHARD_DTYPE
    assert len(train_shard) == manifest.splits["train"].num_tokens
    assert train_shard.num_stories == 2
    assert train_shard.story_index("dobsinsky_001") == 1

    # Every story ends with EOS in the binary stream and decodes losslessly without EOS
    for idx, rec in enumerate(split.train):
        with_eos = train_shard.get_story_tokens(idx, include_eos=True)
        no_eos = train_shard.get_story_tokens(idx, include_eos=False)
        assert int(with_eos[-1]) == tok.eos_token_id
        assert len(with_eos) == len(no_eos) + 1
        assert train_shard.decode_story(idx, tok) == "\n".join(rec.toki_pona_paragraphs)

        # Paragraph slicing matches original paragraphs 1-to-1
        para_slices = train_shard.get_story_paragraphs(idx)
        assert len(para_slices) == len(rec.toki_pona_paragraphs)
        decoded_paras = [tok.decode(p.tolist()) for p in para_slices]
        assert decoded_paras == rec.toki_pona_paragraphs


def test_vqvae_story_windows_and_ar_blocks(tmp_path):
    tok = TokiPonaTokenizer()
    split = _sample_split()
    pack_splits(split, tmp_path, tokenizer=tok)

    train_shard = load_shard(tmp_path, "train", tokenizer=tok)

    # 1. Stage-1 VQ-VAE story-bounded windowing (context_length=64)
    # Story 0 is shorter than 64 tokens -> right-padded with PAD (0), never leaks into Story 1
    s0_with_eos = train_shard.get_story_tokens(0, include_eos=True)
    assert len(s0_with_eos) < 64

    win_full = train_shard.extract_story_window(0, start_offset=0, context_length=64)
    assert win_full.shape == (64,)
    assert win_full.dtype == SHARD_DTYPE
    assert np.array_equal(win_full[: len(s0_with_eos)], s0_with_eos)
    assert np.all(win_full[len(s0_with_eos) :] == tok.pad_token_id)

    # Random mid-story offset with exact non-padded window
    win_mid = train_shard.extract_story_window(0, start_offset=5, context_length=8)
    assert win_mid.shape == (8,)
    assert np.array_equal(win_mid, s0_with_eos[5:13])

    with pytest.raises(ValueError, match="start_offset"):
        train_shard.extract_story_window(
            0, start_offset=len(s0_with_eos), context_length=8
        )

    # 2. Session 5 AR reference LM flat shifted (x, y) blocks
    block_size = 16
    assert (
        train_shard.max_ar_start_offset(block_size) == len(train_shard) - block_size - 1
    )
    assert (
        train_shard.num_nonoverlapping_ar_blocks(block_size)
        == (len(train_shard) - 1) // block_size
    )

    x, y = train_shard.get_ar_block(offset=3, block_size=block_size)
    assert x.shape == (block_size,)
    assert y.shape == (block_size,)
    assert np.array_equal(x[1:], y[:-1])
    assert np.array_equal(x, train_shard.tokens[3 : 3 + block_size])
    assert np.array_equal(y, train_shard.tokens[4 : 4 + block_size])

    with pytest.raises(ValueError, match="out of range"):
        train_shard.get_ar_block(
            offset=len(train_shard) - block_size, block_size=block_size
        )


def test_pack_jsonl_splits_and_empty_split_memmap(tmp_path):
    tok = TokiPonaTokenizer()
    split = _sample_split()

    jsonl_dir = tmp_path / "jsonl"
    train_p = jsonl_dir / "train.jsonl"
    val_p = jsonl_dir / "val.jsonl"
    test_p = jsonl_dir / "test.jsonl"

    save_jsonl(split.train, train_p)
    save_jsonl([], val_p)  # Empty val split must pack & load cleanly without mmap error
    save_jsonl(split.test, test_p)

    shard_dir = tmp_path / "shards"
    manifest = pack_jsonl_splits(train_p, val_p, test_p, shard_dir, tokenizer=tok)

    assert manifest.splits["val"].num_tokens == 0
    assert manifest.splits["val"].num_stories == 0
    assert manifest.splits["val"].num_bytes == 0

    val_shard = load_shard(shard_dir, "val", tokenizer=tok)
    assert len(val_shard) == 0
    assert val_shard.num_stories == 0
    assert val_shard.tokens.dtype == SHARD_DTYPE
    assert val_shard.num_nonoverlapping_ar_blocks(16) == 0
    with pytest.raises(ValueError, match="need at least"):
        val_shard.get_ar_block(0, 16)

    verify_shards(shard_dir, tokenizer=tok, check_sha256=True, check_roundtrip=True)


def test_validation_gate_leakage_and_empty_record_errors(tmp_path):
    tok = TokiPonaTokenizer()

    # 1. Invalid Toki Pona grammar ('mi li') must be rejected when validate=True
    bad_grammar = _make_story("bad_1", "fam_bad", ["mi li moku e kili."])
    with pytest.raises(ValueError, match="Validation failed"):
        pack_split(
            [bad_grammar], tmp_path / "bad.bin", split_name="train", tokenizer=tok
        )

    # 2. Cross-split tale_family_id leakage must be rejected before writing
    s1 = _make_story("s1", "shared_atu_123", ["jan lili li lon tomo."])
    s2 = _make_story("s2", "shared_atu_123", ["soweli li lon ma kasi."])
    leaked = DatasetSplit(train=[s1], val=[s2], test=[])
    with pytest.raises(ValueError, match="tale_family_id leakage"):
        pack_splits(leaked, tmp_path / "leaked", tokenizer=tok)

    # 3. Empty toki_pona_paragraphs raises unless skip_empty=True
    empty_story = _make_story("empty_1", "fam_empty", [])
    with pytest.raises(ValueError, match="no non-empty toki_pona_paragraphs"):
        pack_split(
            [empty_story], tmp_path / "e1.bin", split_name="train", tokenizer=tok
        )

    meta = pack_split(
        [empty_story],
        tmp_path / "e2.bin",
        split_name="train",
        tokenizer=tok,
        skip_empty=True,
    )
    assert meta.num_stories == 0
    assert meta.num_tokens == 0


def test_verify_shards_detects_corruption_and_tokenizer_drift(tmp_path):
    tok = TokiPonaTokenizer()
    split = _sample_split()
    pack_splits(split, tmp_path, tokenizer=tok)

    # Corrupt one byte in train.bin -> SHA-256 verification must catch it
    train_bin = tmp_path / "train.bin"
    raw = bytearray(train_bin.read_bytes())
    raw[0] ^= 0x01
    train_bin.write_bytes(bytes(raw))

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_shards(tmp_path, tokenizer=tok, check_sha256=True)

    # Restore clean shards, then tamper with tokenizer vocab_sha256 in manifest.json
    pack_splits(split, tmp_path, tokenizer=tok)
    manifest_path = tmp_path / MANIFEST_FILENAME
    manifest_dict = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_dict["tokenizer"]["vocab_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest_dict), encoding="utf-8")

    with pytest.raises(ValueError, match="Tokenizer does not match shard manifest"):
        load_shard(tmp_path, "train", tokenizer=tok)


def test_append_eos_false_validate_false_and_duplicate_id_guards(tmp_path):
    tok = TokiPonaTokenizer()
    split = _sample_split()

    out_dir = tmp_path / "no_eos"
    manifest = pack_splits(
        split,
        out_dir,
        tokenizer=tok,
        validate=False,
        append_eos=False,
    )
    assert manifest.append_eos is False
    assert manifest.validated is False
    assert manifest.validation_mode == "none"

    train_shard = load_shard(out_dir, "train", tokenizer=tok)
    s0 = train_shard.get_story_tokens(0, include_eos=True)
    assert int(s0[-1]) != tok.eos_token_id
    assert len(s0) == train_shard.get_story_span(0).content_tokens
    verify_shards(out_dir, tokenizer=tok, check_sha256=True, check_roundtrip=True)

    # Duplicate story_id inside the same split is rejected
    dup_a = _make_story("same_id", "fam_a", ["jan li moku."])
    dup_b = _make_story("same_id", "fam_b", ["soweli li lape."])
    with pytest.raises(ValueError, match="Duplicate story_id"):
        pack_split(
            [dup_a, dup_b], tmp_path / "dup.bin", split_name="train", tokenizer=tok
        )
