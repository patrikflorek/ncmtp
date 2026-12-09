"""Offline unit tests for Step 4D-3: Modernization pass and OpenAI Batch API driver."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

from ncmtp.data import (
    BATCH_ENDPOINT,
    BATCH_STATE_SCHEMA_VERSION,
    BatchJobInfo,
    BatchRoundRecord,
    BatchStageManifest,
    LLMResponse,
    OpenAIBatchDriver,
    ParagraphBatchState,
    StoryRecord,
    TokenUsage,
    apply_modernize_batch_results,
    assemble_translated_stories,
    build_chat_batch_request,
    build_modernize_system_prompt,
    build_modernize_user_prompt,
    build_system_prompt,
    load_translate_state,
    make_custom_id,
    modernize_story,
    parse_batch_output_jsonl,
    parse_custom_id,
    process_translate_batch_round,
    save_translate_state,
    write_batch_jsonl,
    write_modernize_batch_requests,
    write_translate_batch_requests,
)
from ncmtp.tokenizer.tokipona_tokenizer import TokiPonaTokenizer
from ncmtp.tokenizer.validator import TokiPonaValidator


class _MockClient:
    def __init__(self, responses: Sequence[str]):
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []
        self._idx = 0

    def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float | None = 0.2,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append([dict(m) for m in messages])
        text = self._responses[self._idx]
        self._idx += 1
        return LLMResponse(
            text=text,
            usage=TokenUsage(prompt_tokens=120, cached_tokens=90, completion_tokens=30),
        )


def _write_fake_batch_output(
    path: Path,
    entries: Sequence[tuple[str, str | None, dict | None]],
) -> Path:
    lines: list[str] = []
    for cid, text, err in entries:
        if err is not None:
            row = {
                "id": f"batch_req_{cid}",
                "custom_id": cid,
                "response": None,
                "error": err,
            }
        else:
            row = {
                "id": f"batch_req_{cid}",
                "custom_id": cid,
                "response": {
                    "status_code": 200,
                    "body": {
                        "choices": [{"message": {"content": text}}],
                        "usage": {
                            "prompt_tokens": 200,
                            "completion_tokens": 35,
                            "prompt_tokens_details": {"cached_tokens": 160},
                        },
                    },
                },
                "error": None,
            }
        lines.append(json.dumps(row, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def validator() -> TokiPonaValidator:
    return TokiPonaValidator(tokenizer=TokiPonaTokenizer())


def test_modernize_prompts_and_synchronous_spot_check():
    p1 = build_modernize_system_prompt()
    p2 = build_modernize_system_prompt()
    assert p1 == p2
    assert "modern English" in p1

    en_user = build_modernize_user_prompt(
        '"Prithee, betook thyself home," quoth he.',
        source_language="en",
        title="Ashputtel",
    )
    assert "English (en)" in en_user
    assert "Rewrite the following paragraph" in en_user

    sk_user = build_modernize_user_prompt(
        "Bol raz jeden chudobný kováč.",
        source_language="sk",
        title="Zlatovláska",
    )
    assert "Slovak (sk)" in sk_user
    assert "Translate and modernize the following Slovak paragraph" in sk_user

    story = StoryRecord(
        story_id="dobsinsky_001",
        tale_family_id="atu_700",
        title="Janko Hraško",
        region="central_europe",
        era="19th_century",
        source_license="public_domain",
        source_name="dobsinsky_povesti_1_4",
        source_ref="archive:prostonrodniesl01dobgoog",
        source_language="sk",
        source_paragraphs=[
            "Kde bolo, tam bolo, žil jeden chudobný človek.",
            "Jedného dňa sa im narodil malý synček Janko Hraško.",
        ],
    )
    client = _MockClient(
        [
            "```text\nOnce upon a time, a poor man lived in a small village.\n```",
            "One day, a tiny son named “Janko Hrasko” was born to them.",
        ]
    )
    res = modernize_story(story, client, use_previous_context=True)

    # Original record is untouched; modernized record preserves provenance and ASCII typography
    assert story.modern_english_paragraphs == []
    assert res.record.source_paragraphs == story.source_paragraphs
    assert res.record.modern_english_paragraphs == [
        "Once upon a time, a poor man lived in a small village.",
        'One day, a tiny son named "Janko Hrasko" was born to them.',
    ]
    assert res.usage == TokenUsage(
        prompt_tokens=240, cached_tokens=180, completion_tokens=60
    )
    # Second call receives first paragraph as read-only continuity context
    assert "chudobný človek" in client.calls[1][1]["content"]
    assert client.calls[0][0]["content"] == client.calls[1][0]["content"]


def test_custom_id_and_batch_jsonl_sharding(tmp_path):
    cid = make_custom_id("tp", "grimm_001_frog", 12, round_idx=2)
    assert cid == "tp::grimm_001_frog::p0012::r2"
    assert parse_custom_id(cid) == ("tp", "grimm_001_frog", 12, 2)

    with pytest.raises(ValueError, match="Malformed"):
        parse_custom_id("bad_id")

    req_gpt6 = build_chat_batch_request(
        cid,
        "gpt-6-luna",
        [{"role": "user", "content": "Hello"}],
        temperature=None,
        max_tokens=512,
        reasoning_effort="low",
    )
    assert req_gpt6["url"] == BATCH_ENDPOINT
    assert "temperature" not in req_gpt6["body"]
    assert req_gpt6["body"]["max_completion_tokens"] == 512
    assert req_gpt6["body"]["reasoning_effort"] == "low"

    req_gpt4 = build_chat_batch_request(
        cid,
        "gpt-4.1-mini",
        [{"role": "user", "content": "Hello"}],
        temperature=0.2,
        max_tokens=256,
        reasoning_effort="low",
    )
    assert req_gpt4["body"]["temperature"] == 0.2
    assert req_gpt4["body"]["max_tokens"] == 256
    assert "reasoning_effort" not in req_gpt4["body"]

    # Sharding writes part000 / part001 when exceeding max_requests_per_file
    paths = write_batch_jsonl(
        [req_gpt6, req_gpt6, req_gpt6],
        tmp_path / "batch_in.jsonl",
        max_requests_per_file=2,
    )
    assert [p.name for p in paths] == [
        "batch_in_part000.jsonl",
        "batch_in_part001.jsonl",
    ]
    assert len(paths[0].read_text(encoding="utf-8").splitlines()) == 2
    assert len(paths[1].read_text(encoding="utf-8").splitlines()) == 1


def test_modernize_batch_roundtrip_and_error_handling(tmp_path):
    s_en = StoryRecord(
        story_id="grimm_001",
        tale_family_id="atu_440",
        title="The Frog King",
        region="europe",
        era="19th_century",
        source_license="public_domain",
        source_language="en",
        source_paragraphs=[
            "In olden times when wishing still helped one, there lived a king.",
            "The king had a golden ball.",
        ],
    )
    s_sk = StoryRecord(
        story_id="dobs_001",
        tale_family_id="atu_700",
        title="Janko Hraško",
        region="central_europe",
        era="19th_century",
        source_license="public_domain",
        source_language="sk",
        source_paragraphs=["Bola raz jedna chudobná rodina."],
    )

    in_paths, count = write_modernize_batch_requests(
        [s_en, s_sk],
        tmp_path / "mod_in.jsonl",
        model="gpt-6-luna",
    )
    assert count == 3
    assert len(in_paths) == 1

    # Verify static system prompt across both EN and SK requests
    raw_reqs = [
        json.loads(line)
        for line in in_paths[0].read_text(encoding="utf-8").splitlines()
    ]
    assert len({r["body"]["messages"][0]["content"] for r in raw_reqs}) == 1
    assert raw_reqs[0]["custom_id"] == "mod::grimm_001::p0000::r0"
    assert raw_reqs[2]["custom_id"] == "mod::dobs_001::p0000::r0"

    out_file = _write_fake_batch_output(
        tmp_path / "mod_out.jsonl",
        [
            (
                "mod::grimm_001::p0000::r0",
                "Long ago, when wishes still came true, there lived a king.",
                None,
            ),
            (
                "mod::grimm_001::p0001::r0",
                None,
                {"code": "rate_limit", "message": "Temporary error"},
            ),
            (
                "mod::dobs_001::p0000::r0",
                "Once upon a time, there was a poor family.",
                None,
            ),
        ],
    )

    # Without fallback: complete Slovak story gets modern_english_paragraphs, incomplete Grimm stays empty
    updated, summary = apply_modernize_batch_results([s_en, s_sk], out_file)
    assert summary.total_paragraphs == 3
    assert summary.modernized_paragraphs == 2
    assert summary.failed_paragraphs == 1
    assert summary.failed_ids == ["mod::grimm_001::p0001::r0"]
    assert summary.usage.cached_tokens == 320
    assert updated[0].modern_english_paragraphs == []
    assert updated[1].modern_english_paragraphs == [
        "Once upon a time, there was a poor family."
    ]

    # With fallback_to_source_on_error=True: failed English paragraph falls back to source_paragraphs
    updated_fb, _ = apply_modernize_batch_results(
        [s_en, s_sk], out_file, fallback_to_source_on_error=True
    )
    assert updated_fb[0].modern_english_paragraphs == [
        "Long ago, when wishes still came true, there lived a king.",
        "The king had a golden ball.",
    ]


def test_translate_batch_multi_round_cfg_repair_and_assembly(tmp_path, validator):
    story = StoryRecord(
        story_id="ozaki_001",
        tale_family_id="atu_302",
        title="Momotaro",
        region="east_asia",
        era="traditional",
        source_license="public_domain",
        source_language="en",
        source_paragraphs=[
            "Old source para 0.",
            "Old source para 1.",
            "Old source para 2.",
        ],
        modern_english_paragraphs=[
            "Long ago, Momotaro lived in a small village near a mountain river.",
            "I see a giant peach floating on the clear water.",
            "This paragraph will keep failing validation.",
        ],
        proper_noun_map={"Momotaro": "Momotalo"},
    )

    # Round 0: write batch requests (uses modern_english_paragraphs + proper_noun_map + static prompt)
    r0_paths, states = write_translate_batch_requests(
        [story],
        tmp_path / "tp_r0_in.jsonl",
        model="gpt-6.1-terra",
        reasoning_effort="low",
    )
    assert len(r0_paths) == 1
    r0_reqs = [
        json.loads(line)
        for line in r0_paths[0].read_text(encoding="utf-8").splitlines()
    ]
    assert len(r0_reqs) == 3
    static_sys = build_system_prompt(validator.tokenizer)
    assert all(r["body"]["messages"][0]["content"] == static_sys for r in r0_reqs)
    assert "Momotaro -> Momotalo" in r0_reqs[0]["body"]["messages"][1]["content"]
    assert "Long ago, Momotaro" in r0_reqs[1]["body"]["messages"][1]["content"]

    # Round 0 outputs: p0 passes 1st-pass, p1 fails grammar ("mi li"), p2 fails lexicon ("dragon")
    r0_out = _write_fake_batch_output(
        tmp_path / "tp_r0_out.jsonl",
        [
            (
                "tp::ozaki_001::p0000::r0",
                "tenpo pini suli la, jan Momotalo li lon kulupu tomo lili lon poka pi nasin telo.",
                None,
            ),
            (
                "tp::ozaki_001::p0001::r0",
                "mi li lukin e kili suli lon telo.",
                None,
            ),
            (
                "tp::ozaki_001::p0002::r0",
                "jan li dragon.",
                None,
            ),
        ],
    )
    repair_r1, counts_r0 = process_translate_batch_round(
        states,
        r0_out,
        validator,
        round_idx=0,
        model="gpt-6.1-terra",
        max_retries=1,
    )
    assert counts_r0 == {
        "processed": 3,
        "validated": 1,
        "queued_for_repair": 2,
        "exhausted_or_error": 0,
    }
    assert len(repair_r1) == 2
    assert {r["custom_id"] for r in repair_r1} == {
        "tp::ozaki_001::p0001::r1",
        "tp::ozaki_001::p0002::r1",
    }

    # Verify repair request keeps static system prompt and includes exact Lark diagnostics
    p1_repair = next(
        r for r in repair_r1 if r["custom_id"] == "tp::ozaki_001::p0001::r1"
    )
    msgs = p1_repair["body"]["messages"]
    assert msgs[0]["content"] == static_sys
    assert msgs[-2] == {
        "role": "assistant",
        "content": "mi li lukin e kili suli lon telo.",
    }
    assert "Grammar error" in msgs[-1]["content"]
    assert "'li'" in msgs[-1]["content"]

    # Round 1 outputs: p1 repairs cleanly, p2 still fails -> dropped
    r1_out = _write_fake_batch_output(
        tmp_path / "tp_r1_out.jsonl",
        [
            (
                "tp::ozaki_001::p0001::r1",
                "mi lukin e kili suli lon telo.",
                None,
            ),
            (
                "tp::ozaki_001::p0002::r1",
                "akesi li 99.",
                None,
            ),
        ],
    )
    repair_r2, counts_r1 = process_translate_batch_round(
        states,
        r1_out,
        validator,
        round_idx=1,
        model="gpt-6.1-terra",
        max_retries=1,
    )
    assert repair_r2 == []
    assert counts_r1 == {
        "processed": 2,
        "validated": 1,
        "queued_for_repair": 0,
        "exhausted_or_error": 1,
    }

    # Assemble final records and verify strict bilingual alignment & stats
    assembled, stats = assemble_translated_stories(
        [story],
        states,
        validator,
        translator_model="gpt-6.1-terra",
    )
    assert len(assembled) == 1
    rec = assembled[0]
    assert rec.translator_model == "gpt-6.1-terra"
    assert rec.dropped_paragraph_indices == [2]
    assert len(rec.toki_pona_paragraphs) == 2
    assert rec.token_count == len(validator.tokenizer.encode(rec.text("toki_pona")))
    assert rec.aligned_pairs("modern_english") == [
        (
            "Long ago, Momotaro lived in a small village near a mountain river.",
            "tenpo pini suli la, jan Momotalo li lon kulupu tomo lili lon poka pi nasin telo.",
        ),
        (
            "I see a giant peach floating on the clear water.",
            "mi lukin e kili suli lon telo.",
        ),
    ]
    assert stats.total_paragraphs == 3
    assert stats.first_pass_valid == 1
    assert stats.repaired_valid == 1
    assert stats.failed_paragraphs == 1
    assert stats.total_attempts == 5
    assert stats.usage.prompt_tokens == 1000
    assert stats.usage.cached_tokens == 800
    assert stats.usage.completion_tokens == 175


def test_openai_batch_driver_offline_lifecycle(tmp_path):
    in_file = tmp_path / "req.jsonl"
    in_file.write_text('{"custom_id":"x"}\n', encoding="utf-8")

    # Inject a fake OpenAI SDK client to verify full upload -> submit -> poll -> download -> cancel
    poll_states = iter(
        [
            SimpleNamespace(
                id="batch_123",
                status="in_progress",
                input_file_id="file_in_1",
                output_file_id=None,
                error_file_id=None,
                request_counts={"total": 2, "completed": 1, "failed": 0},
            ),
            SimpleNamespace(
                id="batch_123",
                status="completed",
                input_file_id="file_in_1",
                output_file_id="file_out_1",
                error_file_id="file_err_1",
                request_counts={"total": 2, "completed": 2, "failed": 0},
            ),
        ]
    )

    created_batches: list[dict] = []

    def fake_files_create(file, purpose):
        assert purpose == "batch"
        assert file.read() == b'{"custom_id":"x"}\n'
        return SimpleNamespace(id="file_in_1")

    def fake_files_content(file_id):
        payload = (
            b'{"custom_id":"ok"}\n'
            if file_id == "file_out_1"
            else b'{"custom_id":"err"}\n'
        )
        return SimpleNamespace(read=lambda: payload)

    def fake_batches_create(**kwargs):
        created_batches.append(kwargs)
        return SimpleNamespace(
            id="batch_123",
            status="validating",
            input_file_id=kwargs["input_file_id"],
            output_file_id=None,
            error_file_id=None,
            request_counts={"total": 2, "completed": 0, "failed": 0},
        )

    def fake_batches_cancel(batch_id):
        return SimpleNamespace(
            id=batch_id,
            status="cancelling",
            input_file_id="file_in_1",
            output_file_id=None,
            error_file_id=None,
            request_counts={},
        )

    driver = OpenAIBatchDriver()
    driver._client = SimpleNamespace(
        files=SimpleNamespace(create=fake_files_create, content=fake_files_content),
        batches=SimpleNamespace(
            create=fake_batches_create,
            retrieve=lambda bid: next(poll_states),
            cancel=fake_batches_cancel,
        ),
    )

    submitted = driver.submit_batch(in_file, metadata={"stage": "modernize"})
    assert submitted.batch_id == "batch_123"
    assert submitted.status == "validating"
    assert not submitted.is_terminal
    assert created_batches[0]["endpoint"] == BATCH_ENDPOINT
    assert created_batches[0]["metadata"] == {"stage": "modernize"}

    seen_statuses: list[str] = []
    done = driver.wait_for_batch(
        "batch_123",
        poll_interval=0.0,
        on_poll=lambda info: seen_statuses.append(info.status),
    )
    assert seen_statuses == ["in_progress", "completed"]
    assert done.is_terminal
    assert done.output_file_id == "file_out_1"

    out_p, err_p = driver.download_results(
        done,
        tmp_path / "out.jsonl",
        error_output_path=tmp_path / "err.jsonl",
    )
    assert (
        out_p is not None
        and out_p.read_text(encoding="utf-8") == '{"custom_id":"ok"}\n'
    )
    assert (
        err_p is not None
        and err_p.read_text(encoding="utf-8") == '{"custom_id":"err"}\n'
    )

    cancelled = driver.cancel_batch("batch_123")
    assert cancelled.status == "cancelling"

    # parse_batch_output_jsonl raises clearly on missing files
    with pytest.raises(FileNotFoundError):
        parse_batch_output_jsonl(tmp_path / "does_not_exist.jsonl")


def test_translate_state_persistence_deduplicates_system_prompt_and_resumes_rounds(
    tmp_path, validator
):
    stories = [
        StoryRecord(
            story_id="grimm_001",
            tale_family_id="atu_709",
            title="Snow White",
            region="europe",
            era="19th_century",
            source_license="public_domain",
            source_paragraphs=[
                "A queen looked into a mirror.",
                "A fox ran to the river.",
            ],
            modern_english_paragraphs=[
                "A queen looked into a mirror.",
                "A fox ran to the river.",
            ],
        )
    ]
    sys_prompt = build_system_prompt(validator.tokenizer)
    _, states = write_translate_batch_requests(
        stories,
        tmp_path / "r0.jsonl",
        model="gpt-6-luna",
        system_prompt=sys_prompt,
    )

    # Round 0: p0 passes immediately; p1 fails with 'mi li' and queues Round 1 repair
    r0_out = _write_fake_batch_output(
        tmp_path / "r0_out.jsonl",
        [
            (
                make_custom_id("tp", "grimm_001", 0, round_idx=0),
                "meli lawa suli li lukin lon ilo jasima.",
                None,
            ),
            (
                make_custom_id("tp", "grimm_001", 1, round_idx=0),
                "mi li tawa nasin telo.",
                None,
            ),
        ],
    )
    repair_r1, counts_r0 = process_translate_batch_round(
        states,
        r0_out,
        validator,
        round_idx=0,
        model="gpt-6-luna",
        max_retries=2,
    )
    assert counts_r0 == {
        "processed": 2,
        "validated": 1,
        "queued_for_repair": 1,
        "exhausted_or_error": 0,
    }
    assert len(repair_r1) == 1

    # Persist state across a simulated process restart
    state_path = tmp_path / "translate_state.jsonl"
    save_translate_state(states, state_path)

    # Verify the shared system prompt appears only once in the serialized file (in _meta header)
    raw_text = state_path.read_text(encoding="utf-8")
    assert raw_text.count("CANONICAL FAIRY-TALE GLOSSARY") == 1
    assert not state_path.with_suffix(".jsonl.tmp").exists()

    reloaded = load_translate_state(state_path)
    assert reloaded == states

    # Resume Round 1 directly from reloaded state and assemble final stories
    r1_out = _write_fake_batch_output(
        tmp_path / "r1_out.jsonl",
        [
            (
                make_custom_id("tp", "grimm_001", 1, round_idx=1),
                "soweli loje sona li tawa nasin telo.",
                None,
            )
        ],
    )
    repair_r2, counts_r1 = process_translate_batch_round(
        reloaded,
        r1_out,
        validator,
        round_idx=1,
        model="gpt-6-luna",
        max_retries=2,
    )
    assert repair_r2 == []
    assert counts_r1["validated"] == 1

    assembled, stats = assemble_translated_stories(
        stories, reloaded, validator, translator_model="gpt-6-luna"
    )
    assert len(assembled) == 1
    assert assembled[0].dropped_paragraph_indices == []
    assert assembled[0].toki_pona_paragraphs == [
        "meli lawa suli li lukin lon ilo jasima.",
        "soweli loje sona li tawa nasin telo.",
    ]
    assert stats.first_pass_valid == 1
    assert stats.repaired_valid == 1
    assert stats.failed_paragraphs == 0


def test_translate_state_persistence_handles_mixed_prompts_and_errors(tmp_path):
    st_a = ParagraphBatchState(
        story_id="s1",
        para_idx=0,
        source_text="hello",
        messages=[
            {"role": "system", "content": "SYS_A"},
            {"role": "user", "content": "U1"},
        ],
        valid=True,
        first_pass_valid=True,
        toki_pona_text="toki!",
        token_count=2,
        attempts=1,
        usage=TokenUsage(prompt_tokens=10, cached_tokens=5, completion_tokens=3),
    )
    st_b = ParagraphBatchState(
        story_id="s2",
        para_idx=0,
        source_text="world",
        messages=[
            {"role": "system", "content": "SYS_B_CUSTOM"},
            {"role": "user", "content": "U2"},
        ],
        errors=["bad word"],
        attempts=1,
    )
    path = tmp_path / "mixed.jsonl"
    save_translate_state({("s1", 0): st_a, ("s2", 0): st_b}, path)
    loaded = load_translate_state(path)
    assert loaded[("s1", 0)] == st_a
    assert loaded[("s2", 0)] == st_b

    # Missing file & corrupt schema version / count mismatch raise cleanly
    with pytest.raises(FileNotFoundError):
        load_translate_state(tmp_path / "missing.jsonl")

    bad_ver = tmp_path / "bad_ver.jsonl"
    bad_ver.write_text(
        json.dumps({"_meta": True, "schema_version": 999, "num_paragraphs": 0}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="schema_version"):
        load_translate_state(bad_ver)

    bad_count = tmp_path / "bad_count.jsonl"
    bad_count.write_text(
        json.dumps(
            {
                "_meta": True,
                "schema_version": BATCH_STATE_SCHEMA_VERSION,
                "num_paragraphs": 5,
                "shared_system_prompt": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="State count mismatch"):
        load_translate_state(bad_count)


def test_batch_stage_manifest_roundtrip_and_round_management(tmp_path):
    manifest = BatchStageManifest(
        stage="translate_val",
        model="gpt-6.1-terra",
        max_retries=2,
        reasoning_effort="low",
        temperature=None,
    )
    assert manifest.latest_round() is None
    assert manifest.get_round(0) is None

    r0 = BatchRoundRecord(
        round_idx=0,
        input_files=["r0_part000.jsonl", "r0_part001.jsonl"],
        jobs=[
            BatchJobInfo(
                batch_id="batch_a",
                status="completed",
                input_file_id="file_a",
                output_file_id="out_a",
                request_counts={"total": 10, "completed": 10, "failed": 0},
            ),
            BatchJobInfo(
                batch_id="batch_b",
                status="in_progress",
                input_file_id="file_b",
                request_counts={"total": 5, "completed": 2, "failed": 0},
            ),
        ],
    )
    assert r0.is_submitted
    assert not r0.all_terminal
    assert not r0.all_completed

    manifest.upsert_round(r0)
    manifest_path = tmp_path / "stage_manifest.json"
    manifest.save(manifest_path)

    loaded = BatchStageManifest.load(manifest_path)
    assert loaded.stage == "translate_val"
    assert loaded.model == "gpt-6.1-terra"
    assert loaded.temperature is None
    assert loaded.latest_round() is not None
    assert loaded.latest_round().round_idx == 0
    assert loaded.get_round(0).jobs[0].batch_id == "batch_a"
    assert loaded.get_round(0).jobs[1].status == "in_progress"

    # Upserting round 0 updates in place; adding round 1 keeps rounds sorted
    r0_done = BatchRoundRecord(
        round_idx=0,
        input_files=r0.input_files,
        jobs=[
            r0.jobs[0],
            BatchJobInfo(
                batch_id="batch_b",
                status="completed",
                input_file_id="file_b",
                output_file_id="out_b",
                request_counts={"total": 5, "completed": 5, "failed": 0},
            ),
        ],
        output_files=["r0_out_0.jsonl", "r0_out_1.jsonl"],
        processed=True,
        summary={"processed": 15, "validated": 14, "queued_for_repair": 1},
    )
    assert r0_done.all_terminal
    assert r0_done.all_completed

    loaded.upsert_round(BatchRoundRecord(round_idx=1, input_files=["r1.jsonl"]))
    loaded.upsert_round(r0_done)
    loaded.save(manifest_path)

    final = BatchStageManifest.load(manifest_path)
    assert [r.round_idx for r in final.rounds] == [0, 1]
    assert final.get_round(0).processed is True
    assert final.latest_round().round_idx == 1
    assert not final.latest_round().is_submitted

    with pytest.raises(FileNotFoundError):
        BatchStageManifest.load(tmp_path / "nope.json")
