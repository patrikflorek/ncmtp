"""Offline unit tests for Step 4D-3: Modernization pass and OpenAI Batch API driver."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

from ncmtp.data import (
    BATCH_ENDPOINT,
    LLMResponse,
    OpenAIBatchDriver,
    StoryRecord,
    TokenUsage,
    apply_modernize_batch_results,
    assemble_translated_stories,
    build_chat_batch_request,
    build_modernize_system_prompt,
    build_modernize_user_prompt,
    build_system_prompt,
    make_custom_id,
    modernize_story,
    parse_batch_output_jsonl,
    parse_custom_id,
    process_translate_batch_round,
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
    assert [p.name for p in paths] == ["batch_in_part000.jsonl", "batch_in_part001.jsonl"]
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
    p1_repair = next(r for r in repair_r1 if r["custom_id"] == "tp::ozaki_001::p0001::r1")
    msgs = p1_repair["body"]["messages"]
    assert msgs[0]["content"] == static_sys
    assert msgs[-2] == {"role": "assistant", "content": "mi li lukin e kili suli lon telo."}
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
    assert out_p is not None and out_p.read_text(encoding="utf-8") == '{"custom_id":"ok"}\n'
    assert err_p is not None and err_p.read_text(encoding="utf-8") == '{"custom_id":"err"}\n'

    cancelled = driver.cancel_batch("batch_123")
    assert cancelled.status == "cancelling"

    # parse_batch_output_jsonl raises clearly on missing files
    with pytest.raises(FileNotFoundError):
        parse_batch_output_jsonl(tmp_path / "does_not_exist.jsonl")
