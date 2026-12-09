"""Offline unit tests for fairy-tale translation prompts, client, and validator auto-repair."""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace

import pytest

from ncmtp.data import (
    BACK_TRANSLATE_SYSTEM_PROMPT,
    FAIRY_TALE_EXEMPLARS,
    FAIRY_TALE_GLOSSARY,
    LLMResponse,
    OpenAICompatibleClient,
    StoryRecord,
    TokenUsage,
    TranslationStats,
    TranslatorClient,
    back_translate,
    build_system_prompt,
    translate_paragraph_with_repair,
    translate_story,
)
from ncmtp.data.translate import _extract_usage, _resolve_api_key
from ncmtp.tokenizer.tokipona_tokenizer import TokiPonaTokenizer
from ncmtp.tokenizer.validator import TokiPonaValidator


class MockTranslatorClient:
    """Deterministic offline TranslatorClient recording every message history."""

    def __init__(self, responses: Sequence[str | LLMResponse]):
        self._responses = [
            r
            if isinstance(r, LLMResponse)
            else LLMResponse(
                text=r,
                usage=TokenUsage(
                    prompt_tokens=100, cached_tokens=80, completion_tokens=20
                ),
            )
            for r in responses
        ]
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
        if self._idx >= len(self._responses):
            raise AssertionError("MockTranslatorClient ran out of scripted responses")
        resp = self._responses[self._idx]
        self._idx += 1
        return resp


@pytest.fixture(scope="module")
def tokenizer():
    return TokiPonaTokenizer()


@pytest.fixture(scope="module")
def validator(tokenizer):
    return TokiPonaValidator(tokenizer=tokenizer)


def test_every_glossary_entry_is_valid_toki_pona(tokenizer, validator):
    assert len(FAIRY_TALE_GLOSSARY) >= 20
    for english, tp_phrase in FAIRY_TALE_GLOSSARY:
        ids = tokenizer.encode(tp_phrase)
        assert ids, f"Empty encoding for glossary entry {english!r} -> {tp_phrase!r}"
        assert tokenizer.decode(ids) == tp_phrase, (
            f"Non-lossless round-trip for {english!r} -> {tp_phrase!r}"
        )

        subj_res = validator.validate(f"{tp_phrase} li lon.", mode="prose")
        assert subj_res.valid, (
            f"Glossary subject check failed for {english!r} -> {tp_phrase!r}: {subj_res.errors}"
        )

        obj_res = validator.validate(f"mi lukin e {tp_phrase}.", mode="prose")
        assert obj_res.valid, (
            f"Glossary object check failed for {english!r} -> {tp_phrase!r}: {obj_res.errors}"
        )


def test_every_exemplar_passes_validator(tokenizer, validator):
    assert 4 <= len(FAIRY_TALE_EXEMPLARS) <= 6
    for idx, (english, tp_text) in enumerate(FAIRY_TALE_EXEMPLARS, start=1):
        assert english.strip()
        res = validator.validate(tp_text, mode="prose")
        assert res.valid, f"Exemplar #{idx} failed validation: {res.errors}"
        assert res.parse_tree is not None
        assert res.token_count > 0
        assert tokenizer.decode(tokenizer.encode(tp_text)) == res.normalized_text


def test_build_system_prompt_is_static_and_complete(tokenizer):
    p1 = build_system_prompt(tokenizer)
    p2 = build_system_prompt(tokenizer)
    assert p1 == p2

    # Contains every v1.json word
    for word in tokenizer.words:
        assert word in p1

    # Contains every canonical glossary mapping and exemplar
    for en, tp in FAIRY_TALE_GLOSSARY:
        assert f"- {en} -> {tp}" in p1
    for en, tp in FAIRY_TALE_EXEMPLARS:
        assert en in p1
        assert tp in p1


def test_first_pass_translation_success(validator):
    client = MockTranslatorClient(["tenpo pini suli la, jan lili li lon ma kasi suli."])
    assert isinstance(client, TranslatorClient)

    res = translate_paragraph_with_repair(
        "Long ago, a child lived in a great forest.",
        client,
        validator,
    )
    assert res.valid
    assert res.first_pass_valid
    assert res.attempts == 1
    assert res.errors == []
    assert res.toki_pona_text == "tenpo pini suli la, jan lili li lon ma kasi suli."
    assert res.token_count == len(validator.tokenizer.encode(res.toki_pona_text))
    assert res.usage == TokenUsage(
        prompt_tokens=100, cached_tokens=80, completion_tokens=20
    )
    assert len(client.calls) == 1
    assert client.calls[0][0]["role"] == "system"
    assert client.calls[0][0]["content"] == build_system_prompt(validator.tokenizer)


def test_auto_repair_recovers_from_lark_grammar_error(validator):
    client = MockTranslatorClient(
        [
            "mi li moku.",
            "mi moku.",
        ]
    )
    res = translate_paragraph_with_repair(
        "I am eating.",
        client,
        validator,
        max_retries=2,
    )
    assert res.valid
    assert not res.first_pass_valid
    assert res.attempts == 2
    assert res.toki_pona_text == "mi moku."
    assert res.errors == []
    assert res.usage == TokenUsage(
        prompt_tokens=200, cached_tokens=160, completion_tokens=40
    )

    # Verify the second call kept the static system prompt and appended exact lark diagnostics
    assert len(client.calls) == 2
    second_turn = client.calls[1]
    assert second_turn[0]["content"] == client.calls[0][0]["content"]
    assert second_turn[-2] == {"role": "assistant", "content": "mi li moku."}
    assert second_turn[-1]["role"] == "user"
    assert "Grammar error" in second_turn[-1]["content"]
    assert "'li'" in second_turn[-1]["content"]


def test_auto_repair_recovers_from_tokenization_error_and_fences(validator):
    client = MockTranslatorClient(
        [
            "jan li eat e kili.",
            "```tokipona\njan li moku e kili.\n```",
        ]
    )
    res = translate_paragraph_with_repair(
        "The person eats fruit.",
        client,
        validator,
        max_retries=2,
    )
    assert res.valid
    assert not res.first_pass_valid
    assert res.attempts == 2
    assert res.toki_pona_text == "jan li moku e kili."
    assert "Tokenization error" in client.calls[1][-1]["content"]
    assert "'eat'" in client.calls[1][-1]["content"]


def test_max_retries_exhausted_marks_paragraph_failed(validator):
    client = MockTranslatorClient(
        [
            "mi li moku.",
            "sina li moku.",
            "jan suli moku.",
        ]
    )
    res = translate_paragraph_with_repair(
        "Everyone ate.",
        client,
        validator,
        max_retries=2,
    )
    assert not res.valid
    assert not res.first_pass_valid
    assert res.attempts == 3
    assert res.toki_pona_text is None
    assert res.token_count == 0
    assert any("Grammar error" in err for err in res.errors)
    assert res.usage.prompt_tokens == 300
    assert len(client.calls) == 3


def test_translate_story_populates_record_context_and_stats(validator):
    source_story = StoryRecord(
        story_id="pilot_001",
        tale_family_id="fam_dragon",
        title="Elena and the Dragon",
        region="europe",
        era="19th_century",
        source_license="public_domain",
        source_name="pilot",
        source_paragraphs=[
            "Once upon a time, Elena lived near a great forest.",
            "I see the fire dragon near the castle.",
            "This paragraph always fails validation.",
        ],
    )
    client = MockTranslatorClient(
        [
            # Paragraph 0: first-pass valid
            "tenpo pini suli la, meli lili Elena li lon poka pi ma kasi suli.",
            # Paragraph 1: fails then repairs
            "mi li lukin e akesi suli seli lon poka pi tomo kiwen suli.",
            "mi lukin e akesi suli seli lon poka pi tomo kiwen suli.",
            # Paragraph 2: fails both initial + 1 retry
            "jan li dragon.",
            "akesi li 42.",
        ]
    )

    result = translate_story(
        source_story,
        client,
        validator,
        max_retries=1,
        use_previous_context=True,
    )

    # Original record is not mutated
    assert source_story.toki_pona_paragraphs == []
    assert source_story.token_count == 0

    # New record has only validated paragraphs and exact token_count
    rec = result.record
    assert rec.story_id == "pilot_001"
    assert rec.tale_family_id == "fam_dragon"
    assert len(rec.toki_pona_paragraphs) == 2
    assert result.dropped_indices == [2]
    assert rec.token_count == len(validator.tokenizer.encode(rec.text("toki_pona")))
    assert rec.token_count > 0

    # Previous paragraph context was forwarded to paragraph 1 for character consistency
    para1_user_msg = client.calls[1][1]["content"]
    assert "Elena" in para1_user_msg
    assert "meli lili Elena" in para1_user_msg

    # System prompt was identical across every single API call (100% static for caching)
    sys_prompts = {call[0]["content"] for call in client.calls}
    assert len(sys_prompts) == 1

    # Stats accurately track first-pass, post-repair, drops, and token usage
    stats = result.stats
    assert stats.total_paragraphs == 3
    assert stats.first_pass_valid == 1
    assert stats.repaired_valid == 1
    assert stats.valid_paragraphs == 2
    assert stats.failed_paragraphs == 1
    assert stats.total_attempts == 5
    assert stats.first_pass_rate == pytest.approx(1 / 3)
    assert stats.post_repair_rate == pytest.approx(2 / 3)
    assert stats.usage == TokenUsage(
        prompt_tokens=500, cached_tokens=400, completion_tokens=100
    )

    # Merging stats accumulates cleanly across stories
    combined = TranslationStats()
    combined.merge(stats)
    combined.merge(stats)
    assert combined.total_paragraphs == 6
    assert combined.valid_paragraphs == 4
    assert combined.usage.total_tokens == 1200
    assert rec.dropped_paragraph_indices == [2]
    assert rec.aligned_pairs() == [
        (
            "Once upon a time, Elena lived near a great forest.",
            "tenpo pini suli la, meli lili Elena li lon poka pi ma kasi suli.",
        ),
        (
            "I see the fire dragon near the castle.",
            "mi lukin e akesi suli seli lon poka pi tomo kiwen suli.",
        ),
    ]


def test_translate_story_uses_modern_english_proper_noun_map_and_model_name(validator):
    story = StoryRecord(
        story_id="sk_001",
        tale_family_id="atu_700",
        title="Janko Hraško",
        region="central_europe",
        era="19th_century",
        source_license="public_domain",
        source_name="dobsinsky_povesti",
        source_ref="archive:prostonrodniesl01dobgoog",
        source_language="sk",
        source_paragraphs=[
            "Kde bolo, tam bolo, žil Janko Hraško.",
            "Tento odsek zlyhá.",
        ],
        modern_english_paragraphs=[
            "Once upon a time, Janko Hrasko lived in a small village.",
            "This paragraph fails validation.",
        ],
        proper_noun_map={"Janko Hrasko": "Janko Lasiko"},
    )
    client = MockTranslatorClient(
        [
            "tenpo pini suli la, jan Janko Lasiko li lon kulupu tomo lili.",
            "jan li badword.",
        ]
    )
    client.model = "gpt-6.1-terra"

    res = translate_story(story, client, validator, max_retries=0)
    rec = res.record

    # Modern English paragraph + proper-noun map were sent in user prompt (static system prompt)
    first_user_msg = client.calls[0][1]["content"]
    assert "Once upon a time, Janko Hrasko lived in a small village." in first_user_msg
    assert "Kde bolo" not in first_user_msg
    assert "Janko Hrasko -> Janko Lasiko" in first_user_msg
    assert client.calls[0][0]["content"] == build_system_prompt(validator.tokenizer)

    # Output record tracks translator_model, dropped indices, and exact bilingual alignment
    assert rec.translator_model == "gpt-6.1-terra"
    assert rec.dropped_paragraph_indices == [1]
    assert rec.aligned_pairs() == [
        (
            "Once upon a time, Janko Hrasko lived in a small village.",
            "tenpo pini suli la, jan Janko Lasiko li lon kulupu tomo lili.",
        )
    ]


def test_back_translate_helper():
    client = MockTranslatorClient(
        [
            LLMResponse(
                text="A great king lived in a stone castle.",
                usage=TokenUsage(
                    prompt_tokens=60, cached_tokens=0, completion_tokens=12
                ),
            )
        ]
    )
    resp = back_translate("jan lawa suli li lon tomo kiwen suli.", client)
    assert resp.text == "A great king lived in a stone castle."
    assert resp.usage.prompt_tokens == 60
    assert resp.usage.completion_tokens == 12
    assert client.calls[0][0] == {
        "role": "system",
        "content": BACK_TRANSLATE_SYSTEM_PROMPT,
    }
    assert client.calls[0][1] == {
        "role": "user",
        "content": "jan lawa suli li lon tomo kiwen suli.",
    }

    with pytest.raises(ValueError, match="non-empty"):
        back_translate("   ", client)


def test_openai_compatible_client_offline_and_usage_tracking(monkeypatch):
    # Instantiation succeeds completely offline without openai installed or API key set
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = OpenAICompatibleClient(
        model="gpt-4.1-mini",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENAI_API_KEY",
    )
    assert isinstance(client, TranslatorClient)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        _resolve_api_key(None, "OPENAI_API_KEY")

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-from-env")
    assert _resolve_api_key(None, "OPENAI_API_KEY") == "test-key-from-env"

    # Inject a fake OpenAI SDK client to verify request construction and cached_tokens parsing
    captured_requests: list[dict] = []

    def fake_create(**kwargs):
        captured_requests.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="mi moku."))],
            usage=SimpleNamespace(
                prompt_tokens=1500,
                completion_tokens=25,
                prompt_tokens_details=SimpleNamespace(cached_tokens=1200),
            ),
        )

    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )

    resp = client.complete(
        [{"role": "user", "content": "Translate."}],
        temperature=0.1,
        max_tokens=128,
    )
    assert resp.text == "mi moku."
    assert resp.usage == TokenUsage(
        prompt_tokens=1500, cached_tokens=1200, completion_tokens=25
    )
    assert client.usage == resp.usage
    assert captured_requests[0]["model"] == "gpt-4.1-mini"
    assert captured_requests[0]["temperature"] == 0.1
    assert captured_requests[0]["max_tokens"] == 128

    # Missing prompt_tokens_details defaults cached_tokens cleanly to 0
    bare_usage = _extract_usage(SimpleNamespace(prompt_tokens=50, completion_tokens=10))
    assert bare_usage == TokenUsage(
        prompt_tokens=50, cached_tokens=0, completion_tokens=10
    )
