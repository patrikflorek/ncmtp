#!/usr/bin/env python3
"""Pilot fairy-tale translation bake-off and tokipona.lark calibration runner.

Translates a curated 5-tale (15-paragraph) public-domain fairy-tale pilot set across one
or more OpenAI-compatible models, records Lark CFG first-pass / post-repair rates, exact
cached vs. uncached token spend, projected Preset S corpus cost, failure diagnostics, and
side-by-side English back-translations.

Loads OPENAI_API_KEY from the environment or a local .env file (never prints secrets).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from ncmtp.data import (
    OpenAICompatibleClient,
    StoryRecord,
    TokenUsage,
    TranslationStats,
    back_translate,
    build_system_prompt,
    deduplicate_stories,
    save_jsonl,
    split_by_tale_family,
    translate_story,
)
from ncmtp.tokenizer import TokiPonaTokenizer, TokiPonaValidator

# Standard OpenAI pricing per 1M tokens: (uncached_input, cached_input, output)
# Source: https://developers.openai.com/api/docs/pricing
MODEL_PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-5.6-luna": (0.20, 0.02, 1.20),
    "gpt-5.4-nano": (0.20, 0.02, 1.25),
    "gpt-5.4-mini": (0.75, 0.075, 4.50),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "gpt-5.6-terra": (2.00, 0.20, 12.00),
    "gpt-5.5": (5.00, 0.50, 30.00),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-5-mini": (0.25, 0.025, 2.00),
}

PRESET_S_TOKENS = 2_500_000


def load_dotenv(path: Path = Path(".env")) -> None:
    """Load KEY=VALUE pairs from .env into os.environ if not already set."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def build_pilot_stories() -> list[StoryRecord]:
    """Return 5 short public-domain tales (15 paragraphs) covering diverse motifs & grammar."""
    return [
        StoryRecord(
            story_id="pilot_aesop_fox_crow",
            tale_family_id="perry_124",
            title="The Fox and the Crow",
            region="mediterranean",
            era="ancient",
            source_license="public_domain",
            source_name="aesop_fables",
            source_paragraphs=[
                "One bright morning, a black crow found a piece of sweet cheese and flew up to a high tree branch in the forest. A clever red fox walked beneath the tree and smelled the food.",
                'The fox looked up and spoke warmly. "Oh beautiful bird, your dark feathers shine like night sky! Surely your voice is sweeter than every other bird in this land. Please sing one song for me!"',
                'The crow felt very proud and opened her beak to sing. Immediately the cheese fell to the ground, and the fox snapped it up. "My friend," said the fox, "never trust sweet words from a hungry flatterer."',
            ],
        ),
        StoryRecord(
            story_id="pilot_grimm_magic_mirror",
            tale_family_id="atu_709",
            title="The Queen and the Magic Mirror",
            region="europe",
            era="19th_century",
            source_license="public_domain",
            source_name="brothers_grimm",
            source_paragraphs=[
                "Long ago, in a tall stone castle beside a dark mountain, lived a proud queen who owned a magic mirror. Every day she stood before the mirror and asked who was the fairest person in the kingdom.",
                '"Mirror, tell me the truth!" she commanded. The mirror answered quietly: "O great queen, you are fair here, yet young princess Seno in the forest cottage is fairer than you."',
                "Hearing those words, the queen grew angry and brewed a bitter dark potion. She put on old clothes and walked alone into the great woods to find the princess.",
            ],
        ),
        StoryRecord(
            story_id="pilot_andersen_three_dogs",
            tale_family_id="atu_562",
            title="The Soldier and the Three Dogs",
            region="europe",
            era="19th_century",
            source_license="public_domain",
            source_name="hans_christian_andersen",
            source_paragraphs=[
                "A brave soldier marched home along a country road with his sword at his side. Near an old hollow tree he met a strange witch who asked him to climb down into the earth.",
                "Inside the cave he discovered three bright rooms guarded by three huge dogs. In the first room lay copper coins, in the second lay silver, and in the third lay shiny gold treasure.",
                "The soldier filled his bag with gold and took a small magic tinderbox from the floor. When he climbed back into the sunlight, he was no longer poor.",
            ],
        ),
        StoryRecord(
            story_id="pilot_panchatantra_monkey_crocodile",
            tale_family_id="atu_91",
            title="The Monkey and the Crocodile",
            region="south_asia",
            era="ancient",
            source_license="public_domain",
            source_name="panchatantra",
            source_paragraphs=[
                "A wise monkey lived in a tall fruit tree beside a wide river. Every afternoon he threw sweet ripe fruits down to a friendly crocodile who rested on the muddy bank.",
                'One day the crocodile invited the monkey onto his back to cross the water. Halfway across the river, the crocodile confessed, "My wife wants to eat your sweet heart today."',
                '"Oh dear friend," replied the clever monkey calmly, "why did you not tell me earlier? I left my heart safely up in the fruit tree! Swim back quickly so I can bring it to you."',
            ],
        ),
        StoryRecord(
            story_id="pilot_japan_momotaro",
            tale_family_id="atu_302",
            title="Momotaro and the Mountain Monsters",
            region="east_asia",
            era="traditional",
            source_license="public_domain",
            source_name="japanese_folktales",
            source_paragraphs=[
                "Once upon a time, an old man and an old woman lived peacefully in a small village near a mountain river. One morning the woman found a giant peach floating on the water and carried it home.",
                "When they cut the fruit open, a strong baby boy stepped out, and they named him Momotaro. He grew quickly into a brave youth who wanted to protect his village from cruel monsters.",
                "Before his journey, his mother gave him sweet millet cakes for the road. Along the path, a dog, a monkey, and a bird joined Momotaro so they could defeat the monsters together.",
            ],
        ),
    ]


def estimate_cost_usd(model: str, usage: TokenUsage) -> float | None:
    pricing = MODEL_PRICING_PER_1M.get(model)
    if pricing is None:
        return None
    p_in, p_cached, p_out = pricing
    uncached_in = max(0, usage.prompt_tokens - usage.cached_tokens)
    return (
        uncached_in * p_in
        + usage.cached_tokens * p_cached
        + usage.completion_tokens * p_out
    ) / 1_000_000.0


def _default_temperature(model: str, explicit_temp: float | None) -> float | None:
    if explicit_temp is not None:
        return explicit_temp
    # GPT-4.x models accept low temperature cleanly; GPT-5/6 reasoning-capable models
    # may reject non-default temperature unless reasoning is disabled, so omit by default.
    if model.startswith("gpt-4"):
        return 0.2
    return None


def _safe_filename(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name)


class _RecordingValidator:
    """Thin proxy over TokiPonaValidator that records every failed candidate and error."""

    def __init__(self, inner: TokiPonaValidator):
        self._inner = inner
        self.tokenizer = inner.tokenizer
        self.failures: list[dict[str, Any]] = []

    def validate(self, text: str, **kwargs):
        res = self._inner.validate(text, **kwargs)
        if not res.valid:
            self.failures.append({"candidate": text, "errors": list(res.errors)})
        return res


def run_model_pilot(
    model: str,
    stories: list[StoryRecord],
    validator: TokiPonaValidator,
    system_prompt: str,
    *,
    max_retries: int,
    temperature: float | None,
    reasoning_effort: str | None,
    base_url: str | None,
    api_key_env: str,
    back_client: OpenAICompatibleClient,
    spot_check_stories: int,
    output_dir: Path,
) -> dict[str, Any]:
    extra_body: dict[str, Any] | None = None
    if reasoning_effort and not model.startswith("gpt-4"):
        extra_body = {"reasoning_effort": reasoning_effort}

    client = OpenAICompatibleClient(
        model=model,
        base_url=base_url,
        api_key_env=api_key_env,
        timeout=120.0,
        use_max_completion_tokens=not model.startswith("gpt-4"),
        extra_body=extra_body,
    )
    eff_temp = _default_temperature(model, temperature)
    rec_validator = _RecordingValidator(validator)

    agg_stats = TranslationStats()
    translated_records: list[StoryRecord] = []
    diagnostics: list[dict[str, Any]] = []
    spot_checks: list[dict[str, str]] = []

    t0 = time.perf_counter()
    for s_idx, story in enumerate(stories):
        fail_start = len(rec_validator.failures)
        res = translate_story(
            story,
            client,
            rec_validator,  # type: ignore[arg-type]
            system_prompt=system_prompt,
            max_retries=max_retries,
            use_previous_context=True,
            temperature=eff_temp,
        )
        agg_stats.merge(res.stats)
        translated_records.append(res.record)

        for p_idx, p_res in enumerate(res.paragraphs):
            if not p_res.first_pass_valid:
                diagnostics.append(
                    {
                        "story_id": story.story_id,
                        "paragraph_idx": p_idx,
                        "recovered": p_res.valid,
                        "attempts": p_res.attempts,
                        "final_errors": p_res.errors,
                    }
                )
        for f in rec_validator.failures[fail_start:]:
            f["story_id"] = story.story_id

        if s_idx < spot_check_stories and res.record.toki_pona_paragraphs:
            tp_sample = res.record.toki_pona_paragraphs[0]
            en_source = story.source_paragraphs[0]
            bt = back_translate(tp_sample, back_client, temperature=None)
            spot_checks.append(
                {
                    "story_id": story.story_id,
                    "source_en": en_source,
                    "toki_pona": tp_sample,
                    "back_en": bt.text,
                }
            )

    elapsed_s = time.perf_counter() - t0

    out_jsonl = output_dir / f"pilot_{_safe_filename(model)}.jsonl"
    save_jsonl(translated_records, out_jsonl)

    # Smoke-check Phase 2 dedup + family splitter on translated output
    kept, dropped_dups = deduplicate_stories(translated_records, text_field="toki_pona")
    split = split_by_tale_family(kept, val_ratio=0.2, test_ratio=0.2, seed=42)

    cost_usd = estimate_cost_usd(model, agg_stats.usage)
    tp_tokens = agg_stats.total_toki_pona_tokens
    proj_preset_s_std = (
        (cost_usd * (PRESET_S_TOKENS / tp_tokens))
        if (cost_usd is not None and tp_tokens > 0)
        else None
    )
    proj_preset_s_batch = (
        (proj_preset_s_std * 0.5) if proj_preset_s_std is not None else None
    )
    cache_hit_pct = (
        (100.0 * agg_stats.usage.cached_tokens / agg_stats.usage.prompt_tokens)
        if agg_stats.usage.prompt_tokens > 0
        else 0.0
    )

    return {
        "model": model,
        "reasoning_effort": reasoning_effort if extra_body else None,
        "elapsed_s": round(elapsed_s, 2),
        "total_paragraphs": agg_stats.total_paragraphs,
        "first_pass_valid": agg_stats.first_pass_valid,
        "repaired_valid": agg_stats.repaired_valid,
        "failed_paragraphs": agg_stats.failed_paragraphs,
        "first_pass_rate": round(agg_stats.first_pass_rate, 4),
        "post_repair_rate": round(agg_stats.post_repair_rate, 4),
        "total_attempts": agg_stats.total_attempts,
        "total_toki_pona_tokens": tp_tokens,
        "prompt_tokens": agg_stats.usage.prompt_tokens,
        "cached_tokens": agg_stats.usage.cached_tokens,
        "cache_hit_pct": round(cache_hit_pct, 1),
        "completion_tokens": agg_stats.usage.completion_tokens,
        "cost_usd": round(cost_usd, 6) if cost_usd is not None else None,
        "projected_preset_s_std_usd": (
            round(proj_preset_s_std, 2) if proj_preset_s_std is not None else None
        ),
        "projected_preset_s_batch_usd": (
            round(proj_preset_s_batch, 2) if proj_preset_s_batch is not None else None
        ),
        "dedup_kept": len(kept),
        "dedup_dropped": len(dropped_dups),
        "split_summary": split.summary(),
        "output_jsonl": str(out_jsonl),
        "non_first_pass_events": diagnostics,
        "all_validator_failures": rec_validator.failures,
        "spot_checks": spot_checks,
        "translated_stories": [
            {
                "story_id": r.story_id,
                "token_count": r.token_count,
                "toki_pona_paragraphs": r.toki_pona_paragraphs,
            }
            for r in translated_records
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a multi-model Toki Pona fairy-tale translation pilot bake-off."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gpt-6-luna", "gpt-5.4-mini", "gpt-6.1-terra", "gpt-5.5"],
        help="List of OpenAI-compatible model IDs to compare.",
    )
    parser.add_argument(
        "--base-url", default=None, help="Optional custom OpenAI base_url."
    )
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument(
        "--reasoning-effort",
        default="low",
        help="Optional reasoning_effort for GPT-5/6 models (e.g. none, minimal, low, medium). Use 'default' to omit.",
    )
    parser.add_argument(
        "--back-translate-model",
        default="gpt-5.4-mini",
        help="Neutral model used for English back-translation spot checks.",
    )
    parser.add_argument("--spot-check-stories", type=int, default=2)
    parser.add_argument("--output-dir", default="outputs/pilot_bakeoff")
    args = parser.parse_args()

    load_dotenv()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = TokiPonaTokenizer()
    validator = TokiPonaValidator(tokenizer=tokenizer)
    system_prompt = build_system_prompt(tokenizer)
    stories = build_pilot_stories()

    effort = None if args.reasoning_effort == "default" else args.reasoning_effort
    back_client = OpenAICompatibleClient(
        model=args.back_translate_model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        timeout=120.0,
        use_max_completion_tokens=not args.back_translate_model.startswith("gpt-4"),
        extra_body={"reasoning_effort": "low"}
        if not args.back_translate_model.startswith("gpt-4")
        else None,
    )

    print(
        f"Pilot set: {len(stories)} stories, "
        f"{sum(len(s.source_paragraphs) for s in stories)} paragraphs | "
        f"Static system prompt: {len(system_prompt)} chars"
    )
    print(
        f"Models: {', '.join(args.models)} | max_retries={args.max_retries} | effort={effort}\n"
    )

    try:
        from openai import OpenAIError  # type: ignore[import-not-found]

        handled_errors: tuple[type[BaseException], ...] = (
            OpenAIError,
            ValueError,
            RuntimeError,
            OSError,
        )
    except ImportError:
        handled_errors = (ValueError, RuntimeError, OSError)

    results: list[dict[str, Any]] = []
    for model in args.models:
        print(f"=== Running {model} ===", flush=True)
        try:
            res = run_model_pilot(
                model,
                stories,
                validator,
                system_prompt,
                max_retries=args.max_retries,
                temperature=args.temperature,
                reasoning_effort=effort,
                base_url=args.base_url,
                api_key_env=args.api_key_env,
                back_client=back_client,
                spot_check_stories=args.spot_check_stories,
                output_dir=output_dir,
            )
        except handled_errors as exc:
            print(f"  ERROR on {model}: {type(exc).__name__}: {exc}\n", flush=True)
            results.append({"model": model, "error": f"{type(exc).__name__}: {exc}"})
            continue

        results.append(res)
        print(
            f"  Done in {res['elapsed_s']}s | "
            f"1st-pass: {res['first_pass_valid']}/{res['total_paragraphs']} ({res['first_pass_rate'] * 100:.1f}%) | "
            f"Post-repair: {res['first_pass_valid'] + res['repaired_valid']}/{res['total_paragraphs']} ({res['post_repair_rate'] * 100:.1f}%) | "
            f"Dropped: {res['failed_paragraphs']} | "
            f"Cache: {res['cache_hit_pct']:.1f}% | "
            f"Cost: ${res['cost_usd']:.4f} | "
            f"Est Preset S (Batch): ${res['projected_preset_s_batch_usd']}\n",
            flush=True,
        )

    bt_cost = estimate_cost_usd(args.back_translate_model, back_client.usage)
    report = {
        "pilot_stories": len(stories),
        "pilot_paragraphs": sum(len(s.source_paragraphs) for s in stories),
        "max_retries": args.max_retries,
        "reasoning_effort": effort,
        "back_translate_model": args.back_translate_model,
        "back_translate_cost_usd": round(bt_cost, 6) if bt_cost is not None else None,
        "results": results,
    }
    report_path = output_dir / "pilot_bakeoff_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== SUMMARY TABLE ===")
    header = (
        f"{'Model':<16} {'1stPass':>8} {'PostRep':>8} {'Drop':>5} "
        f"{'TP Tok':>7} {'Cache%':>7} {'Pilot$':>8} {'S(Std)':>8} {'S(Bat)':>8} {'Time':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        if "error" in r:
            print(f"{r['model']:<16} ERROR: {r['error']}")
            continue
        cost_s = f"${r['cost_usd']:.4f}" if r["cost_usd"] is not None else "n/a"
        std_s = (
            f"${r['projected_preset_s_std_usd']:.2f}"
            if r["projected_preset_s_std_usd"] is not None
            else "n/a"
        )
        bat_s = (
            f"${r['projected_preset_s_batch_usd']:.2f}"
            if r["projected_preset_s_batch_usd"] is not None
            else "n/a"
        )
        print(
            f"{r['model']:<16} "
            f"{r['first_pass_rate'] * 100:>7.1f}% "
            f"{r['post_repair_rate'] * 100:>7.1f}% "
            f"{r['failed_paragraphs']:>5d} "
            f"{r['total_toki_pona_tokens']:>7d} "
            f"{r['cache_hit_pct']:>6.1f}% "
            f"{cost_s:>8} "
            f"{std_s:>8} "
            f"{bat_s:>8} "
            f"{r['elapsed_s']:>5.1f}s"
        )

    print(f"\nFull report written to {report_path}")


if __name__ == "__main__":
    main()
