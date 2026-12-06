"""Unit tests for S/M/L hardware presets and architectural invariants."""

import pytest
from ncmtp.config import (
    list_presets,
    load_preset,
    resolve_runtime_precision,
)


def test_all_standard_presets_load_and_pass_invariants():
    names = list_presets()
    assert {"small", "medium", "large"}.issubset(set(names))

    small = load_preset("small")
    medium = load_preset("medium")
    large = load_preset("large")

    assert small.vqvae.context_length == 64
    assert small.vqvae.num_levels == 10
    assert medium.vqvae.context_length == 64
    assert large.vqvae.context_length == 128
    assert large.vqvae.num_levels == 12

    # Scale monotonicity across S < M < L
    assert small.data.train_tokens < medium.data.train_tokens < large.data.train_tokens
    assert small.generator.n_embd < medium.generator.n_embd < large.generator.n_embd
    assert small.lora.rank < medium.lora.rank < large.lora.rank


def test_unknown_preset_raises_file_not_found():
    with pytest.raises(FileNotFoundError, match="not found"):
        load_preset("nonexistent_preset")


def test_resolve_runtime_precision():
    # CPU always falls back to fp32
    assert resolve_runtime_precision("auto", cuda_available=False, native_bf16=False) == "fp32"
    assert resolve_runtime_precision("bf16", cuda_available=False, native_bf16=False) == "fp32"

    # Tesla T4 (CUDA without native BF16) resolves auto/bf16 -> fp16
    assert resolve_runtime_precision("auto", cuda_available=True, native_bf16=False) == "fp16"
    assert resolve_runtime_precision("bf16", cuda_available=True, native_bf16=False) == "fp16"

    # L4 / A100 (CUDA with native BF16) resolves auto/bf16 -> bf16
    assert resolve_runtime_precision("auto", cuda_available=True, native_bf16=True) == "bf16"
    assert resolve_runtime_precision("bf16", cuda_available=True, native_bf16=True) == "bf16"
    assert resolve_runtime_precision("fp16", cuda_available=True, native_bf16=True) == "fp16"
