"""Hardware-agnostic scale presets (S / M / L) and runtime precision helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


PRESETS_DIR = Path(__file__).resolve().parents[2] / "configs" / "presets"


@dataclass(frozen=True)
class DataPreset:
    train_tokens: int
    val_tokens: int
    test_tokens: int
    target_train_tales: int
    target_val_tales: int
    target_test_tales: int


@dataclass(frozen=True)
class VQVAEConfig:
    context_length: int
    manual_levels: tuple[int, ...]
    n_layers: int
    embed_dim: int
    n_head: int
    vocab_size_per_level: int
    pre_quant_groupnorm: int
    dropout: float
    fine_drop_prob: float
    fine_drop_min_keep: int
    quant_resi_ratio: float
    kmeans_init: bool

    @property
    def num_levels(self) -> int:
        return len(self.manual_levels)


@dataclass(frozen=True)
class GeneratorConfig:
    n_layer: int
    n_head: int
    n_embd: int
    prefix_len: int
    query_level0: bool
    attn_pattern: str
    use_rope: bool
    use_qk_norm: bool
    use_level_encoding: bool
    tie_heads_to_codebook: bool
    corrupt_prob: float
    peak_lr: float
    weight_decay: float


@dataclass(frozen=True)
class LoRAConfig:
    rank: int
    alpha: float
    dropout: float
    shared_a: bool


@dataclass(frozen=True)
class HardwareConfig:
    precision: str
    attention: str
    batch_size: int
    grad_accum_steps: int


@dataclass(frozen=True)
class PresetConfig:
    name: str
    description: str
    data: DataPreset
    vqvae: VQVAEConfig
    generator: GeneratorConfig
    lora: LoRAConfig
    hardware: HardwareConfig

    def validate_invariants(self) -> None:
        levels = self.vqvae.manual_levels
        if not levels or levels[0] != 1:
            raise ValueError(f"vqvae.manual_levels must start with 1, got {levels}")
        if any(levels[i] >= levels[i + 1] for i in range(len(levels) - 1)):
            raise ValueError(f"vqvae.manual_levels must be strictly increasing, got {levels}")
        if levels[-1] != self.vqvae.context_length:
            raise ValueError(
                f"vqvae.manual_levels[-1] ({levels[-1]}) must equal "
                f"vqvae.context_length ({self.vqvae.context_length})"
            )
        if self.vqvae.embed_dim % self.vqvae.n_head != 0:
            raise ValueError("vqvae.embed_dim must be divisible by vqvae.n_head")
        if self.vqvae.embed_dim % self.vqvae.pre_quant_groupnorm != 0:
            raise ValueError("vqvae.embed_dim must be divisible by vqvae.pre_quant_groupnorm")
        if self.generator.n_embd % self.generator.n_head != 0:
            raise ValueError("generator.n_embd must be divisible by generator.n_head")
        if not self.generator.query_level0:
            raise ValueError("Architectural invariant violated: generator.query_level0 must be True")
        if self.hardware.precision not in {"auto", "bf16", "fp16", "fp32"}:
            raise ValueError(f"Unsupported hardware.precision: {self.hardware.precision!r}")
        if self.hardware.attention not in {"auto", "sdpa", "flex"}:
            raise ValueError(f"Unsupported hardware.attention: {self.hardware.attention!r}")


def list_presets(presets_dir: Path | None = None) -> list[str]:
    base = presets_dir or PRESETS_DIR
    return sorted(p.stem for p in base.glob("*.yaml"))


def _resolve_preset_path(name_or_path: str | Path) -> Path:
    candidate = Path(name_or_path)
    if candidate.is_file():
        return candidate
    named = PRESETS_DIR / f"{name_or_path}.yaml"
    if named.is_file():
        return named
    raise FileNotFoundError(
        f"Preset {name_or_path!r} not found. Available presets: {list_presets()}"
    )


def load_preset(name_or_path: str | Path) -> PresetConfig:
    """Load and validate a hardware scale preset YAML ('small', 'medium', 'large', or path)."""
    path = _resolve_preset_path(name_or_path)
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))

    vq_raw = dict(raw["vqvae"])
    vq_raw["manual_levels"] = tuple(int(x) for x in vq_raw["manual_levels"])

    preset = PresetConfig(
        name=str(raw["name"]),
        description=str(raw.get("description", "")),
        data=DataPreset(**raw["data"]),
        vqvae=VQVAEConfig(**vq_raw),
        generator=GeneratorConfig(**raw["generator"]),
        lora=LoRAConfig(**raw["lora"]),
        hardware=HardwareConfig(**raw["hardware"]),
    )
    preset.validate_invariants()
    return preset


def resolve_runtime_precision(
    requested: str,
    cuda_available: bool,
    native_bf16: bool,
) -> str:
    """Resolve effective training precision for the current device (e.g. T4 -> fp16, A100 -> bf16)."""
    if requested not in {"auto", "bf16", "fp16", "fp32"}:
        raise ValueError(f"Unsupported precision: {requested!r}")
    if not cuda_available:
        return "fp32"
    if requested == "auto":
        return "bf16" if native_bf16 else "fp16"
    if requested == "bf16" and not native_bf16:
        return "fp16"
    return requested
