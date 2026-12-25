"""Projection-level presets. Override routing with the checkpoint config."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
from jax import Array

from .rope import Rope


@dataclass(frozen=True)
class ModelAdapter:
    family: str
    hidden_size: int
    num_heads: int
    kv_heads: int
    head_dim: int
    theta: float
    period: int = 1
    window: int | None = None
    softcap: float | None = None

    def dimensions(
        self, layer: int, *, global_layer: bool | None = None
    ) -> tuple[int, int]:
        """Return (KV heads, key width) for grouping homogeneous banks."""
        full = (layer + 1) % self.period == 0 if global_layer is None else global_layer
        if self.family == "gemma-4" and full:
            return {2816: 2, 5376: 4}.get(self.hidden_size, self.kv_heads), 512
        return self.kv_heads, self.head_dim

    def options(self, layer: int, *, global_layer: bool | None = None) -> dict:
        """Static attention kwargs for a zero-based decoder block."""
        full = (layer + 1) % self.period == 0 if global_layer is None else global_layer
        rope = Rope(self.theta)
        chunk = None
        if self.family == "llama-4":
            rope = None if full else Rope(self.theta, interleaved=True)
            chunk = None if full else 8192
        elif self.family == "gemma-4" and full:
            rope = Rope(1e6, rotary_dim=128, proportional=True)
        elif self.family == "muse-glimmer" and full:
            rope = None
        elif self.family == "qwen-4":
            if not full:
                raise ValueError("skip recurrent blocks, use a full attention layer")
            rope = Rope(self.theta, rotary_dim=64)
        return {
            "rope": rope,
            "window": None if full else self.window,
            "chunk_size": chunk,
            "logit_softcap": self.softcap,
        }


_PRESETS = {
    "gemma-4-e2b": ModelAdapter("gemma-4", 1536, 8, 1, 256, 1e4, 5, 512),
    "gemma-4-e4b": ModelAdapter("gemma-4", 2560, 8, 2, 256, 1e4, 6, 512),
    "gemma-4-26b-a4b": ModelAdapter("gemma-4", 2816, 16, 8, 256, 1e4, 6, 1024),
    "gemma-4-31b": ModelAdapter("gemma-4", 5376, 32, 16, 256, 1e4, 6, 1024),
    "llama-4": ModelAdapter("llama-4", 5120, 40, 8, 128, 5e5, 4),
    "qwen-4": ModelAdapter("qwen-4", 2048, 16, 2, 256, 1e7, 4),
    "mistral-5-nano": ModelAdapter("mistral-5-nano", 3072, 16, 1, 256, 1e4),
    "muse-glimmer": ModelAdapter("muse-glimmer", 6656, 32, 2, 128, 5e5, 4, 2048),
}


def get_model_adapter(model_family: str) -> ModelAdapter:
    """Resolve a family or Hugging Face repository basename."""
    name = model_family.lower().split("/")[-1].removesuffix("-it")
    if name in _PRESETS:
        return _PRESETS[name]
    for prefix, key in (
        ("gemma-4", "gemma-4-e4b"),
        ("llama-4", "llama-4"),
        ("qwen4", "qwen-4"),
        ("qwen-4", "qwen-4"),
        ("qwen3.8", "qwen-4"),
        ("muse-glimmer", "muse-glimmer"),
        ("nemochonk", "mistral-5-nano"),
        ("mistral-small-4", "mistral-5-nano"),
    ):
        if name.startswith(prefix):
            return _PRESETS[key]
    raise ValueError(f"Unknown model {model_family}. Choose from {list(_PRESETS)}")


def load_weights(path: str | Path, mapping: Mapping[str, str]) -> dict[str, Array]:
    """Read selected HF tensors from a file or sharded directory, preserving layout."""
    from safetensors import safe_open

    root = Path(path)
    result = {}
    for file in sorted(root.glob("*.safetensors")) if root.is_dir() else [root]:
        with safe_open(str(file), framework="flax") as f:
            names = set(f.keys())
            for dest, src in mapping.items():
                if src in names:
                    result[dest] = jnp.asarray(f.get_tensor(src))
        if len(result) == len(mapping):
            break
    missing = mapping.keys() - result.keys()
    if missing:
        raise KeyError(f"Missing tensors: {[mapping[k] for k in missing]}")
    return result
