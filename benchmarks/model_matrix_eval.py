"""Controlled projection-level recall and counterfactual citation probes."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
from jax import Array, random
from tabulate import tabulate

from benchmarks.outputs import output_path
from engrax import (
    ModelAdapter,
    append_memories,
    create_memory_bank,
    extended_gqa_attention,
    get_model_adapter,
    retrieve_topk,
)
from engrax.adapters import load_weights
from engrax.bank import normalize

MODELS = [
    "gemma-4-E4B",
    "gemma-4-26B-A4B",
    "qwen-4-35B-A3B",
    "mistral-5-nano",
    "llama-4-scout",
    "muse-glimmer-30b",
]


def projections(
    model: ModelAdapter, path: Path, layer: int
) -> tuple[dict[str, Array], str]:
    """Use local QKV tensors when available and within device budget."""
    sizes = {
        "q": model.num_heads * model.head_dim,
        "k": model.kv_heads * model.head_dim,
        "v": model.kv_heads * model.head_dim,
    }
    stats = jax.device_put(0).device.memory_stats() or {}
    free = stats.get("bytes_limit", 1 << 40) - stats.get("bytes_in_use", 0)
    if path.exists() and free > 12 * sum(sizes.values()) * model.hidden_size:
        manifest = path / "mapping.json"
        if manifest.exists():
            return load_weights(path, json.loads(manifest.read_text())), "checkpoint"
        for base in ("model.language_model", "model", "language_model.model"):
            try:
                return load_weights(
                    path,
                    {
                        p: f"{base}.layers.{layer}.self_attn.{p}_proj.weight"
                        for p in sizes
                    },
                ), "checkpoint"
            except KeyError:
                continue
        raise ValueError(f"Provide mapping.json for {path}")
    weights = {
        p: random.normal(random.key(i), (size, model.hidden_size), dtype=jnp.bfloat16)
        for i, (p, size) in enumerate(sizes.items())
    }
    return weights, "synthetic" if not path.exists() else "synthetic (budget)"


def evaluate(name: str, root: Path, k: int = 8, key_format: str = "int8") -> dict:
    """Compare quantized neighbors to BF16 and move a known key to a new slot."""
    m = get_model_adapter(name)
    layer = 3 if m.family == "qwen-4" else 0
    weights, source = projections(m, root / name, layer)
    x = random.normal(random.key(42), (256, m.hidden_size), dtype=jnp.bfloat16)

    def project(p: str, heads: int) -> Array:
        y = x @ weights[p].astype(x.dtype).T + weights.get(p + "_bias", 0)
        if p == "q" and y.shape[-1] == 2 * heads * m.head_dim:
            y = y.reshape(len(x), heads, -1)[..., : m.head_dim]
        return y.reshape(len(x), heads, m.head_dim).transpose(1, 0, 2)[None]

    keys, values = project("k", m.kv_heads), project("v", m.kv_heads)
    q = project("q", m.num_heads)[:, :, :16]
    empty = create_memory_bank(1, m.kv_heads, 256, m.head_dim, key_format=key_format)
    bank = append_memories(empty, keys, values).layer(0)
    groups = m.num_heads // m.kv_heads
    exact = jnp.einsum(
        "bhgtd,bhnd->bhgtn",
        normalize(q).reshape(1, m.kv_heads, groups, 16, -1),
        normalize(keys),
        precision=jax.lax.Precision.HIGHEST,
    )
    ref = jax.lax.top_k(exact, k)[1].reshape(1, m.num_heads, 16, k)
    ids = retrieve_topk(q, bank, k, -2.0).indices
    recall = (ids[..., None] == ref[..., None, :]).any(-1).mean()
    probe = jnp.repeat(keys[:, :, :16], groups, axis=1)

    def accuracy(storage, shift: int) -> float:
        _, citations = extended_gqa_attention(
            probe,
            keys[:, :, :16],
            values[:, :, :16],
            storage,
            k,
            return_indices=True,
            **m.options(layer),
        )
        return float((citations[..., 0] == jnp.arange(16) + shift).mean())

    moved = append_memories(
        empty, jnp.roll(keys, 64, 2), jnp.roll(values, 64, 2)
    ).layer(0)
    return {
        "model": name,
        "key_format": key_format,
        "weights": source,
        "k": k,
        "recall": float(recall),
        "citation": accuracy(bank, 0),
        "counterfactual": accuracy(moved, 64),
    }


def run(
    models: list[str],
    root: Path = Path("checkpoints"),
    k: int = 8,
    key_format: str = "int8",
) -> list[dict]:
    rows = [evaluate(name, root, k, key_format) for name in models]
    print(tabulate(rows, headers="keys", tablefmt="github"))
    output_path(
        "benchmarks",
        "results_models.json" if key_format == "int8" else "results_models_fp4.json",
    ).write_text(json.dumps(rows, indent=2))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--format", choices=["int8", "fp4"], default="int8")
    args = parser.parse_args()
    run(args.models, args.checkpoints, args.top_k, args.format)
