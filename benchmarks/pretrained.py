"""Full SmolLM2 next-token probe in JAX, with and without external memory."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
from huggingface_hub import snapshot_download
from safetensors import safe_open
from tokenizers import Tokenizer

from engrax import append_memories, create_memory_bank, extended_gqa_attention
from engrax.rope import Rope

MODELS = ("HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-360M")


def evaluate_checkpoint(
    model: str = MODELS[0], key_format: str = "int8", *, offline: bool = False
) -> dict:
    """Score one fixed continuation through every decoder layer. No random fallback."""
    if model not in MODELS:
        raise ValueError(f"Choose one of {MODELS}")
    root = Path(
        snapshot_download(
            model,
            allow_patterns=["config.json", "model.safetensors", "tokenizer.json"],
            local_files_only=offline,
        )
    )
    config = json.loads((root / "config.json").read_text())
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    heads = config["num_attention_heads"]
    kv = config["num_key_value_heads"]
    width = config["hidden_size"] // heads
    rope = Rope(config["rope_theta"])
    document = "The secret color assigned to the town of Norvik is blue. The town of Selka uses red."
    prompt = "The secret color assigned to the town of Norvik is"
    target = " blue"

    def tokens(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    if (
        tokens(prompt + target) != tokens(prompt) + tokens(target)
        or len(tokens(target)) != 1
    ):
        raise ValueError("Expected a single next-token target")
    doc_ids = tokens(document)
    empty = create_memory_bank(1, kv, len(doc_ids), width, key_format=key_format)

    def norm(x, w):
        y = x.astype(jnp.float32)
        return (
            y
            * jax.lax.rsqrt(jnp.mean(y * y, -1, keepdims=True) + config["rms_norm_eps"])
        ).astype(w.dtype) * w

    def project(x, w):
        z = norm(x, w["input_layernorm"])

        def split(p, h):
            return (
                (z @ w["self_attn." + p + "_proj"].T)
                .reshape(1, -1, h, width)
                .swapaxes(1, 2)
            )

        return split("q", heads), split("k", kv), split("v", kv)

    def finish(x, w, y):
        x = x + y.swapaxes(1, 2).reshape(x.shape) @ w["self_attn.o_proj"].T
        z = norm(x, w["post_attention_layernorm"])
        gated = jax.nn.silu(z @ w["mlp.gate_proj"].T) * (z @ w["mlp.up_proj"].T)
        return x + gated @ w["mlp.down_proj"].T

    @jax.jit
    def layer(doc, base, extended, w, bank):
        q, k, v = project(doc, w)
        stored = append_memories(bank, k, v)
        doc = finish(
            doc, w, extended_gqa_attention(q, k, v, bank.layer(0), 4, rope=rope)
        )
        base = finish(
            base,
            w,
            extended_gqa_attention(*project(base, w), bank.layer(0), 4, rope=rope),
        )
        y, ids = extended_gqa_attention(
            *project(extended, w), stored.layer(0), 4, rope=rope, return_indices=True
        )
        return doc, base, finish(extended, w, y), jnp.sum(ids >= 0)

    device = jax.device_put(0).device
    with safe_open(str(root / "model.safetensors"), framework="flax") as f:

        def tensor(name):
            return jax.device_put(f.get_tensor(name), device)

        embedding = tensor("model.embed_tokens.weight")
        doc = embedding[jnp.array(doc_ids)]
        base = extended = embedding[jnp.array(tokens(prompt))]
        count = 0
        names = f.keys()
        for i in range(config["num_hidden_layers"]):
            prefix = f"model.layers.{i}."
            weights = {
                n[len(prefix) : -7]: tensor(n)
                for n in names
                if n.startswith(prefix) and n.endswith(".weight")
            }
            doc, base, extended, hits = layer(doc, base, extended, weights, empty)
            count += int(hits)
        final = norm(jnp.stack([base[-1], extended[-1]]), tensor("model.norm.weight"))
        output = (
            embedding if config["tie_word_embeddings"] else tensor("lm_head.weight")
        )
        logits = (final @ output.T).astype(jnp.float32)
    if logits.devices() != {jax.device_put(0).device} or not bool(
        jnp.isfinite(logits).all()
    ):
        raise RuntimeError("Unexpected output device or nonfinite checkpoint logits")
    probs = jax.nn.softmax(logits, axis=-1)
    result = {
        "model": model,
        "revision": root.name,
        "weights": "pretrained",
        "key_format": key_format,
        "layers": config["num_hidden_layers"],
        "output_device": str(logits.device),
        "document": document,
        "prompt": prompt,
        "target": target,
        "accepted_slots": count,
    }
    for label, p in zip(("empty_bank", "with_memory"), probs, strict=True):
        result[label] = {
            "top_token": tokenizer.decode([int(p.argmax())]),
            "target_probability": float(p[tokens(target)[0]]),
        }
    return result
