"""Small Llama-layout JAX inference runner for the SmolLM2 evaluation."""

import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
from huggingface_hub import snapshot_download
from safetensors import safe_open
from tokenizers import Tokenizer

from engrax import append_memories, create_memory_bank, extended_gqa_attention
from engrax.rope import Rope, rotate

MODELS = tuple("HuggingFaceTB/SmolLM2-" + size for size in ("135M", "360M", "1.7B"))


def load_model(model, offline=False):
    """Load only safetensors. Never execute downloaded Python code."""
    if model not in MODELS:
        raise ValueError(f"Choose one of {MODELS}")
    root = Path(
        snapshot_download(
            model,
            allow_patterns=["config.json", "tokenizer.json", "model*.safetensors"],
            local_files_only=offline,
        )
    )
    config = json.loads((root / "config.json").read_text())
    device = jax.device_put(0).device
    weights = {}
    for path in sorted(root.glob("model*.safetensors")):
        with safe_open(str(path), framework="flax") as f:
            for name in f.keys():  # noqa: SIM118 - safe_open is not iterable
                weights[name] = jax.device_put(f.get_tensor(name), device)
    decoder = Decoder(config, weights)
    decoder.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    decoder.revision = root.name
    return decoder


def norm(x, w, eps):
    y = x.astype(jnp.float32)
    return (y * jax.lax.rsqrt(jnp.mean(y * y, -1, keepdims=True) + eps)).astype(
        w.dtype
    ) * w


def reference_attention(q, k, v, rope):
    """Independent dense causal GQA path without Engrax search or masking."""
    pos = jnp.arange(q.shape[2])
    q, k = rotate(q, pos, rope), rotate(k, pos, rope)
    repeats = q.shape[1] // k.shape[1]

    def repeat(x):
        return jnp.repeat(x, repeats, axis=1)

    scores = (
        jnp.matmul(q, repeat(k).swapaxes(-1, -2), preferred_element_type=jnp.float32)
        * q.shape[-1] ** -0.5
    )
    probs = jax.nn.softmax(jnp.where(pos[:, None] >= pos, scores, -jnp.inf), -1)
    return probs.astype(jnp.bfloat16) @ repeat(v)


@dataclass(frozen=True)
class Blocks:
    """Only immutable layout parameters enter the compilation cache."""

    heads: int
    kv: int
    width: int
    rope: Rope
    eps: float

    def project(self, x, w):
        z = norm(x, w["input_layernorm"], self.eps)

        def split(p, h):
            return (
                (z @ w["self_attn." + p + "_proj"].T)
                .reshape(*x.shape[:2], h, self.width)
                .swapaxes(1, 2)
            )

        return split("q", self.heads), split("k", self.kv), split("v", self.kv)

    def finish(self, x, w, y):
        x = x + y.swapaxes(1, 2).reshape(x.shape) @ w["self_attn.o_proj"].T
        z = norm(x, w["post_attention_layernorm"], self.eps)
        gated = jax.nn.silu(z @ w["mlp.gate_proj"].T) * (z @ w["mlp.up_proj"].T)
        return x + gated @ w["mlp.down_proj"].T

    @partial(jax.jit, static_argnums=0)
    def local(self, x, w):
        q, k, v = self.project(x, w)
        return self.finish(x, w, reference_attention(q, k, v, self.rope)), k, v

    @partial(
        jax.jit,
        static_argnums=0,
        static_argnames=("fmt", "candidate_k", "value_format"),
    )
    def store(self, k, v, lengths, fmt, candidate_k, value_format):
        n = k.shape[2]
        bank = create_memory_bank(
            1,
            self.kv,
            n,
            self.width,
            key_format=fmt,
            value_format=value_format,
            retain_originals=candidate_k is not None,
        )

        def one(keys, values, length):
            layer = append_memories(bank, keys[None], values[None]).layer(0)
            return layer._replace(valid_mask=jnp.arange(n) < length)

        return jax.vmap(one)(k, v, lengths)

    @partial(jax.jit, static_argnums=0, static_argnames=("candidate_k", "top_k"))
    def extended(self, x, w, banks, gate, threshold, candidate_k, top_k):
        def attend(q, k, v, bank):
            y, ids = extended_gqa_attention(
                q[None],
                k[None],
                v[None],
                bank,
                top_k,
                rope=self.rope,
                memory_gate=gate,
                return_indices=True,
                sim_threshold=threshold,
                candidate_k=candidate_k,
            )
            return y[0], ids[0]

        y, ids = jax.vmap(attend)(*self.project(x, w), banks)
        return self.finish(x, w, y), ids


class Decoder:
    """Right-padded batches with independent per-example memory banks."""

    def __init__(self, cfg, weights):
        self.heads = cfg["num_attention_heads"]
        self.kv = cfg["num_key_value_heads"]
        self.width = cfg["hidden_size"] // self.heads
        self.rope = Rope(cfg["rope_theta"])
        self.eps = cfg["rms_norm_eps"]
        self.blocks = Blocks(self.heads, self.kv, self.width, self.rope, self.eps)
        self.embedding = weights["model.embed_tokens.weight"]
        self.final = weights["model.norm.weight"]
        self.output = weights.get("lm_head.weight", self.embedding)
        self.layers = []
        for i in range(cfg["num_hidden_layers"]):
            prefix = f"model.layers.{i}."
            self.layers.append(
                {
                    n[len(prefix) : -7]: v
                    for n, v in weights.items()
                    if n.startswith(prefix) and n.endswith(".weight")
                }
            )

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def batch(self, texts, width):
        ids = [self.encode(s) for s in texts]
        if max(map(len, ids)) > width:
            raise ValueError("increase batch width")
        return jnp.array([row + [0] * (width - len(row)) for row in ids]), jnp.array(
            list(map(len, ids))
        )

    def prepare(self, batch, first, fmt="int8", candidate_k=None, value_format="bf16"):
        ids, lengths = batch
        x = self.embedding[ids]
        banks = {}
        for i, w in enumerate(self.layers):
            x, k, v = self.blocks.local(x, w)
            if i >= first:
                banks[i] = self.blocks.store(
                    k,
                    v,
                    lengths,
                    fmt=fmt,
                    candidate_k=candidate_k,
                    value_format=value_format,
                )
        return banks

    def forward(
        self, batch, banks=None, *, gate=0.1, threshold=0.25, candidate_k=None, top_k=4
    ):
        ids, lengths = batch
        x = self.embedding[ids]
        selected = []
        rows = jnp.arange(len(ids))
        for i, w in enumerate(self.layers):
            if banks is None or i not in banks:
                x, _, _ = self.blocks.local(x, w)
            else:
                x, indices = self.blocks.extended(
                    x,
                    w,
                    banks[i],
                    gate,
                    threshold,
                    candidate_k=candidate_k,
                    top_k=top_k,
                )
                selected.append(indices[rows, :, lengths - 1, :])
        final = norm(x[rows, lengths - 1], self.final, self.eps)
        logits = (final @ self.output.T).astype(jnp.float32)
        return logits, jnp.stack(selected, 1) if selected else None
