"""Small Llama-layout JAX inference runner for the SmolLM2 evaluation."""

import json
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
from huggingface_hub import snapshot_download
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from safetensors import safe_open
from tokenizers import Tokenizer

from engrax import append_memories, create_memory_bank
from engrax.rope import Rope, rotate
from engrax.tiled import tiled_prefill

from . import compiled

DEFAULT_OPTIONS = compiled.Options()
MODELS = tuple("HuggingFaceTB/SmolLM2-" + size for size in ("135M", "360M", "1.7B")) + (
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
)


def available_host_bytes(proc=Path("/proc"), cgroup=Path("/sys/fs/cgroup")):
    """Conservative Linux headroom, including the notebook container limit."""
    limits = []
    try:
        for line in (proc / "meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                limits.append(int(line.split()[1]) * 1024)
    except (OSError, ValueError, IndexError):
        pass
    for cap, usage in [
        ("memory.max", "memory.current"),
        ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes"),
    ]:
        try:
            limits.append(
                int((cgroup / cap).read_text()) - int((cgroup / usage).read_text())
            )
        except (OSError, ValueError):
            continue
    return min(limits, default=None)


@partial(jax.jit, donate_argnums=(0,))
def _write_layer(buffer, layer, index):
    return jax.lax.dynamic_update_slice_in_dim(buffer, layer[None], index, axis=0)


@jax.jit
def compress_projection(x):
    scale = jnp.maximum(
        jnp.max(jnp.abs(x.astype(jnp.float32)), axis=-1, keepdims=True) / 127, 1e-12
    )
    return jnp.rint(x / scale).clip(-127, 127).astype(jnp.int8), scale


def projection(w, name):
    x = w[name]
    if x.dtype == jnp.int8:
        return (x * w[name + "_scale"]).astype(jnp.bfloat16)
    return x


def _stream_layers(read, depth, mesh=None, split=False):
    """Reuse a single destination and bound outstanding transfers to one layer."""
    layer = read(0)
    axis = "projection" if split else None

    def allocate(x):
        if mesh is None:
            return jnp.empty((depth, *x.shape), dtype=x.dtype, device=x.device)
        factor = mesh.size if split else 1
        if x.shape[0] % factor:
            raise ValueError(
                "Projection output width must divide evenly across devices"
            )
        local = (depth, x.shape[0] // factor, *x.shape[1:])
        layout = NamedSharding(mesh, P(None, axis))
        parts = [jnp.empty(local, x.dtype, device=d) for d in mesh.devices.flat]
        return jax.make_array_from_single_device_arrays(
            (depth, *x.shape), layout, parts
        )

    buffer = jax.tree.map(allocate, layer)
    for i in range(depth):
        if i:
            layer = read(i)
        if mesh is not None:
            layer = jax.device_put(layer, NamedSharding(mesh, P(axis)))
        buffer = jax.block_until_ready(
            jax.tree.map(lambda b, x, index=i: _write_layer(b, x, index), buffer, layer)
        )
        del layer
    return buffer


def load_model(model, offline=False, *, weight_format="bf16", shards=1):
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
    files = sorted(root.glob("model*.safetensors"))
    if device.platform == "cpu":
        available = available_host_bytes()
        # Reserve working space for compilation, activations and the notebook.
        required = sum(f.stat().st_size for f in files) + 2 * 1024**3
        if available is not None and required > available:
            raise MemoryError(
                f"CPU checkpoint skipped. Estimated need {required / 2**30:.1f} GiB "
                f"including 2 GiB reserve, available {available / 2**30:.1f} GiB."
            )
    with ExitStack() as stack:
        tensors = {}
        for path in files:
            f = stack.enter_context(safe_open(str(path), framework="flax"))
            tensors.update(dict.fromkeys(f.keys(), f))

        class Weights:
            def __contains__(self, key):
                return key in tensors

            def get(self, key, default):
                if key not in tensors:
                    return default
                return self[key]

            def __getitem__(self, key):
                return jax.device_put(tensors[key].get_tensor(key), device)

        decoder = Decoder(config, Weights(), weight_format=weight_format, shards=shards)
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

        qkv = z @ projection(w, "qkv").T
        if "qkv_bias" in w:
            qkv += w["qkv_bias"]

        def split(y, h):
            return y.reshape(*x.shape[:2], h, self.width).swapaxes(1, 2)

        q, k, v = jnp.split(
            qkv, [self.heads * self.width, (self.heads + self.kv) * self.width], -1
        )
        return split(q, self.heads), split(k, self.kv), split(v, self.kv)

    def finish(self, x, w, y):
        x = x + y.swapaxes(1, 2).reshape(x.shape) @ projection(w, "self_attn.o_proj").T
        z = norm(x, w["post_attention_layernorm"], self.eps)
        gate, up = jnp.split(z @ projection(w, "gate_up").T, 2, -1)
        gated = jax.nn.silu(gate) * up
        return x + gated @ projection(w, "mlp.down_proj").T

    @partial(jax.jit, static_argnums=0)
    def local(self, x, w):
        q, k, v = self.project(x, w)
        attn = tiled_prefill if q.shape[2] > 256 else reference_attention
        return self.finish(x, w, attn(q, k, v, self.rope)), k, v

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


class Decoder:
    """Right-padded batches with independent per-example memory banks."""

    def __init__(self, cfg, weights, *, weight_format="bf16", shards=1):
        if weight_format not in ("bf16", "int8"):
            raise ValueError("unsupported weight format")
        self.weight_format = weight_format
        primary = jax.device_put(0).device
        devices = [primary] + [
            d
            for d in jax.local_devices(backend=primary.platform)
            if d != primary and d.device_kind == primary.device_kind
        ]
        if not 1 <= shards <= len(devices):
            raise ValueError(
                f"Requested {shards} shards, found {len(devices)} matching devices"
            )
        self.devices = tuple(devices[:shards])
        mesh = Mesh(self.devices, ("projection",)) if shards > 1 else None
        self.heads = cfg["num_attention_heads"]
        self.kv = cfg["num_key_value_heads"]
        self.width = cfg["hidden_size"] // self.heads
        self.rope = Rope(cfg["rope_theta"])
        self.eps = cfg["rms_norm_eps"]
        self.blocks = Blocks(self.heads, self.kv, self.width, self.rope, self.eps)
        self.embedding = weights["model.embed_tokens.weight"]
        self.final = weights["model.norm.weight"]
        self.output = weights.get("lm_head.weight", self.embedding)
        if mesh is not None:
            tied = self.output is self.embedding
            replicated = NamedSharding(mesh, P())
            self.embedding = jax.device_put(self.embedding, replicated)
            self.final = jax.device_put(self.final, replicated)
            self.output = (
                self.embedding if tied else jax.device_put(self.output, replicated)
            )
        self.max_context = cfg.get("max_position_embeddings", 8192)
        self.layers = range(cfg["num_hidden_layers"])

        self.weights = {}

        def stack(key, names, suffix="weight"):
            quantize = (
                weight_format == "int8" and suffix == "weight" and "norm" not in key
            )

            def read(i):
                xs = [weights[f"model.layers.{i}.{name}.{suffix}"] for name in names]
                x = xs[0] if len(xs) == 1 else jnp.concatenate(xs, axis=0)
                return compress_projection(x) if quantize else x

            packed = _stream_layers(
                read, len(self.layers), mesh, suffix == "weight" and "norm" not in key
            )
            if quantize:
                packed, self.weights[key + "_scale"] = packed
            self.weights[key] = packed

        names = (
            "input_layernorm",
            "post_attention_layernorm",
            "self_attn.o_proj",
            "mlp.down_proj",
        )
        # Reserve the largest contiguous allocation before smaller projections.
        stack("gate_up", ["mlp.gate_proj", "mlp.up_proj"])
        for name in names:
            stack(name, [name])
        qkv = ["self_attn." + p + "_proj" for p in "qkv"]
        stack("qkv", qkv)
        if (
            cfg.get("model_type") == "qwen2"
            or "model.layers.0.self_attn.q_proj.bias" in weights
        ):
            stack("qkv_bias", qkv, "bias")
        self.params = (self.embedding, self.weights, self.final, self.output)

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
        if not 0 <= first < len(self.layers):
            raise ValueError("first memory layer outside decoder")
        return compiled.prepare(
            self.blocks,
            self.weights,
            self.embedding,
            batch,
            first,
            fmt,
            candidate_k,
            value_format,
        )

    def forward(
        self, batch, banks=None, *, gate=0.1, threshold=0.25, candidate_k=None, top_k=4
    ):
        return compiled.prefill(
            self.blocks,
            compiled.Options(top_k, candidate_k),
            0,
            self.params,
            batch,
            banks,
            gate,
            threshold,
        )[:2]

    def begin(
        self,
        ids,
        steps,
        banks=None,
        *,
        options=DEFAULT_OPTIONS,
        gate=1.0,
        threshold=-2.0,
    ):
        """Prefill a batch of unpadded prompts and select the first output token."""
        if steps < 1 or ids.shape[1] + steps > self.max_context:
            raise ValueError("generation exceeds configured context")
        batch = ids, jnp.full((ids.shape[0],), ids.shape[1], jnp.int32)
        logits, _, cache = compiled.prefill(
            self.blocks, options, steps, self.params, batch, banks, gate, threshold
        )
        return logits.argmax(-1), cache, logits

    def continue_tokens(
        self,
        first_token,
        cache,
        start,
        steps,
        banks=None,
        *,
        options=DEFAULT_OPTIONS,
        gate=1.0,
        threshold=-2.0,
    ):
        if steps < 1 or start < 1 or start + steps > cache[0].shape[3]:
            raise ValueError("invalid cache range")
        return compiled.decode(
            self.blocks,
            options,
            steps,
            self.params,
            first_token,
            cache,
            start,
            banks,
            gate,
            threshold,
        )
