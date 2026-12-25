"""Fixed-size storage. All layers share a token clock."""

from typing import NamedTuple

import chex
import jax
import jax.numpy as jnp
from jax import Array

from . import fp4


class BankLayer(NamedTuple):
    keys_int8: Array
    key_scales: Array
    values: Array
    valid_mask: Array
    norms: Array | None = None
    positions: Array | None = None
    document_ids: Array | None = None
    value_scales: Array | None = None
    originals: Array | None = None
    trust: Array | None = None


@chex.dataclass(frozen=True)
class MemoryBank:
    """Layer-major ring with physical slot IDs shared across heads."""

    keys_int8: Array
    key_scales: Array
    values: Array
    valid_mask: Array
    write_ptr: Array
    norms: Array
    positions: Array
    document_ids: Array
    value_scales: Array | None
    originals: Array | None
    tokens_seen: Array

    def layer(self, index: int) -> BankLayer:
        """Select a static layer for attention."""
        if not 0 <= index < self.values.shape[0]:
            raise IndexError("layer outside bank")
        return BankLayer(
            self.keys_int8[index],
            self.key_scales[index],
            self.values[index],
            self.valid_mask,
            self.norms[index],
            self.positions,
            self.document_ids,
            None if self.value_scales is None else self.value_scales[index],
            None if self.originals is None else self.originals[index],
        )


def select_precision(platform: str, head_dim: int) -> str:
    """Conservative host-side policy for auto mode. Explicit formats override it."""
    if platform == "tpu":
        return "bf16"
    if platform == "gpu" and head_dim % 2 == 0:
        return "fp4"
    return "int8"


def create_memory_bank(
    num_layers: int,
    num_kv_heads: int,
    max_capacity: int,
    head_dim: int,
    *,
    value_dim: int | None = None,
    key_format: str = "int8",
    value_format: str = "bf16",
    retain_originals: bool = False,
) -> MemoryBank:
    """Allocate empty storage. Expanded MLA can use a separate value width."""
    shape = (num_layers, num_kv_heads, max_capacity)
    width = head_dim if value_dim is None else value_dim
    if min(*shape, head_dim, width) < 1:
        raise ValueError("bank dimensions must be positive")
    if key_format == "auto":
        key_format = select_precision(
            (jax.default_device.value or jax.local_devices()[0]).platform, head_dim
        )
    if value_format not in ("int8", "bf16"):
        raise ValueError("value_format must be int8 or bf16")
    if key_format not in ("int8", "fp4", "bf16"):
        raise ValueError("key_format must be auto, bf16, int8 or fp4")
    packed = key_format == "fp4"
    if packed and head_dim % 2:
        raise ValueError("FP4 requires an even key width")
    groups = (head_dim + fp4.BLOCK - 1) // fp4.BLOCK if packed else 1
    return MemoryBank(
        keys_int8=jnp.zeros(
            (*shape, head_dim // 2 if packed else head_dim),
            {"fp4": jnp.uint8, "int8": jnp.int8, "bf16": jnp.bfloat16}[key_format],
        ),
        key_scales=jnp.zeros((*shape, groups), jnp.bfloat16),
        values=jnp.zeros(
            (*shape, width), jnp.bfloat16 if value_format == "bf16" else jnp.int8
        ),
        value_scales=jnp.zeros((*shape, 1), jnp.bfloat16)
        if value_format == "int8"
        else None,
        norms=jnp.zeros((*shape, 1), jnp.bfloat16),
        originals=jnp.zeros((*shape, head_dim), jnp.bfloat16)
        if retain_originals
        else None,
        positions=jnp.zeros(max_capacity, jnp.int32),
        document_ids=jnp.full(max_capacity, -1, jnp.int32),
        tokens_seen=jnp.int32(0),
        valid_mask=jnp.zeros(max_capacity, bool),
        write_ptr=jnp.int32(0),
    )


def normalize(x: Array) -> Array:
    x = x.astype(jnp.float32)
    return x * jax.lax.rsqrt(jnp.maximum(jnp.sum(x * x, -1, keepdims=True), 1e-30))


@jax.jit
def append_memories(
    bank: MemoryBank,
    new_keys: Array,
    new_values: Array,
    *,
    value_scale: Array | None = None,
    positions: Array | None = None,
    document_ids: Array | None = None,
) -> MemoryBank:
    """Append [layers, KV heads, tokens, width] pre-RoPE projections."""
    if new_keys.ndim != 4:
        raise ValueError("keys must have rank four")
    n = new_keys.shape[2]
    packed = bank.keys_int8.dtype == jnp.uint8
    width = bank.keys_int8.shape[-1] * (2 if packed else 1)
    for x, d in ((new_keys, width), (new_values, bank.values.shape[-1])):
        if x.shape != (*bank.values.shape[:2], n, d):
            raise ValueError("append dimensions disagree with bank")
    if not n:
        return bank
    capacity = bank.valid_mask.size
    start = max(0, n - capacity)
    slots = (bank.write_ptr + jnp.arange(start, n, dtype=jnp.int32)) % capacity
    raw = new_keys[:, :, start:].astype(jnp.float32)
    norms = jnp.linalg.norm(raw, axis=-1, keepdims=True)
    keys = normalize(raw)
    pos = (
        bank.tokens_seen + jnp.arange(n, dtype=jnp.int32)
        if positions is None
        else jnp.broadcast_to(jnp.asarray(positions, jnp.int32), (n,))
    )
    docs = jnp.broadcast_to(
        jnp.asarray(0 if document_ids is None else document_ids, jnp.int32), (n,)
    )
    if packed:
        codes, scale = fp4.pack(keys)
    elif bank.keys_int8.dtype == jnp.bfloat16:
        codes = raw
        scale = jnp.where(norms > 0, 1 / jnp.maximum(norms, 1e-30), 0)
    else:
        scale = jnp.max(jnp.abs(keys), -1, keepdims=True) / 127
        codes = jnp.rint(keys / jnp.where(scale > 0, scale, 1)).astype(jnp.int8)

    def write(dest: Array, src: Array) -> Array:
        return dest.at[:, :, slots, :].set(src.astype(dest.dtype), unique_indices=True)

    values = new_values[:, :, start:]
    if value_scale is not None:
        values = (
            values.astype(jnp.float32)
            * jnp.broadcast_to(value_scale, new_values.shape)[:, :, start:]
        )
    vs = bank.value_scales
    if vs is not None:
        values = values.astype(jnp.float32)
        factor = jnp.max(jnp.abs(values), -1, keepdims=True) / 127
        values = jnp.rint(values / jnp.where(factor > 0, factor, 1))
        vs = write(vs, factor)
    return MemoryBank(
        norms=write(bank.norms, norms),
        value_scales=vs,
        positions=bank.positions.at[slots].set(pos[start:]),
        document_ids=bank.document_ids.at[slots].set(docs[start:]),
        originals=None if bank.originals is None else write(bank.originals, raw),
        tokens_seen=bank.tokens_seen + n,
        keys_int8=write(bank.keys_int8, codes),
        key_scales=write(bank.key_scales, scale),
        values=write(bank.values, values),
        valid_mask=bank.valid_mask.at[slots].set(True),
        write_ptr=(bank.write_ptr + n) % capacity,
    )


def fp8_layer(keys: Array, values: Array, valid_mask: Array) -> BankLayer:
    """Build a read-only E4M3 search view from unrotated projected keys."""
    if (
        keys.ndim != 3
        or keys.shape[:2] != values.shape[:2]
        or valid_mask.shape != (keys.shape[1],)
    ):
        raise ValueError("expected [heads, slots, width] and a shared slot mask")
    directions = normalize(keys)
    scale = jnp.max(jnp.abs(directions), -1, keepdims=True) / 448.0
    codes = (directions / jnp.where(scale > 0, scale, 1)).astype(jnp.float8_e4m3fn)
    return BankLayer(
        codes,
        scale.astype(jnp.bfloat16),
        values.astype(jnp.bfloat16),
        valid_mask,
        jnp.linalg.norm(keys.astype(jnp.float32), axis=-1, keepdims=True).astype(
            jnp.bfloat16
        ),
    )
