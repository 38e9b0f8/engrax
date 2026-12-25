"""Fixed-size storage. All layers share a token clock."""

from typing import NamedTuple

import chex
import jax
import jax.numpy as jnp
from jax import Array


class BankLayer(NamedTuple):
    keys_int8: Array
    key_scales: Array
    values: Array
    valid_mask: Array


@chex.dataclass(frozen=True)
class MemoryBank:
    """Layer-major ring with physical slot IDs shared across heads."""

    keys_int8: Array
    key_scales: Array
    values: Array
    valid_mask: Array
    write_ptr: Array

    def layer(self, index: int) -> BankLayer:
        """Select a static layer for attention."""
        if not 0 <= index < self.values.shape[0]:
            raise IndexError("layer outside bank")
        return BankLayer(
            self.keys_int8[index],
            self.key_scales[index],
            self.values[index],
            self.valid_mask,
        )


def create_memory_bank(
    num_layers: int,
    num_kv_heads: int,
    max_capacity: int,
    head_dim: int,
    *,
    value_dim: int | None = None,
) -> MemoryBank:
    """Allocate empty storage. Expanded MLA can use a separate value width."""
    shape = (num_layers, num_kv_heads, max_capacity)
    width = head_dim if value_dim is None else value_dim
    if min(*shape, head_dim, width) < 1:
        raise ValueError("bank dimensions must be positive")
    return MemoryBank(
        keys_int8=jnp.zeros((*shape, head_dim), jnp.int8),
        key_scales=jnp.zeros((*shape, 1), jnp.bfloat16),
        values=jnp.zeros((*shape, width), jnp.bfloat16),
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
) -> MemoryBank:
    """Append [layers, KV heads, tokens, width] pre-RoPE projections."""
    if new_keys.ndim != 4:
        raise ValueError("keys must have rank four")
    n = new_keys.shape[2]
    for x, target in ((new_keys, bank.keys_int8), (new_values, bank.values)):
        if x.shape != (*target.shape[:2], n, target.shape[-1]):
            raise ValueError("append dimensions disagree with bank")
    capacity = bank.valid_mask.size
    start = max(0, n - capacity)
    slots = (bank.write_ptr + jnp.arange(start, n, dtype=jnp.int32)) % capacity
    keys = normalize(new_keys[:, :, start:])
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
    return MemoryBank(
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
        codes, scale.astype(jnp.bfloat16), values.astype(jnp.bfloat16), valid_mask
    )
