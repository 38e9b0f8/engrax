"""Portable E2M1 key storage. Even channels occupy the low nibble."""

import jax.numpy as jnp
from jax import Array

BLOCK = 32


def pack(keys: Array) -> tuple[Array, Array]:
    """Round to nearest E2M1, ties to even, with a BF16 scale per block."""
    width = keys.shape[-1]
    if width % 2:
        raise ValueError("FP4 requires an even key width")
    pad = (-width) % BLOCK
    blocks = jnp.pad(keys, [(0, 0)] * (keys.ndim - 1) + [(0, pad)]).reshape(
        *keys.shape[:-1], -1, BLOCK
    )
    scale = jnp.max(jnp.abs(blocks), -1) / 6
    x = jnp.abs(blocks) / jnp.where(scale[..., None] > 0, scale[..., None], 1)
    # Midpoints between 0, .5, 1, 1.5, 2, 3, 4 and 6.
    code = jnp.zeros_like(x, dtype=jnp.uint8)
    for i, bound in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
        code += (x >= bound if i % 2 else x > bound).astype(jnp.uint8)
    code |= (blocks < 0).astype(jnp.uint8) << 3
    code = code.reshape(*keys.shape[:-1], width + pad)[..., :width]
    return code[..., ::2] | (code[..., 1::2] << 4), scale.astype(jnp.bfloat16)


def unpack(packed: Array, scale: Array) -> Array:
    """Decode stored directions for a scan tile or gathered candidates."""
    codes = jnp.stack((packed & 15, packed >> 4), -1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2
    )
    levels = jnp.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=jnp.float32)
    decoded = jnp.where(codes & 8, -1.0, 1.0) * levels[codes & 7]
    return decoded * jnp.repeat(scale, BLOCK, axis=-1)[..., : decoded.shape[-1]]
