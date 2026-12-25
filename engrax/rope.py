"""Relative indexing for unrotated cached projections."""

from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array


@dataclass(frozen=True)
class Rope:
    theta: float = 10000.0
    scale: float = 1.0
    rotary_dim: int | None = None
    interleaved: bool = False
    proportional: bool = False


def rotate(x: Array, positions: Array, rope: Rope | None) -> Array:
    """Rotate the leading channels using split-half or adjacent pairs."""
    if rope is None:
        return x
    d = x.shape[-1] if rope.rotary_dim is None else rope.rotary_dim
    if d % 2 or not 0 < d <= x.shape[-1] or min(rope.theta, rope.scale) <= 0:
        raise ValueError("RoPE needs even in-range width and positive theta and scale")
    denominator = x.shape[-1] if rope.proportional else d
    angles = (
        positions[..., None]
        / rope.scale
        * rope.theta ** (-jnp.arange(0, d, 2, dtype=jnp.float32) / denominator)
    )
    if rope.proportional:
        angles = jnp.pad(
            angles, [(0, 0)] * (angles.ndim - 1) + [(0, (denominator - d) // 2)]
        )
        d = denominator
    c, s = jnp.cos(angles), jnp.sin(angles)
    a, b = (
        (x[..., :d:2], x[..., 1:d:2])
        if rope.interleaved
        else jnp.split(x[..., :d], 2, -1)
    )
    pair = (a * c - b * s, b * c + a * s)
    y = (
        jnp.stack(pair, -1).reshape(*x.shape[:-1], d)
        if rope.interleaved
        else jnp.concatenate(pair, -1)
    )
    return jnp.concatenate((y.astype(x.dtype), x[..., d:]), -1)
