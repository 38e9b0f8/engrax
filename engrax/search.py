"""Grouped exact scan over quantized directions."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from . import fp4
from .bank import BankLayer, normalize


class Retrieval(NamedTuple):
    keys: Array
    values: Array
    scores: Array
    indices: Array


@partial(jax.jit, static_argnames=("top_k",))
def retrieve_topk(
    query: Array, bank_layer: BankLayer, top_k: int, sim_threshold: float = 0.25
) -> Retrieval:
    """Return per-query hits in descending order. Rejected hits have ID -1."""
    codes, scale, values, valid = bank_layer
    b, h, t, d = query.shape
    heads, c, width = codes.shape
    packed = codes.dtype == jnp.uint8
    if packed:
        width *= 2
    if h % heads or width != d:
        raise ValueError("incompatible query heads or key width")
    if not 1 <= top_k <= c:
        raise ValueError("top_k must be in [1, capacity]")
    q = normalize(query).reshape(b, heads, -1, d)

    def score(tile: Array) -> Array:
        return jnp.einsum(
            "bhnd,hcd->bhnc", q, tile, precision=jax.lax.Precision.HIGHEST
        )

    if packed:
        # Decode bounded tiles instead of expanding a large bank to FP32.
        # Target at most 8 MiB of decoded FP32 data per tile.
        tile = min(c, max(1, (2**21) // (heads * d)))
        count = (c + tile - 1) // tile

        def tiles(x: Array) -> Array:
            padded = jnp.pad(x, ((0, 0), (0, count * tile - c), (0, 0)))
            return padded.reshape(heads, count, tile, x.shape[-1]).swapaxes(0, 1)

        parts = jax.lax.map(
            lambda pair: score(fp4.unpack(*pair)), (tiles(codes), tiles(scale))
        )
        scores = parts.transpose(1, 2, 3, 0, 4).reshape(b, heads, -1, count * tile)[
            ..., :c
        ]
    else:
        scores = score(codes.astype(jnp.float32)) * scale[None, :, None, :, 0]
    scores, ids = jax.lax.top_k(jnp.where(valid, scores, -jnp.inf), top_k)
    keep = jnp.isfinite(scores) & (scores >= sim_threshold)
    shape = (b, h, t, top_k)

    def gather(x: Array) -> Array:
        return jnp.take_along_axis(x[None, :, None, :, :], ids[..., None], axis=3)

    selected, scales = gather(codes), gather(scale)
    keys = (
        fp4.unpack(selected, scales)
        if packed
        else selected.astype(jnp.float32) * scales
    ).astype(jnp.bfloat16)

    def masked(x: Array) -> Array:
        return jnp.where(keep[..., None], x, 0).reshape(*shape, x.shape[-1])

    return Retrieval(
        masked(keys),
        masked(gather(values)),
        jnp.where(keep, scores, -jnp.inf).reshape(shape),
        jnp.where(keep, ids, -1).reshape(shape),
    )
