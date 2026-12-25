"""Grouped exact scan over quantized directions."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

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
    if h % heads or width != d:
        raise ValueError("incompatible query heads or key width")
    if not 1 <= top_k <= c:
        raise ValueError("top_k must be in [1, capacity]")
    q = normalize(query).reshape(b, heads, -1, d)
    # Scale after contraction to avoid multiplying every key channel by its scale.
    scores = (
        jnp.einsum(
            "bhnd,hcd->bhnc",
            q,
            codes.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        )
        * scale[None, :, None, :, 0]
    )
    scores, ids = jax.lax.top_k(jnp.where(valid, scores, -jnp.inf), top_k)
    keep = jnp.isfinite(scores) & (scores >= sim_threshold)
    shape = (b, h, t, top_k)

    def gather(x: Array) -> Array:
        return jnp.take_along_axis(x[None, :, None, :, :], ids[..., None], axis=3)

    keys = (gather(codes).astype(jnp.float32) * gather(scale)).astype(jnp.bfloat16)

    def masked(x: Array) -> Array:
        return jnp.where(keep[..., None], x, 0).reshape(*shape, x.shape[-1])

    return Retrieval(
        masked(keys),
        masked(gather(values)),
        jnp.where(keep, scores, -jnp.inf).reshape(shape),
        jnp.where(keep, ids, -1).reshape(shape),
    )
