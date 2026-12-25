"""Bounded-memory, grouped cosine retrieval and optional BF16 reranking."""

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


def _scan(q: Array, layer: BankLayer, k: int, tile_size: int) -> tuple[Array, Array]:
    codes, scale = layer.keys_int8, layer.key_scales
    c = layer.valid_mask.size
    size = min(c, tile_size)

    def score(start):
        def block(x):
            return jax.lax.dynamic_slice_in_dim(x, start, size, axis=1)

        x, s = block(codes), block(scale)
        packed = codes.dtype == jnp.uint8
        x = fp4.unpack(x, s) if packed else x.astype(jnp.float32)
        dots = jnp.einsum("bhnd,hcd->bhnc", q, x, precision=jax.lax.Precision.HIGHEST)
        if not packed:
            dots *= s[None, :, None, :, 0]
        valid = jax.lax.dynamic_slice_in_dim(layer.valid_mask, start, size)
        return jnp.where(valid, dots, -jnp.inf)

    if size == c:
        return jax.lax.top_k(score(0), k)
    shape = (*q.shape[:-1], k)

    def merge(i, state):
        best, ids = state
        # Overlap the final slice to avoid allocating a padded copy of the bank.
        start = jnp.minimum(i * size, c - size)
        slots = start + jnp.arange(size, dtype=jnp.int32)
        scores = jnp.where(slots >= i * size, score(start), -jnp.inf)
        candidates = jnp.concatenate((best, scores), -1)
        scores, order = jax.lax.top_k(candidates, k)
        return scores, jnp.where(
            order < k,
            jnp.take_along_axis(ids, jnp.minimum(order, k - 1), -1),
            start + order - k,
        )

    return jax.lax.fori_loop(
        0,
        (c + size - 1) // size,
        merge,
        (jnp.full(shape, -jnp.inf, jnp.float32), jnp.zeros(shape, jnp.int32)),
    )


@partial(
    jax.jit,
    inline=True,
    static_argnames=("top_k", "candidate_k", "tile_size", "restore_norms"),
)
def retrieve_topk(
    query: Array,
    bank_layer: BankLayer,
    top_k: int,
    sim_threshold: float = 0.25,
    *,
    candidate_k: int | None = None,
    tile_size: int | None = None,
    restore_norms: bool = False,
) -> Retrieval:
    """Stream over slots. Set candidate_k on a bank retaining BF16 originals to rerank."""
    codes, scale, values = (
        bank_layer.keys_int8,
        bank_layer.key_scales,
        bank_layer.values,
    )
    b, h, t, d = query.shape
    heads, c, width = codes.shape
    packed = codes.dtype == jnp.uint8
    if h % heads or width * (2 if packed else 1) != d:
        raise ValueError("incompatible query heads or key width")
    n = top_k if candidate_k is None else candidate_k
    if not 1 <= top_k <= n <= c:
        raise ValueError("require 1 <= top_k <= candidate_k <= capacity")
    if tile_size is None:
        tile_size = max(1, min(32768, (2**21) // (heads * d), (2**22) // (b * h * t)))
    if tile_size < 1:
        raise ValueError("tile_size must be positive")
    q = normalize(query).reshape(b, heads, -1, d)
    scores, ids = _scan(q, bank_layer, n, tile_size)

    def gather(x):
        return jnp.take_along_axis(x[None, :, None, :, :], ids[..., None], axis=3)

    if candidate_k is not None:
        if bank_layer.originals is None:
            raise ValueError("reranking requires retain_originals=True")
        exact = jnp.sum(q[..., None, :] * normalize(gather(bank_layer.originals)), -1)
        scores, order = jax.lax.top_k(
            jnp.where(jnp.isfinite(scores), exact, -jnp.inf), top_k
        )
        ids = jnp.take_along_axis(ids, order, -1)
        keys = gather(bank_layer.originals)
        if not restore_norms:
            keys = normalize(keys)
    elif codes.dtype == jnp.bfloat16:
        keys = gather(codes)
        if not restore_norms:
            keys = normalize(keys)
    else:
        selected, scales = gather(codes), gather(scale)
        keys = (
            fp4.unpack(selected, scales)
            if packed
            else selected.astype(jnp.float32) * scales
        )
        if restore_norms and bank_layer.norms is not None:
            keys *= gather(bank_layer.norms)
    v = gather(values)
    if bank_layer.value_scales is not None:
        v = v.astype(jnp.float32) * gather(bank_layer.value_scales)
    keep = jnp.isfinite(scores) & (scores >= sim_threshold)
    shape = (b, h, t, top_k)

    def masked(x):
        return (
            jnp.where(keep[..., None], x, 0)
            .astype(jnp.bfloat16)
            .reshape(*shape, x.shape[-1])
        )

    return Retrieval(
        masked(keys),
        masked(v),
        jnp.where(keep, scores, -jnp.inf).reshape(shape),
        jnp.where(keep, ids, -1).reshape(shape),
    )
