"""Causal GQA prefill with FP32 online softmax and bounded score tiles."""

import jax
import jax.numpy as jnp
from jax import Array

from .rope import Rope, rotate


def tiled_prefill(
    q: Array, k: Array, v: Array, rope: Rope | None, block: int = 128
) -> Array:
    """Process only the lower triangle. Q and KV must have equal sequence lengths."""
    b, h, n, d = q.shape
    heads = k.shape[1]
    if (
        block < 1
        or h % heads
        or k.shape != (b, heads, n, d)
        or v.shape[:3] != k.shape[:3]
    ):
        raise ValueError("invalid tile size or GQA layout")
    pos = jnp.arange(n)
    pad = (-n) % block

    def tiles(x):
        x = jnp.pad(x, ((0, 0), (0, 0), (0, pad), (0, 0)))
        return x.reshape(b, x.shape[1], -1, block, x.shape[-1]).transpose(2, 0, 1, 3, 4)

    qt, kt, vt = tiles(rotate(q, pos, rope)), tiles(rotate(k, pos, rope)), tiles(v)
    shape = (b, heads, h // heads, block, 1)
    axis = jnp.arange(block)

    def row(i):
        query = qt[i].reshape(*shape[:-1], d)

        def update(j, state):
            maximum, total, numer = state
            scores = (
                jnp.einsum(
                    "bhgtd,bhsd->bhgts",
                    query,
                    kt[j],
                    preferred_element_type=jnp.float32,
                )
                * d**-0.5
            )
            scores = jnp.where(
                j * block + axis <= i * block + axis[:, None], scores, -jnp.inf
            )
            new = jnp.maximum(maximum, scores.max(-1, keepdims=True))
            correction = jnp.exp(maximum - new)
            p = jnp.exp(scores - new)
            weighted = jnp.einsum(
                "bhgts,bhsd->bhgtd",
                p.astype(v.dtype),
                vt[j],
                preferred_element_type=jnp.float32,
            )
            return (
                new,
                correction * total + p.sum(-1, keepdims=True),
                correction * numer + weighted,
            )

        init = (
            jnp.full(shape, -jnp.inf, jnp.float32),
            jnp.zeros(shape, jnp.float32),
            jnp.zeros((*shape[:-1], v.shape[-1]), jnp.float32),
        )
        _, total, numer = jax.lax.fori_loop(0, i + 1, update, init)
        return (numer / total).reshape(b, h, block, -1).astype(v.dtype)

    out = jax.lax.map(row, jnp.arange(qt.shape[0]))
    return out.transpose(1, 2, 0, 3, 4).reshape(b, h, n + pad, -1)[:, :, :n]
