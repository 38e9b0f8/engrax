"""Shape-specialized decoder programs. All model weights are dynamic arguments."""

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp

from engrax import extended_gqa_attention
from engrax.rope import rotate


@dataclass(frozen=True)
class Options:
    top_k: int = 4
    candidate_k: int | None = None


def project_logits(x, final, output, eps):
    y = x.astype(jnp.float32)
    y = (y * jax.lax.rsqrt(jnp.mean(y * y, -1, keepdims=True) + eps)).astype(
        final.dtype
    ) * final
    return (y @ output.T).astype(jnp.float32)


def layer_weights(weights, index):
    """Index inside the loop so partial scopes never copy whole weight ranges."""
    return jax.tree.map(
        lambda w: jax.lax.dynamic_index_in_dim(w, index, keepdims=False), weights
    )


def split_layers(weights, banks):
    """Two homogeneous regions avoid running a search in disabled layers."""
    depth = next(iter(weights.values())).shape[0]
    first = depth if banks is None else depth - banks.valid_mask.shape[0]
    return (
        first,
        jnp.arange(first),
        jnp.arange(first, depth),
    )


@partial(jax.jit, static_argnums=(0, 4, 5, 6, 7))
def prepare(blocks, weights, embedding, batch, first, fmt, candidate_k, value_format):
    ids, lengths = batch
    depth = next(iter(weights.values())).shape[0]

    def local(x, i):
        w = layer_weights(weights, i)
        y, _, _ = blocks.local(x, w)
        return y, None

    def store(x, i):
        w = layer_weights(weights, i)
        y, k, v = blocks.local(x, w)
        banks = blocks.store(
            k, v, lengths, fmt=fmt, candidate_k=candidate_k, value_format=value_format
        )
        return y, banks

    x = embedding[ids]
    if first:
        x, _ = jax.lax.scan(local, x, jnp.arange(first))
    return jax.lax.scan(store, x, jnp.arange(first, depth))[1]


@partial(jax.jit, static_argnums=(0, 1, 2))
def prefill(blocks, options, cache_steps, params, batch, banks, gate, threshold):
    """One dispatch for embedding, decoder, final projection and optional KV writes."""
    embedding, weights, final, output = params
    ids, lengths = batch
    rows = jnp.arange(len(ids))
    first, early, late = split_layers(weights, banks)

    def cache(k, v):
        if not cache_steps:
            return None
        pad = ((0, 0), (0, 0), (0, cache_steps), (0, 0))
        rotated = rotate(k, jnp.arange(k.shape[2]), blocks.rope)
        return jnp.pad(rotated, pad), jnp.pad(v, pad)

    def local(x, i):
        w = layer_weights(weights, i)
        y, k, v = blocks.local(x, w)
        return y, cache(k, v)

    def external(x, item):
        i, bank = item
        w = layer_weights(weights, i)
        q, k, v = blocks.project(x, w)
        y, hits = attend(blocks, options, q, k, v, bank, gate, threshold)
        return blocks.finish(x, w, y), (cache(k, v), hits[rows, :, lengths - 1, :])

    x = embedding[ids]
    caches = selected = None
    if first:
        x, caches = jax.lax.scan(local, x, early)
    if banks is not None:
        x, (kv, hits) = jax.lax.scan(external, x, (late, banks))
        caches = (
            kv
            if caches is None
            else jax.tree.map(lambda a, b: jnp.concatenate((a, b)), caches, kv)
        )
        selected = hits.swapaxes(0, 1)
    logits = project_logits(x[rows, lengths - 1], final, output, blocks.eps)
    return logits, selected, caches


def attend(blocks, options, q, k, v, banks, gate, threshold, start=None):
    """Inline the scan, gathers and joint attention into one XLA computation."""

    def one(q, k, v, bank):
        y, ids = extended_gqa_attention(
            q[None],
            k[None],
            v[None],
            bank,
            options.top_k,
            rope=blocks.rope,
            memory_gate=gate,
            sim_threshold=threshold,
            candidate_k=options.candidate_k,
            return_indices=True,
            query_start=start,
            local_keys_rotated=start is not None,
        )
        return y[0], ids[0]

    return jax.vmap(one)(q, k, v, banks)


def local_step(blocks, q, k, v, start):
    pos = jnp.arange(k.shape[2])
    query_pos = start + jnp.arange(q.shape[2])
    q = rotate(q, query_pos, blocks.rope)
    b, h, t, d = q.shape
    score = (
        jnp.einsum(
            "bhgtd,bhnd->bhgtn",
            q.reshape(b, blocks.kv, -1, t, d),
            k,
            preferred_element_type=jnp.float32,
        )
        * d**-0.5
    )
    p = jax.nn.softmax(jnp.where(pos <= query_pos[:, None], score, -jnp.inf), -1)
    return jnp.einsum("bhgtn,bhnd->bhgtd", p.astype(v.dtype), v).reshape(b, h, t, d)


@partial(jax.jit, static_argnums=(0,))
def append_prompt(blocks, params, cache, ids, start):
    """Read a prepared dense prefix. Return a separate per-query generation cache."""
    embedding, weights, final, output = params

    def layer(x, item):
        w, (old_k, old_v) = item
        q, k, v = blocks.project(x, w)
        k = rotate(k, start + jnp.arange(k.shape[2]), blocks.rope)
        k = jax.lax.dynamic_update_slice_in_dim(old_k, k, start, axis=2)
        v = jax.lax.dynamic_update_slice_in_dim(old_v, v, start, axis=2)
        return blocks.finish(x, w, local_step(blocks, q, k, v, start)), (k, v)

    x, updated = jax.lax.scan(layer, embedding[ids], (weights, cache))
    logits = project_logits(x[:, -1], final, output, blocks.eps)
    return logits.argmax(-1), updated, logits


@partial(
    jax.jit,
    static_argnums=(0, 1, 2, 3),
    static_argnames=("candidate_k", "value_format"),
)
def long_bank(
    blocks,
    chunk,
    first,
    fmt,
    weights,
    embedding,
    ids,
    *,
    candidate_k=None,
    value_format="bf16",
):
    """Encode non-overlapping windows independently and restore global positions."""

    def encode(segment):
        batch = segment[None], jnp.array([chunk], dtype=jnp.int32)
        return prepare(
            blocks, weights, embedding, batch, first, fmt, candidate_k, value_format
        )

    segments = jax.lax.map(encode, ids.reshape(-1, chunk))

    def join(x):
        # [chunks, layers, batch, (heads), slots, (dim)]
        axis = 3 if x.ndim == 4 else 4
        y = jnp.moveaxis(x, 0, axis - 1)
        return y.reshape(*y.shape[: axis - 1], -1, *y.shape[axis + 1 :])

    bank = jax.tree.map(join, segments)
    return bank._replace(
        positions=jnp.broadcast_to(
            jnp.arange(ids.size, dtype=jnp.int32), bank.valid_mask.shape
        )
    )


@partial(jax.jit, static_argnums=(0, 1, 2))
def decode(
    blocks, options, steps, params, first_token, caches, start, banks, gate, threshold
):
    """Greedy continuation in one dispatch. A static token count makes timing comparable."""
    embedding, weights, final, output = params
    first, early, late = split_layers(weights, banks)

    def token_step(state, i):
        token, cache = state
        offset = start + i

        def layer(x, item):
            index, (old_k, old_v), bank = item
            w = layer_weights(weights, index)
            q, k, v = blocks.project(x, w)
            k = rotate(k, offset[None], blocks.rope)
            k = jax.lax.dynamic_update_slice_in_dim(old_k, k, offset, axis=2)
            v = jax.lax.dynamic_update_slice_in_dim(old_v, v, offset, axis=2)
            if bank is None:
                y = local_step(blocks, q, k, v, offset)
            else:
                y, _ = attend(blocks, options, q, k, v, bank, gate, threshold, offset)
            return blocks.finish(x, w, y), (k, v)

        x = embedding[token][:, None, :]
        updated = None
        if first:
            x, updated = jax.lax.scan(
                layer, x, (early, jax.tree.map(lambda a: a[:first], cache), None)
            )
        if banks is not None:
            x, kv = jax.lax.scan(
                layer, x, (late, jax.tree.map(lambda a: a[first:], cache), banks)
            )
            updated = (
                kv
                if updated is None
                else jax.tree.map(lambda a, b: jnp.concatenate((a, b)), updated, kv)
            )
        logits = project_logits(x[:, 0], final, output, blocks.eps)
        next_token = jnp.argmax(logits, -1)
        return (next_token, updated), next_token

    return jax.lax.scan(token_step, (first_token, caches), jnp.arange(steps))[1].T
