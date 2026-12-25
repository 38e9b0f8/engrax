"""Extended attention on projected tensors."""

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array

from .bank import BankLayer
from .rope import Rope, rotate
from .search import retrieve_topk


@partial(
    jax.jit, static_argnames=("top_k", "return_indices", "rope", "window", "chunk_size")
)
def extended_gqa_attention(
    q: Array,
    k_local: Array,
    v_local: Array,
    bank_layer: BankLayer,
    top_k: int,
    local_mask: Array | None = None,
    sim_threshold: float = 0.25,
    logit_softcap: float | None = None,
    return_indices: bool = False,
    *,
    rope: Rope | None = None,
    window: int | None = None,
    chunk_size: int | None = None,
) -> Array | tuple[Array, Array]:
    """Attend to a prior-only bank and right-aligned causal local tokens.

    Inputs are unrotated [batch, heads, time, dim]. True mask entries allow
    local attention. Returned IDs identify eligible physical slots per head.
    """
    b, h, t, d = q.shape
    heads, n = k_local.shape[1:3]
    width = bank_layer.values.shape[-1]
    if (
        n < t
        or k_local.shape != (b, bank_layer.values.shape[0], n, d)
        or v_local.shape != (b, heads, n, width)
    ):
        raise ValueError(
            "local KV must match bank heads and widths and include the query suffix"
        )
    hits = retrieve_topk(q, bank_layer, top_k, sim_threshold)
    pos = jnp.arange(n)
    suffix = pos[n - t :]
    query = rotate(q, suffix, rope).astype(jnp.bfloat16)
    local = rotate(k_local, pos, rope).astype(jnp.bfloat16)
    memory = rotate(hits.keys, jnp.arange(-top_k, 0), rope)

    def dot(spec: str, x: Array, y: Array) -> Array:
        return jnp.einsum(spec, x, y, preferred_element_type=jnp.float32)

    # Concatenate logits instead of replicating local K/V across query tokens.
    lm = dot("bhtd,bhtkd->bhtk", query, memory)
    ll = dot("bhgtd,bhnd->bhgtn", query.reshape(b, heads, -1, t, d), local).reshape(
        b, h, t, n
    )
    logits = jnp.concatenate((lm, ll), -1) * d**-0.5
    if logit_softcap is not None:
        logits = logit_softcap * jnp.tanh(logits / logit_softcap)
    allowed = pos <= suffix[:, None]
    if window is not None:
        allowed &= pos > suffix[:, None] - window
    if chunk_size is not None:
        allowed &= pos // chunk_size == suffix[:, None] // chunk_size
    if local_mask is not None:
        allowed = allowed & local_mask.astype(bool)
    mask = jnp.concatenate((hits.indices >= 0, jnp.broadcast_to(allowed, ll.shape)), -1)
    logits = jnp.where(mask, logits, -jnp.inf)
    safe = jnp.where(mask.any(-1, keepdims=True), logits, 0)
    probs = jnp.where(mask, jax.nn.softmax(safe, -1), 0).astype(jnp.bfloat16)
    pm, pl = jnp.split(probs, [top_k], -1)
    out = dot("bhtk,bhtkd->bhtd", pm, hits.values)
    out += dot(
        "bhgtn,bhnd->bhgtd",
        pl.reshape(b, heads, -1, t, n),
        v_local.astype(jnp.bfloat16),
    ).reshape(out.shape)
    out = out.astype(jnp.bfloat16)
    return (out, hits.indices) if return_indices else out
