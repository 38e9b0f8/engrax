"""Extended attention on projected tensors."""

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array

from .bank import BankLayer
from .rope import Rope, rotate
from .search import retrieve_topk


@partial(
    jax.jit,
    inline=True,
    static_argnames=(
        "top_k",
        "return_indices",
        "rope",
        "window",
        "chunk_size",
        "candidate_k",
        "restore_norms",
        "tile_size",
        "local_keys_rotated",
    ),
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
    memory_gate: float | Array = 1.0,
    active_layers: Array | None = None,
    layer_index: int = 0,
    local_start: Array | int | None = None,
    candidate_k: int | None = None,
    tile_size: int | None = None,
    restore_norms: bool = True,
    slot_trust: Array | None = None,
    query_start: int | Array | None = None,
    local_keys_rotated: bool = False,
) -> Array | tuple[Array, Array]:
    """Attend to a prior-only bank and right-aligned causal local tokens.

    Inputs are [batch, heads, time, dim]. Set local_keys_rotated only for
    a cache already rotated at absolute local indices. True mask entries allow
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
    if bank_layer.trust is not None:
        slot_trust = (
            bank_layer.trust
            if slot_trust is None
            else bank_layer.trust * jnp.clip(slot_trust, 0.0, 1.0)
        )
    if slot_trust is not None:
        if slot_trust.shape != bank_layer.valid_mask.shape:
            raise ValueError("slot_trust must match capacity")
        slot_trust = jnp.where(jnp.isfinite(slot_trust), jnp.clip(slot_trust, 0, 1), 0)
        bank_layer = bank_layer._replace(
            valid_mask=bank_layer.valid_mask & (slot_trust > 0)
        )
    if local_start is not None and bank_layer.positions is not None:
        bank_layer = bank_layer._replace(
            valid_mask=bank_layer.valid_mask & (bank_layer.positions < local_start)
        )
    hits = retrieve_topk(
        q,
        bank_layer,
        top_k,
        sim_threshold,
        candidate_k=candidate_k,
        tile_size=tile_size,
        restore_norms=restore_norms,
    )
    gate = jnp.clip(jnp.asarray(memory_gate, jnp.float32), 0, 1)
    if active_layers is not None:
        gate = jnp.where(active_layers[layer_index], gate, 0.0)
    if slot_trust is not None:
        gate = gate * slot_trust[jnp.maximum(hits.indices, 0)]
    indices = jnp.where(gate > 0, hits.indices, -1)
    pos = jnp.arange(n)
    suffix = pos[n - t :] if query_start is None else query_start + jnp.arange(t)
    query = rotate(q, suffix, rope).astype(jnp.bfloat16)
    local = (k_local if local_keys_rotated else rotate(k_local, pos, rope)).astype(
        jnp.bfloat16
    )
    offsets = jnp.arange(-top_k, 0)
    if rope is not None and bank_layer.positions is not None:
        positions = bank_layer.positions
        if local_start is None:
            local_start = jnp.max(jnp.where(bank_layer.valid_mask, positions, -1)) + 1
        offsets = positions[jnp.maximum(indices, 0)] - local_start
        indices = jnp.where(offsets < 0, indices, -1)
    memory = rotate(hits.keys, offsets, rope)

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
    # Multiply external probability mass before joint normalization.
    logits = jnp.concatenate(
        (logits[..., :top_k] + jnp.log(jnp.maximum(gate, 1e-30)), logits[..., top_k:]),
        -1,
    )
    allowed = pos <= suffix[:, None]
    if window is not None:
        allowed &= pos > suffix[:, None] - window
    if chunk_size is not None:
        allowed &= pos // chunk_size == suffix[:, None] // chunk_size
    if local_mask is not None:
        allowed = allowed & local_mask.astype(bool)
    mask = jnp.concatenate((indices >= 0, jnp.broadcast_to(allowed, ll.shape)), -1)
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
    return (out, indices) if return_indices else out
