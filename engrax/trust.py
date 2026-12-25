"""Caller-supplied provenance and conflict policy, independent of query similarity."""

from collections.abc import Iterable
from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array

from .bank import BankLayer


@dataclass(frozen=True)
class Source:
    """One document's reliability and optional mutually exclusive assertion."""

    document_id: int
    trust: float
    claim: str | None = None
    value: str | None = None
    revoked: bool = False


def source_weights(
    document_ids: Array,
    sources: Iterable[Source],
    *,
    minimum: float = 0.0,
    margin: float = 0.0,
) -> Array:
    """Build per-slot weights on ingestion. Unknown and revoked documents cannot vote.

    For each claim keep the highest-trust value only if it beats all alternatives
    by more than margin. Conflicting ties abstain. Use one claim per document.
    """
    if not 0 <= minimum <= 1 or not 0 <= margin <= 1:
        raise ValueError("trust limits must lie in [0,1]")
    known = set()
    claims = {}
    accepted = []
    for s in sources:
        if s.document_id < 0 or s.document_id in known:
            raise ValueError("document IDs must be unique and nonnegative")
        known.add(s.document_id)
        if not 0 <= s.trust <= 1 or (s.claim is None) != (s.value is None):
            raise ValueError("invalid trust or incomplete claim")
        if s.revoked or s.trust < minimum or s.trust == 0:
            continue
        accepted.append(s)
        if s.claim is not None:
            group = claims.setdefault(s.claim, {})
            group[s.value] = max(group.get(s.value, 0.0), s.trust)
    winners = {}
    for claim, group in claims.items():
        ranked = sorted(group, key=group.get, reverse=True)
        if len(ranked) == 1 or group[ranked[0]] > group[ranked[1]] + margin:
            winners[claim] = ranked[0]
    weights = {
        s.document_id: s.trust
        for s in accepted
        if s.claim is None or winners.get(s.claim) == s.value
    }
    if not weights:
        return jnp.zeros(document_ids.shape, jnp.float32)
    ids = jnp.array(sorted(weights), jnp.int32)
    values = jnp.array([weights[i] for i in sorted(weights)], jnp.float32)
    idx = jnp.minimum(jnp.searchsorted(ids, document_ids), ids.size - 1)
    return jnp.where(ids[idx] == document_ids, values[idx], 0.0)


def apply_trust(
    layer: BankLayer,
    sources: Iterable[Source],
    *,
    minimum: float = 0.0,
    margin: float = 0.0,
) -> BankLayer:
    """Apply explicit provenance policy to a snapshot, including a stacked decoder bank.

    Rebuild this view from the original after updates. Rejected slots cannot
    enter the candidate set. Positive reliability weights affect joint attention.
    """
    if layer.document_ids is None:
        raise ValueError("trust requires document IDs")
    weights = source_weights(
        layer.document_ids, sources, minimum=minimum, margin=margin
    )
    return layer._replace(valid_mask=layer.valid_mask & (weights > 0), trust=weights)
