"""Slot-parallel search with a global candidate merge."""

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array

from .bank import BankLayer
from .search import Retrieval, retrieve_topk


def shard_layer(layer: BankLayer, devices: list[jax.Device]) -> BankLayer:
    """Place equal consecutive slot ranges on devices once, outside the decode loop."""
    if not devices or layer.valid_mask.size % len(devices):
        raise ValueError("capacity must divide evenly across devices")
    mesh = jax.sharding.Mesh(devices, ("slots",))

    def split(x):
        axis = 0 if x.ndim == 1 else 1
        y = jnp.stack(jnp.split(x, len(devices), axis))
        return jax.device_put(
            y, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("slots"))
        )

    return jax.tree_util.tree_map(split, layer)


def make_sharded_search(
    devices: list[jax.Device], top_k: int, *, candidate_k: int | None = None
):
    """Return a pmapped search. Every device receives the same global top-k."""

    if not devices or top_k < 1 or (candidate_k is not None and candidate_k < top_k):
        raise ValueError("provide devices and positive top_k <= candidate_k")

    @partial(jax.pmap, axis_name="slots", devices=devices, in_axes=(None, 0, None))
    def search(query: Array, layer: BankLayer, threshold: float) -> Retrieval:
        size = layer.valid_mask.size
        if top_k > size * len(devices):
            raise ValueError("top_k exceeds total capacity")
        local = retrieve_topk(
            query,
            layer,
            min(size, top_k),
            threshold,
            candidate_k=None if candidate_k is None else min(size, candidate_k),
        )
        ids = jnp.where(
            local.indices >= 0, local.indices + size * jax.lax.axis_index("slots"), -1
        )

        def merge(x, axis):
            return jax.lax.all_gather(x, "slots", axis=axis, tiled=True)

        scores, order = jax.lax.top_k(merge(local.scores, 3), top_k)

        def pick(x):
            return jnp.take_along_axis(merge(x, 3), order[..., None], 3)

        return Retrieval(
            pick(local.keys),
            pick(local.values),
            scores,
            jnp.take_along_axis(merge(ids, 3), order, 3),
        )

    return search
