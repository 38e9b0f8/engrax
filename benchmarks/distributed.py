"""Check a replicated query against a slot-sharded memory layer."""

import jax
import jax.numpy as jnp

from engrax import (
    append_memories,
    create_memory_bank,
    make_sharded_search,
    retrieve_topk,
    shard_layer,
)


def check_shards(devices: list[jax.Device], key_format: str) -> dict:
    """Run one synchronized search across all matching local devices."""
    if len(devices) < 2:
        return {"status": "skipped", "reason": "one local device"}
    count = 1024 * len(devices)
    x = jax.random.normal(jax.random.key(4), (1, 1, count, 64))
    layer = append_memories(
        create_memory_bank(1, 1, count, 64, key_format=key_format), x, x
    ).layer(0)
    query = x[:, :, ::1024]
    expected = retrieve_topk(query, layer, 4, -2.0)
    search = make_sharded_search(devices, 4)
    distributed = shard_layer(layer, devices)
    result = jax.block_until_ready(search(query, distributed, -2.0))
    if not bool(jnp.all(result.indices[0, ..., 0] == expected.indices[..., 0])):
        raise ValueError("sharded top-1 differs from the unsharded reference")
    return {
        "status": "passed",
        "devices": [str(d) for d in devices],
        "slots": count,
        "top1_ids": result.indices[0, ..., 0].ravel().tolist(),
    }
