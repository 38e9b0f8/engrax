import jax
import jax.numpy as jnp
import numpy as np
import pytest

from engrax import (
    append_memories,
    create_memory_bank,
    extended_gqa_attention,
    retrieve_topk,
)
from engrax.rope import Rope
from engrax.sharding import make_sharded_search, shard_layer


@pytest.mark.parametrize("fmt", ["int8", "bf16", "fp4"])
def test_stream_rerank_values(fmt):
    x = jax.random.normal(jax.random.key(20), (1, 2, 23, 16)).astype(jnp.bfloat16)
    b = append_memories(
        create_memory_bank(
            1, 2, 23, 16, key_format=fmt, value_format="int8", retain_originals=True
        ),
        x,
        x,
    )
    q = x[:, :, :4]

    def search(size, rerank=None):
        return retrieve_topk(
            q,
            b.layer(0),
            5,
            -2.0,
            tile_size=size,
            candidate_k=rerank,
            restore_norms=True,
        )

    single = search(23)
    for size in (3, 8):
        np.testing.assert_array_equal(search(size).indices, single.indices)
    exact = search(7, 23)
    np.testing.assert_array_equal(exact.keys[..., 0, :], q)
    np.testing.assert_allclose(
        exact.values[..., 0, :].astype(float), q.astype(float), atol=0.03
    )
    unit = x[0].astype(float) / jnp.linalg.norm(
        x[0].astype(float), axis=-1, keepdims=True
    )
    scores = jnp.einsum("htd,hnd->htn", unit[:, :4], unit)
    np.testing.assert_allclose(exact.scores[0], jax.lax.top_k(scores, 5)[0], atol=1e-5)


def test_metadata_gate_and_positions():
    x = jnp.array([[[[2.0, 0], [0.0, 3.0], [4.0, 0.0]]]])
    bank = append_memories(
        create_memory_bank(1, 1, 2, 2, key_format="bf16"),
        x,
        x,
        positions=jnp.arange(7, 10),
        document_ids=jnp.array([1, 2, 3]),
    )
    np.testing.assert_array_equal(bank.document_ids, [3, 2])
    np.testing.assert_array_equal(bank.positions, [9, 8])
    q = x[:, :, :1]

    def attend(**kwargs):
        return extended_gqa_attention(
            q,
            q,
            q,
            bank.layer(0),
            2,
            sim_threshold=-2,
            return_indices=True,
            rope=Rope(),
            **kwargs,
        )

    off, ids = attend(memory_gate=0.0)
    np.testing.assert_array_equal(off, q)
    assert (ids == -1).all()
    assert (attend(active_layers=jnp.array([False]))[1] == -1).all()
    assert (attend(local_start=9)[1] == jnp.array([1, -1])).all()
    # IDs are ranked by score, while rotations follow original document positions.
    y, _ = attend()
    logits = jnp.array([8 * jnp.cos(1.0), 6 * jnp.sin(2.0), 4]) / jnp.sqrt(2.0)
    np.testing.assert_allclose(
        y.ravel().astype(float), jax.nn.softmax(logits) @ x[0, 0, ::-1], atol=0.03
    )


def test_sharded():
    devices = jax.local_devices()[:2]
    x = jax.random.normal(jax.random.key(1), (1, 1, 32, 8))
    layer = append_memories(create_memory_bank(1, 1, 32, 8), x, x).layer(0)
    q = x[:, :, -2:]
    result = make_sharded_search(devices, 4)(q, shard_layer(layer, devices), -2.0)
    ref = retrieve_topk(q, layer, 4, -2.0)
    for actual, expected in zip(result, ref, strict=True):
        np.testing.assert_allclose(
            np.asarray(actual[0], float), np.asarray(expected, float), atol=1e-5
        )


def test_full_bf16_memory_matches_causal_prefix():
    """A complete uncompressed prefix must agree despite score reordering."""
    from benchmarks.decoder import reference_attention

    q, k, v = [
        jax.random.normal(jax.random.key(i), (1, h, 8, 16), dtype=jnp.bfloat16)
        for i, h in enumerate((4, 2, 2))
    ]
    bank = append_memories(
        create_memory_bank(1, 2, 5, 16, key_format="bf16"), k[:, :, :5], v[:, :, :5]
    )
    rope = Rope(1e5)
    y = extended_gqa_attention(
        q[:, :, 5:],
        k[:, :, 5:],
        v[:, :, 5:],
        bank.layer(0),
        5,
        rope=rope,
        sim_threshold=-2.0,
    )
    ref = reference_attention(q, k, v, rope)[:, :, 5:]
    np.testing.assert_allclose(y.astype(float), ref.astype(float), atol=0.02)


def test_layer_selection_and_int8_values():
    from engrax import select_precision

    assert select_precision("tpu", 128) == "bf16"
    assert select_precision("gpu", 128) == "fp4"
    assert select_precision("cpu", 128) == "int8"
    x = jnp.ones((1, 1, 1, 2))
    layer = append_memories(
        create_memory_bank(1, 1, 2, 2, value_format="int8"), x, x
    ).layer(0)
    with pytest.raises(ValueError, match="retain_originals"):
        retrieve_topk(x, layer, 1, candidate_k=2)
    y, ids = extended_gqa_attention(
        x,
        x,
        x,
        layer,
        1,
        active_layers=jnp.array([False, True]),
        layer_index=1,
        return_indices=True,
    )
    assert (ids == 0).all()
    np.testing.assert_allclose(y.astype(float), x, atol=0.01)


def test_tiled_prefill():
    from benchmarks.decoder import reference_attention
    from engrax.tiled import tiled_prefill

    q, k, v = [
        jax.random.normal(jax.random.key(i), (2, h, 49, 16), dtype=jnp.bfloat16)
        for i, h in enumerate((4, 2, 2))
    ]
    rope = Rope(1e5)
    actual = jax.jit(lambda q, k, v: tiled_prefill(q, k, v, rope, 16))(q, k, v)
    ref = reference_attention(q, k, v, rope)
    np.testing.assert_allclose(actual.astype(float), ref.astype(float), atol=0.018)


def test_conflicts_and_gate():
    from engrax import Source, apply_trust, source_weights

    ids = jnp.array([7, 8, 9, 10, 11])
    sources = [
        Source(7, 0.9, "site", "Paris"),
        Source(8, 0.8, "site", "Rome"),
        Source(9, 1.0, revoked=True),
        Source(10, 0.5),
    ]
    trust = source_weights(ids, sources, margin=0.15)
    np.testing.assert_allclose(trust, [0, 0, 0, 0.5, 0])
    np.testing.assert_allclose(source_weights(ids, sources), [0.9, 0, 0, 0.5, 0])
    x = jnp.ones((1, 1, 5, 4))
    bank = append_memories(create_memory_bank(1, 1, 5, 4), x, x, document_ids=ids)
    q = x[:, :, :1]
    y, hits = extended_gqa_attention(
        q, q, q * 0, bank.layer(0), 1, slot_trust=trust, return_indices=True
    )
    assert int(hits.item()) == 3
    np.testing.assert_allclose(y.astype(float), 1 / 3, atol=0.005)
    trusted = apply_trust(bank.layer(0), sources, margin=0.15)
    trusted_output, selected = extended_gqa_attention(
        q, q, q * 0, trusted, 1, return_indices=True
    )
    np.testing.assert_array_equal(selected, hits)
    np.testing.assert_array_equal(trusted_output, y)
