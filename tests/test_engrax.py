"""Numerical contracts and lowering checks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from engrax import (
    append_memories,
    create_memory_bank,
    extended_gqa_attention,
    get_model_adapter,
    retrieve_topk,
)
from engrax.adapters import load_weights
from engrax.bank import normalize
from engrax.rope import Rope, rotate


def test_ring():
    b = create_memory_bank(2, 1, 4, 2)
    x = jnp.broadcast_to(jnp.arange(9)[None, None, :, None], (2, 1, 9, 2))
    b = append_memories(b, x[:, :, :2], x[:, :, :2])
    np.testing.assert_array_equal(b.valid_mask, [1, 1, 0, 0])
    assert b.key_scales[0, 0, 0, 0] == 0
    b = append_memories(b, x[:, :, 2:], x[:, :, 2:])
    np.testing.assert_array_equal(b.values[1, 0, :, 0], [8, 5, 6, 7])
    assert b.write_ptr == 1 and b.keys_int8.dtype == jnp.int8
    assert b.values.dtype == b.key_scales.dtype == jnp.bfloat16


@pytest.mark.parametrize("heads", [1, 2, 4])
def test_recall(heads):
    x = jax.random.normal(jax.random.key(3), (1, heads, 32, 64), dtype=jnp.bfloat16)
    b = append_memories(create_memory_bank(1, heads, 64, 64), x, x)
    q = jnp.repeat(x[:, :, :3], 4 // heads, axis=1)
    q = jnp.concatenate([q, -q], axis=0)
    r = retrieve_topk(q, b.layer(0), 5, -2.0)
    ref = jnp.einsum(
        "bhtd,hnd->bhtn", normalize(q), normalize(jnp.repeat(x[0], 4 // heads, axis=0))
    )
    np.testing.assert_allclose(r.scores, jax.lax.top_k(ref, 5)[0], atol=0.006)
    assert (r.indices[0, :, :, 0] == jnp.arange(3)).all()
    assert (r.values[0, :, :, 0, :] == q[0]).all()
    assert (r.indices < 32).all()
    with pytest.raises(ValueError):
        retrieve_topk(q, b.layer(0), 65)


def test_causal_and_empty():
    b = create_memory_bank(1, 1, 4, 2, value_dim=1)
    q = jnp.ones((1, 2, 2, 2))
    x = q[:, :1]
    v = jnp.array([1.0, 5.0]).reshape(1, 1, 2, 1)
    y, ids = extended_gqa_attention(
        q, x, v, b.layer(0), 2, return_indices=True, logit_softcap=2.0
    )
    np.testing.assert_array_equal(y[0, 0, :, 0], [1, 3])
    assert (ids == -1).all()
    mask = jnp.zeros((2, 2), bool)
    assert (extended_gqa_attention(q, x, v, b.layer(0), 2, local_mask=mask) == 0).all()
    b = append_memories(b, x, v)
    y, ids = extended_gqa_attention(
        q, x, v, b.layer(0), 3, local_mask=mask, return_indices=True
    )
    assert (y == 3).all() and (ids[..., 2] == -1).all()
    assert (retrieve_topk(-q, b.layer(0), 2).indices == -1).all()


def test_export():
    b = create_memory_bank(1, 1, 8, 8)
    x = jnp.ones((1, 1, 1, 8))

    def step(bank, q):
        updated = append_memories(bank, q, q)
        return extended_gqa_attention(
            q, q, q, updated.layer(0), 2, rope=Rope(1e6, 2), return_indices=True
        )

    compiled = jax.jit(step).lower(b, x)
    ir = str(compiled.compiler_ir(dialect="stablehlo"))
    assert "stablehlo.dot_general" in ir and "tensor<?" not in ir
    assert compiled.compile()(b, x)[1].shape == (1, 1, 1, 2)


def test_routing():
    llama = get_model_adapter("meta-llama/Llama-4-Scout-17B-16E-Instruct")
    assert llama.options(3)["rope"] is None and llama.options(0)["chunk_size"]
    assert get_model_adapter("gemma-4").options(0)["window"] == 512
    assert get_model_adapter("muse-glimmer").options(3)["rope"] is None
    assert get_model_adapter("mistral-5-nano").head_dim == 256
    with pytest.raises(ValueError):
        get_model_adapter("qwen-4").options(0)
    with pytest.raises(ValueError):
        get_model_adapter("unknown")
    x = jnp.ones((2, 8))
    assert rotate(x, jnp.arange(2), None) is x
    for interleaved in [True, False]:
        rope = Rope(1e7, 2, 4, interleaved)
        y = rotate(x, jnp.arange(2), rope)
        np.testing.assert_allclose(rotate(y, -jnp.arange(2), rope), x, atol=1e-6)


def test_weights(tmp_path):
    st = pytest.importorskip("safetensors.numpy")
    st.save_file({"proj": np.ones((2, 2), np.float32)}, tmp_path / "test.safetensors")
    assert load_weights(tmp_path, {"q": "proj"})["q"].shape == (2, 2)


def test_fp8():
    from engrax.bank import fp8_layer

    x = jnp.eye(4)[None]
    layer = fp8_layer(x, x, jnp.ones(4, bool))
    r = retrieve_topk(x[None], layer, 1)
    np.testing.assert_array_equal(r.indices.ravel(), jnp.arange(4))
    b = append_memories(
        create_memory_bank(1, 1, 4, 4),
        x[None],
        x[None].astype(jnp.float8_e4m3fn),
        value_scale=jnp.array(2.0),
    )
    assert b.values.max() == 2


def test_grouped_reference():
    q, k, v = [
        jax.random.normal(jax.random.key(i), shape)
        for i, shape in enumerate([(2, 4, 3, 8), (2, 2, 5, 8), (2, 2, 5, 8)])
    ]
    b = append_memories(create_memory_bank(1, 2, 5, 8), k[:1], v[:1])
    layer = b.layer(0)
    r = retrieve_topk(q, layer, 3, -2.0, restore_norms=True)
    result = extended_gqa_attention(
        q, k, v, layer, 3, sim_threshold=-2.0, logit_softcap=1.5
    )

    def concat(mem, local):
        expanded = jnp.repeat(local.astype(jnp.bfloat16), 2, axis=1)
        return jnp.concatenate(
            (mem, jnp.broadcast_to(expanded[:, :, None], (2, 4, 3, 5, 8))), axis=3
        ).astype(float)

    logits = (concat(r.keys, k) * q.astype(jnp.bfloat16)[..., None, :]).sum(-1) / 8**0.5
    logits = 1.5 * jnp.tanh(logits / 1.5)
    mask = jnp.arange(8) <= jnp.arange(5, 8)[:, None]
    expected = (
        jax.nn.softmax(jnp.where(mask, logits, -jnp.inf), -1)[..., None]
        * concat(r.values, v)
    ).sum(-2)
    np.testing.assert_allclose(result.astype(float), expected, atol=0.01)


def test_gemma_global():
    adapter = get_model_adapter("google/gemma-4-26B-A4B")
    assert adapter.dimensions(5) == (2, 512)
    x = jnp.ones((1, 512))
    y = rotate(x, jnp.ones(1), adapter.options(5)["rope"])
    np.testing.assert_array_equal(y[:, 64:256], x[:, 64:256])
    assert y[0, 256] != 1


def test_checkpoint_probe(tmp_path):
    st = pytest.importorskip("safetensors.numpy")
    from benchmarks.model_matrix_eval import evaluate

    root = tmp_path / "gemma-4-E2B"
    root.mkdir()
    rng = np.random.default_rng(0)
    st.save_file(
        {
            f"model.layers.0.self_attn.{p}_proj.weight": rng.standard_normal(
                (size, 1536), dtype=np.float32
            )
            for p, size in (("q", 2048), ("k", 256), ("v", 256))
        },
        root / "model.safetensors",
    )
    result = evaluate(root.name, tmp_path)
    assert result["weights"] == "checkpoint"
    assert result["recall"] > 0.94
    assert result["citation"] == result["counterfactual"] == 1


def test_fp4_layout():
    from engrax.fp4 import pack, unpack

    x = jnp.array([[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -6.0]])
    codes, scales = pack(x)
    np.testing.assert_array_equal(codes, [[0x10, 0x32, 0x54, 0x76, 0xF9]])
    np.testing.assert_array_equal(unpack(codes, scales), x)
    ties = jnp.array([[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0]])
    np.testing.assert_array_equal(unpack(*pack(ties)), [[0, 1, 1, 2, 2, 4, 4, 6]])
    with pytest.raises(ValueError, match="even"):
        create_memory_bank(1, 1, 3, 7, key_format="fp4")


def test_fp4_tiled_search():
    from engrax.fp4 import unpack

    x = jax.random.normal(jax.random.key(23), (1, 2, 16423, 66))
    bank = create_memory_bank(1, 2, 16419, 66, key_format="fp4")
    bank = append_memories(bank, x, x)
    assert bank.keys_int8.shape == (1, 2, 16419, 33)
    assert bank.key_scales.shape[-1] == 3 and bank.write_ptr == 4
    layer = bank.layer(0)
    q = jnp.repeat(x[:, :, -6:], 2, axis=1)
    r = retrieve_topk(q, layer, 8, -2.0)
    decoded = unpack(layer.keys_int8, layer.key_scales)
    scores = jnp.einsum(
        "bhtd,hnd->bhtn",
        normalize(q),
        jnp.repeat(decoded, 2, axis=0),
        precision=jax.lax.Precision.HIGHEST,
    )
    np.testing.assert_allclose(r.scores, jax.lax.top_k(scores, 8)[0], atol=1e-5)
    assert (r.indices[..., 0] == jnp.array([16417, 16418, 0, 1, 2, 3])).all()
    assert (r.values[..., 0, :] == q.astype(jnp.bfloat16)).all()
    assert (
        float(jnp.mean((r.keys[..., 0, :].astype(float) - normalize(q)) ** 2)) < 0.0003
    )


def test_fp4_compiled_attention():
    b = create_memory_bank(1, 1, 16, 64, key_format="fp4")
    x = jnp.ones((1, 1, 1, 64))

    def step(bank, q):
        bank = append_memories(bank, q, q)
        return extended_gqa_attention(q, q, q, bank.layer(0), 3, return_indices=True)

    lowered = jax.jit(step).lower(b, x)
    assert "tensor<?" not in str(lowered.compiler_ir(dialect="stablehlo"))
    y, ids = lowered.compile()(b, x)
    assert (y == 1).all() and (ids[..., 1:] == -1).all()
    zeros = jnp.zeros_like(x)
    r = retrieve_topk(x, append_memories(b, zeros, zeros).layer(0), 2)
    assert (r.indices == -1).all() and (r.keys == 0).all()
