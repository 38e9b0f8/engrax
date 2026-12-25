"""Validate placement checks and the report format on the active JAX backend."""

import json

import jax

from benchmarks.charts import latency_chart
from benchmarks.hardware_profiler import available_devices, profile


def test_discovery():
    devices = available_devices()
    assert jax.local_devices()[0] in devices
    assert len({(d.platform, d.device_kind) for d in devices}) == len(devices)


def test_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report = profile([32], [4], 1, True)
    data = json.loads(report.read_text())
    assert data["output_device"] == str(jax.local_devices()[0])
    assert data["verified_outputs"] == ["retrieve_topk", "extended_gqa_attention"]
    fig = latency_chart(data)
    assert len(fig.data) == 2
    assert fig.data[0].y[0] == data["rows"][0]["retrieval_ms"]
    assert (tmp_path / "artifacts/stablehlo/attention_32_4.mlir").is_file()


def test_suite_keeps_timings_when_checkpoint_fails(tmp_path, monkeypatch):
    from zipfile import ZipFile

    from benchmarks.charts import compare_runs
    from benchmarks.suite import run_suite

    monkeypatch.chdir(tmp_path)
    device = jax.local_devices()[0]
    bundle, reports = run_suite(
        [device], "int8", "unknown", capacities=[32], ks=[4], repeats=1
    )
    assert "pretrained" in reports[0]["errors"]
    assert "pretrained" not in reports[0]
    with ZipFile(bundle) as archive:
        assert json.loads(archive.read("summary.json"))["runs"] == reports
        assert f"{device.platform}-{device.id}/latency.html" in archive.namelist()
    assert len(compare_runs(reports, 4).data) == 1


def test_seeded_studies():
    from benchmarks.cases import generate_cases, workplace_cases

    for generate in (generate_cases, workplace_cases):
        cases = generate(200)
        assert generate(200) == cases
        assert generate(200, 123) != cases
        for c in cases:
            assert c.document[c.answer_offset :].startswith(c.target)
            assert c.target not in c.conflicting
            assert c.target not in c.irrelevant


def test_multilayer_reference():
    """Offline miniature checkpoint tests the end-to-end logits, padding and cache."""
    import jax.numpy as jnp
    import numpy as np

    from benchmarks.decoder import Decoder

    cfg = {
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_hidden_layers": 2,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000,
    }

    def tensor(seed, n):
        return (jax.random.normal(jax.random.key(seed), (n, 8)) * 0.2).astype(
            jnp.bfloat16
        )

    weights = {
        "model.embed_tokens.weight": tensor(0, 64),
        "model.norm.weight": jnp.ones(8, jnp.bfloat16),
    }
    for layer in range(2):
        prefix = f"model.layers.{layer}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            weights[prefix + name + ".weight"] = weights["model.norm.weight"]
        for i, p in enumerate(
            (
                "self_attn.q",
                "self_attn.k",
                "self_attn.v",
                "self_attn.o",
                "mlp.up",
                "mlp.gate",
                "mlp.down",
            )
        ):
            weights[prefix + p + "_proj.weight"] = tensor(
                1 + i + layer * 10, 4 if i in (1, 2) else 8
            )
    model = Decoder(cfg, weights)
    doc = (jnp.array([[1, 2, 3, 4], [5, 6, 0, 0]]), jnp.array([4, 2]))
    prompt = (jnp.array([[7, 8], [9, 10]]), jnp.array([2, 2]))
    full = (jnp.array([[1, 2, 3, 4, 7, 8], [5, 6, 9, 10, 0, 0]]), jnp.array([6, 4]))
    banks = model.prepare(doc, 0, "bf16")
    for gate, reference in [(0.0, prompt), (1.0, full)]:
        expected = model.forward(reference)[0]
        actual = model.forward(prompt, banks, gate=gate, threshold=-2.0)[0]
        np.testing.assert_allclose(
            actual.astype(float), expected.astype(float), atol=0.04
        )
