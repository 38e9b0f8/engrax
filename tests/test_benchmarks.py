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
    compressed = Decoder(
        cfg, weights, weight_format="int8", shards=min(2, len(jax.local_devices()))
    )
    assert compressed.weights["qkv"].dtype == jnp.int8
    assert len(compressed.weights["qkv"].devices()) == len(compressed.devices)
    assert compressed.weights["qkv"].addressable_shards[0].data.shape[1] == 16 // len(
        compressed.devices
    )
    inputs = jnp.array([[1, 2, 3, 4]])
    approx = compressed.begin(inputs, 2)[2]
    np.testing.assert_allclose(approx, model.begin(inputs, 2)[2], atol=0.08)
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

    # Generation must advance positions in a fixed-size cache without attending
    # to the unwritten tail. Compare with full-prefix recomputation.
    for bank in (None, banks, model.prepare(doc, 1, "int8")):
        ids = prompt[0]
        first, cache, _ = model.begin(ids, 3, bank)
        tokens = model.continue_tokens(first, cache, ids.shape[1], 3, bank)
        for i in range(3):
            ids = jnp.concatenate((ids, first[:, None]), axis=1)
            logits, _ = model.forward(
                (ids, jnp.full((2,), ids.shape[1])), bank, gate=1.0, threshold=-2.0
            )
            first = logits.argmax(-1)
            np.testing.assert_array_equal(tokens[:, i], first)

    from benchmarks import compiled

    prefix = doc[0][:1]
    suffix = prompt[0][:1]
    _, cache, _ = model.begin(prefix, 5)
    _, _, cached = compiled.append_prompt(model.blocks, model.params, cache, suffix, 4)
    _, _, dense = model.begin(jnp.concatenate((prefix, suffix), 1), 3)
    np.testing.assert_allclose(cached.astype(float), dense.astype(float), atol=0.04)
    joined = compiled.long_bank(
        model.blocks, 2, 0, "int8", model.weights, model.embedding, prefix
    )
    assert joined.valid_mask.shape == (2, 1, 4)
    np.testing.assert_array_equal(joined.positions[0, 0], jnp.arange(4))
    for layer in range(2):
        for p, size in zip("qkv", (8, 4, 4)):
            weights[f"model.layers.{layer}.self_attn.{p}_proj.bias"] = jnp.zeros(
                size, jnp.bfloat16
            )
    biased = Decoder(dict(cfg, model_type="qwen2"), weights)
    np.testing.assert_array_equal(biased.forward(prompt)[0], model.forward(prompt)[0])


def test_strict_break_even():
    from benchmarks.crossover import break_even

    rows = [
        {"slots": 128, "method": m, "build_ms": b, "request_ms": r}
        for m, b, r in [
            ("prompt", 0, 10),
            ("cached_prefix", 15, 5),
            ("external", 10, 5),
        ]
    ]
    assert [x["sustained_break_even_queries"] for x in break_even(rows)] == [3, 1]
    rows[1]["request_ms"] = 4
    assert break_even(rows)[1]["sustained_break_even_queries"] is None


def test_trace_requires_device_events(tmp_path):
    import gzip

    from benchmarks.profiling import trace_summary

    meta = {"name": "process_name", "pid": 2, "args": {"name": "/device:GPU:0"}}
    for pid in (1, 2):
        event = {"name": "kernel", "pid": pid, "ph": "X", "dur": 5}
        with gzip.open(tmp_path / "perfetto_trace.json.gz", "wt") as f:
            json.dump({"traceEvents": [meta, event]}, f)
        assert trace_summary(tmp_path)["gpu_trace_verified"] == (pid == 2)

    events = [
        meta,
        {"pid": 1, "ph": "X", "name": "external_decode", "ts": 100, "dur": 1000},
        {**event, "ts": 50, "dur": 650},
        {**event, "ts": 500, "dur": 400},
    ]
    with gzip.open(tmp_path / "perfetto_trace.json.gz", "wt") as f:
        json.dump({"traceEvents": events}, f)
    assert trace_summary(tmp_path)["gpu_stage_coverage"]["external_decode"] == {
        "events": 2,
        "covered_ms": 0.8,
    }


def test_checkpoint_streaming_and_host_limit(tmp_path):
    import jax.numpy as jnp
    import numpy as np

    from benchmarks.decoder import _stream_layers, available_host_bytes

    expected = jnp.arange(120, dtype=jnp.bfloat16).reshape(5, 6, 4)
    np.testing.assert_array_equal(_stream_layers(lambda i: expected[i], 5), expected)
    (tmp_path / "meminfo").write_text("MemAvailable: 1024 kB\n")
    (tmp_path / "memory.max").write_text("800000")
    (tmp_path / "memory.current").write_text("300000")
    assert available_host_bytes(tmp_path, tmp_path) == 500000
    (tmp_path / "memory.max").write_text("max")
    assert available_host_bytes(tmp_path, tmp_path) == 1024**2
