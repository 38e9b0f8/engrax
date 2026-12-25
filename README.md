# engrax

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/38e9b0f8/engrax/blob/main/notebooks/colab_multi_hardware_benchmark.ipynb)

Search a fixed external KV cache from JAX decoder attention. One bank can serve every example in a batch. The library operates between projection and output mixing. The host decoder owns tokenization, normalization, gating, MoE routing and generation.

**Experimental alpha · 0.1.0a1** — CPU tests passed on macOS, Debian and Ubuntu (ARM64). Model profiles have synthetic projection coverage. Full pretrained decoders and accelerator backends still need validation. See the [validation report](validation/README.md), [release notes](.github/CHANGELOG.md) and [contributing guide](.github/CONTRIBUTING.md).

## Quickstart

From this checkout with Python 3.10+ and a JAX backend for your device, run `python -m pip install -e '.[bench]'`.

```python
import jax
import engrax as eg

bank = eg.create_memory_bank(1, 2, 4096, 128)
keys = jax.random.normal(jax.random.key(0), (1, 2, 256, 128))
values = jax.random.normal(jax.random.key(1), keys.shape)
bank = eg.append_memories(bank, keys, values)
q = keys[:, :, :1].repeat(4, axis=1)
out, ids = eg.extended_gqa_attention(
    q,
    keys[:, :, -16:],
    values[:, :, -16:],
    bank.layer(0),
    top_k=8,
    return_indices=True,
)
assert out.shape == (1, 8, 1, 128) and ids.shape == (1, 8, 1, 8)
```

Store **prior-only**, pre-RoPE projections as [layers, KV heads, tokens, width]. Keep a separate bank for each KV shape and access boundary. Appends return a new PyTree. Maintain any document IDs alongside physical slots, starting at the old write pointer and wrapping modulo capacity. Overwrites invalidate old citations. For large updates consider donating the old bank through an outer JIT when it is no longer needed.

Pass unrotated Q, K, V as [batch, heads, time, width]. Query heads form contiguous groups per KV head. Local queries align with the final T local keys. A boolean local mask broadcastable to [B,H,T,N] further restricts causal attention. Empty rows return zero. The caller must exclude future tokens from external storage. IDs are per-head retrieval candidates, with -1 for rejected hits. They cannot establish causal influence on generated text.

## Computation

For each unit key u, store s = max(abs(u))/127 in BF16 and round(u/s) in INT8. Zero vectors map to zero. Search scores are normalized query dot products with the codes, multiplied by s. Search scans all slots and selects exact top-k **over quantized directions**. Scores can differ slightly from unquantized cosine. Only selected vectors are reconstructed. Values retain BF16 precision. At width 128 this saves about 49% of key bytes and 25% of combined KV bytes.

`retrieve_topk` returns named fields keys, values, scores and indices. The default threshold is 0.25. Attention uses normalized memory keys and caller-supplied local keys. It concatenates scaled memory and local logits, optionally applies c tanh(logit/c) for positive c, masks invalid entries, and applies one FP32 softmax. Separate BF16 value contractions avoid tiling the local context. Expanded MLA can set `value_dim` independently. Latent projection and decompression stay in the decoder.

`engrax.rope.Rope` places memory at -k through -1 and local tokens at 0 through N-1. Use None for NoPE. Partial, proportional, adjacent-pair and linearly scaled rotations are available. For scaled FP8 input, apply key scales before normalization and pass broadcastable `value_scale` to append. `engrax.bank.fp8_layer` provides a read-only E4M3 alternative. Both searches use FP32 dot products. Hardware-native low-precision instructions are backend dependent.

## 2026 attention compatibility

Use `adapter = eg.get_model_adapter(name)`, allocate using `adapter.dimensions(layer)`, and pass `**adapter.options(layer)` to attention. Layer numbers start at zero. Override `global_layer` on both calls for irregular schedules. Check checkpoint metadata before use. These are projection presets, with synthetic tests for representative shapes.

| Preset | Integration boundary |
|---|---|
| [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json) / mistral-5-nano | 16 query heads, one KV head, width 256. Set theta from the checkpoint. Small 4 alias needs its own projection settings. |
| [Qwen4 35B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) | Full attention blocks only. Apply bias before attention and gate afterwards. Qwen3.8 is a family alias. |
| [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B/blob/main/config.json), [E4B](https://huggingface.co/google/gemma-4-E4B/blob/main/config.json), [26B](https://huggingface.co/google/gemma-4-26B-A4B/blob/main/config.json), [31B](https://huggingface.co/google/gemma-4-31B/blob/main/config.json) | Separate 256-wide sliding and 512-wide global banks. PLE stays upstream. Set attention softcap only where specified. |
| [Llama 4](https://huggingface.co/docs/transformers/model_doc/llama4) Scout / Maverick | Scout-shaped iRoPE preset with chunked rotary and global NoPE. Align local cache to chunk boundaries. |
| [Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/main/config.json) | Dense grouped attention with sliding rotary and global unrotated layers. |

## Measure and verify

```sh
python -m benchmarks.hardware_profiler --export-stablehlo
python -m benchmarks.model_matrix_eval --top-k 8
python -m pip install -e '.[dev]'
python -m pytest -q
python -m build --outdir artifacts/dist
```

The profiler runs batch-one decode with 8 query heads, 2 KV heads, width 128 and 128 local tokens. It prints synchronized medians and writes JSON reports under `artifacts/benchmarks/`. Compiler exports go to `artifacts/stablehlo/` and Colab bundles to `artifacts/colab/`. Peak memory is the cumulative allocator high-water mark when available or CPU process RSS, including setup. Effective GB/s counts logical scan bytes per retrieval second. It is not a hardware counter.

The matrix runner uses seeded BF16 projection matrices by default. Put unpacked floating-point safetensors under checkpoints/PROFILE/ using the exact runner name. The runner tries separate HF q_proj, k_proj and v_proj weights at layer 0 (3 for Qwen) when the estimated device budget permits. For custom names add mapping.json such as `{"q":"attn.wq.weight","k":"attn.wk.weight","v":"attn.wv.weight"}` with optional q_bias, k_bias and v_bias. The loader reads selected tensors only, in [out, in] layout. Convert packed or block-quantized weights first.

Recall measures top-k overlap with a float32 scan of BF16 projections. Citation probes replay known keys and check the top slot before and after moving all pairs by 64 slots. These controlled tests do not measure generated answer quality.

JAX lowers the fixed shapes to StableHLO via XLA. Changing capacity, top-k, sequence shape or static routing options triggers specialization. CPU, GPU, TPU and other PJRT runtimes require compatible JAX installations and support for the lowered operations. Validate each backend separately.

## Packed FP4 keys

Use `eg.create_memory_bank(1, 2, 4096, 128, key_format="fp4")` for the same append, retrieval and attention APIs. INT8 remains the default. FP4 requires an even key width. The legacy `keys_int8` field holds packed uint8 bytes in FP4 mode. Each byte stores two signed E2M1 numbers, with the even channel in the low nibble. Blocks of 32 channels share a BF16 max-absolute scale divided by six. The last block may be short. Values stay BF16.

At width 128, one key costs 72 bytes including scales, versus 130 bytes for INT8 or 256 for BF16. Combined key and value storage falls from 386 to 328 bytes per head and slot. Retrieval decodes tiles to FP32 using JAX operations. The 8 MiB tile target bounds decoded key data, excluding compiler temporaries and scores. This portable layout makes no assumption about native FP4 instructions or vendor checkpoint formats. Check recall and latency before enabling it.

```sh
python -m benchmarks.hardware_profiler --format fp4 --export-stablehlo
python -m benchmarks.model_matrix_eval --format fp4
./validation/docker.sh
```

The Docker script builds the package on Debian 12 and Ubuntu 24.04, then runs tests and an FP4 lowering and timing probe with networking disabled. Both images use the Docker host's Linux CPU architecture. They share a kernel. Run the same tests natively for other kernels and on accelerator hosts for device coverage.

## License

[Apache License 2.0](LICENSE)

## Colab and pretrained inference

Choose a runtime and run all cells. The notebook tests one device per available JAX hardware type and checks the device of synchronized warmup outputs for both JIT calls. Each backend has a separate folder in the ZIP, with an offline Plotly chart and a JSON summary. Upload previous ZIPs or summary files in the last cell to compare different Colab sessions.

By default the notebook downloads the public SmolLM2-135M checkpoint. SmolLM2-360M is optional. The JAX runner processes a document and a prompt separately, then compares next-token predictions with an empty bank and document memory at every layer. It records the checkpoint revision, device and target probabilities. A single example tests inference and does not establish a quality gain. Synthetic projection probes are opt-in.

Run the same check locally after installing the benchmark extras.

```sh
python -c 'from benchmarks.pretrained import evaluate_checkpoint; print(evaluate_checkpoint())'
```
