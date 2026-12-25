# engrax

[**Run all three Qwen 3B experiments in Colab**](https://colab.research.google.com/github/38e9b0f8/engrax/blob/main/notebooks/qwen_retrieval.ipynb) · [Custom retrieval lab](https://colab.research.google.com/github/38e9b0f8/engrax/blob/main/notebooks/retrieval_lab.ipynb)

Original hardware profiler

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/38e9b0f8/engrax/blob/main/notebooks/colab_multi_hardware_benchmark.ipynb)

Search a fixed external KV cache from JAX decoder attention. One bank can serve every example in a batch. The library operates between projection and output mixing. The host decoder owns tokenization, normalization, gating, MoE routing and generation.

**Experimental alpha · 0.1.0a1** — CPU tests passed on macOS, Debian and Ubuntu (ARM64). Model profiles have synthetic projection coverage. Pretrained tests cover SmolLM2. Verify each checkpoint and backend independently. See the [validation report](validation/README.md), [release notes](.github/CHANGELOG.md) and [contributing guide](.github/CONTRIBUTING.md).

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

Store **prior-only**, pre-RoPE projections as [layers, KV heads, tokens, width]. Keep a separate bank for each KV shape and access boundary. Appends return a new PyTree. Pass integer `document_ids` and `positions` to `append_memories`. The defaults are document 0 and a monotonic token position. Resolve nonnegative retrieval indices against the same bank snapshot. Overwrites invalidate old citations. For large updates consider donating the old bank through an outer JIT when it is no longer needed.

Pass unrotated Q, K, V as [batch, heads, time, width]. Query heads form contiguous groups per KV head. Local queries align with the final T local keys. A boolean local mask broadcastable to [B,H,T,N] further restricts causal attention. Empty rows return zero. The caller must exclude future tokens from external storage. IDs are per-head retrieval candidates, with -1 for rejected hits. They cannot establish causal influence on generated text.

## Computation

For each unit key u, store s = max(abs(u))/127 in BF16 and round(u/s) in INT8. Zero vectors map to zero. Search scores are normalized query dot products with the codes, multiplied by s. Search scans all slots and selects exact top-k **over quantized directions**. Scores can differ slightly from unquantized cosine. INT8 restores only selected keys. FP4 decodes a tile at a time. Each stored vector has a separate BF16 norm.

`retrieve_topk` returns named fields keys, values, scores and indices. The default threshold is 0.25. Retrieval returns directions by default. Attention restores original magnitudes before rotating selected keys. It concatenates scaled memory and local logits, optionally applies c tanh(logit/c) for positive c, masks invalid entries, and applies one FP32 softmax. Separate BF16 value contractions avoid tiling the local context. Expanded MLA can set `value_dim` independently. Latent projection and decompression stay in the decoder.

`engrax.rope.Rope` uses stored token positions relative to `local_start`, which defaults to one past the latest valid position. Supply a common position timeline across documents. Explicitly setting the start excludes later records before retrieval. Use None for NoPE. Partial, proportional, adjacent-pair and linearly scaled rotations are available. For scaled FP8 input, apply key scales before normalization and pass broadcastable `value_scale` to append. `engrax.bank.fp8_layer` provides a read-only E4M3 alternative. Both searches use FP32 dot products. Hardware-native low-precision instructions are backend dependent.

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

Use `eg.create_memory_bank(1, 2, 4096, 128, key_format="fp4")` for the same append, retrieval and attention APIs. INT8 remains the default. FP4 requires an even key width. The legacy `keys_int8` field holds packed uint8 bytes in FP4 mode. Each byte stores two signed E2M1 numbers, with the even channel in the low nibble. Blocks of 32 channels share a BF16 max-absolute scale divided by six. The last block may be short. Values default to BF16.

At width 128, including scales and norms, one FP4 key costs 74 bytes and an INT8 key costs 132 bytes. Positions, document IDs and validity add nine bytes shared across heads and layers per slot. Retrieval decodes tiles to FP32 using JAX operations. The 8 MiB tile target bounds decoded key data, excluding compiler temporaries and scores. This portable layout makes no assumption about native FP4 instructions or vendor checkpoint formats. Check recall and latency before enabling it.

```sh
python -m benchmarks.hardware_profiler --format fp4 --export-stablehlo
python -m benchmarks.model_matrix_eval --format fp4
./validation/docker.sh
```

The Docker script builds the package on Debian 12 and Ubuntu 24.04, then runs tests and an FP4 lowering and timing probe with networking disabled. Both images use the Docker host's Linux CPU architecture. They share a kernel. Run the same tests natively for other kernels and on accelerator hosts for device coverage.

## Memory controls

```python
import engrax as eg

bank = eg.create_memory_bank(
    1, 2, 4096, 128, key_format="fp4", value_format="int8", retain_originals=True
)
```

- Use `key_format="bf16"` for raw BF16 keys. The optional `auto` policy chooses BF16 on TPU, FP4 on GPU with even widths and INT8 otherwise. This static heuristic favors GPU storage savings. Explicit INT8 remains the default. INT8 values use a separate symmetric scale per vector.
- `tile_size` bounds the scan. Each tile merges into a fixed-size top-k. For mixed precision, set `candidate_k=32` with `top_k=8` on a bank created with `retain_originals=True`. This reranks 32 candidates by FP32 cosine on a **second full BF16 key copy**. The profiler includes those bytes. Reranking cannot recover omitted candidates.
- `memory_gate` multiplies external probability mass before normalization. Zero excludes all hits, one applies the ordinary joint softmax. Supply a scalar, or an array broadcastable to [B,H,T,1]. `active_layers` is a boolean vector indexed by `layer_index`. Skip whole blocks in the host decoder to avoid inactive search compute.
- For multiple local devices, call `shards = eg.shard_layer(bank.layer(0), devices)` once and `search = eg.make_sharded_search(devices, 8)`. Then `search(q, shards, 0.25)` returns a replicated retrieval with a leading device axis and global physical slot IDs. Capacity must divide evenly. Reranking budgets apply per shard. This partitions search, not the decoder weights or training.

## Paired checkpoint study

```sh
python -m benchmarks.pretrained --count 200 --batch-size 8 --dataset workplace
python -m benchmarks.pretrained --count 200 --batch-size 8 --dataset controlled --scope all
python -m benchmarks.pretrained --count 200 --batch-size 8 --dataset workplace --scope all --gate 1 --threshold -2
python -m benchmarks.hardware_profiler --format fp4 --value-format int8 --rerank
```

The notebook defaults to eight cases and the last quarter of layers at gate 0.1. Use the same seed and model revision for paired comparisons. The runner checks disabled-memory logits against a separate dense causal attention implementation sharing projections, RoPE and the rest of the decoder. It reports maximum absolute logit error on the original prompt. This is an internal reference, not independent verification against a vendor runtime.

Each case has one target token. The controlled set varies record order, entity and answer. Workplace cases paraphrase fictional emails and handovers. The study measures exact next-token accuracy, mean target probability, target-token perplexity (exponential of mean negative log probability), and synchronized forward latency per example excluding bank construction, tokenization and warmup. Retrieval recall is the fraction of final-query head/layer pairs selecting the answer token at least once among four candidates. It is not document-level recall.

The prompt and full-prefix controls use the whole record. `full_prefix` and `prefix_top4` use BF16 at every layer, gate one and no similarity cutoff. The latter keeps four keys. The other sparse conditions use the chosen layer range and gate, threshold 0.25 by default, k=4 and BF16 values. Irrelevant and contradictory controls use INT8 keys. The value and rerank toggles apply to the profiler and single-prompt probe only.

Reports include a UTC timestamp, optional self-reported runtime label, visible device inventory, package versions, observed placement and stage errors. No accelerator selection is required. TPU hints alone do not prove TPU execution.

## License

[Apache License 2.0](LICENSE)

## Colab and pretrained inference

Choose a runtime and run all cells. The notebook tests one device per available JAX hardware type and checks the device of synchronized warmup outputs for both JIT calls. Each backend has a separate folder in the ZIP, with an offline Plotly chart and a JSON summary. Upload previous ZIPs or summary files in the last cell to compare different Colab sessions.

By default the notebook downloads the public SmolLM2-135M checkpoint. SmolLM2-360M and 1.7B are optional. The JAX runner processes a document and a prompt separately, then compares next-token predictions with memory disabled and enabled on selected layers. It records the checkpoint revision, device and target probabilities. A single example tests inference and does not establish a quality gain. Synthetic projection probes are opt-in.

Run the same check locally after installing the benchmark extras.

```sh
python -c 'from benchmarks.pretrained import evaluate_checkpoint; print(evaluate_checkpoint())'
```

### Generation and GPU profiling

From a checkout with the benchmark extras installed, run a short comparison or the full six-length sweep.

```sh
python -m benchmarks.crossover --lengths 128 512 2048 --tokens 8 --examples 4 --trace
python -m benchmarks.crossover --model HuggingFaceTB/SmolLM2-1.7B --format int8 --max-bank-mb 4096
```

The Colab controls are `generation_sweep`, `generation_examples` and `capture_trace`. The extended sweep uses 128, 512, 2,048, 8,192, 32,768 and 131,072 document tokens. Each example embeds one workplace record in repetitive filler. This measures scaling on a controlled retrieval task. Use the separate paired study for broader accuracy comparisons.

- Compare a fresh prompt, a reusable dense KV prefix and an external bank. All three generate a fixed number of greedy tokens including the first prediction. Only the first token is scored. Warm first-token latency excludes document setup, compilation and tokenization. Decode throughput excludes the first token. The JSON includes generated text, synchronized setup costs, logical cache sizes and costs amortized over 1, 10 and 100 queries. A null sustained break-even means repeated use does not eventually win under the measured timings.
- Dense methods skip requests beyond the checkpoint context limit. Longer external documents use independently encoded 1,024-token chunks with global slot positions. This loses cross-chunk context and can extrapolate rotary positions. Results at those lengths establish neither dense equivalence nor a speedup. The bank budget excludes weights, caches and compiler scratch. Start small on shared runtimes.
- The benchmark decoder packs QKV and gate/up projections and uses compiled scans across layers and generated tokens. Search and attention share an XLA program. The compiler decides kernel boundaries. Long causal prefills use tiled online softmax with grouped KV heads. This draws on [NVIDIA's tiled attention discussion](https://developer.nvidia.com/blog/tuning-flash-attention-for-peak-performance-in-nvidia-cuda-tile/). Device scheduling stays with XLA. The code does not request CUDA Graph capture or [CANN double buffering](https://www.hiascend.com/en-sg/document/detail/en/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_10010.html).
- The optional warmed 128-token trace runs separately from timing. Inspect `artifacts/traces/` or the Colab ZIP locally with Perfetto. Traces can contain machine details and paths. Only GPU timeline events set `gpu_trace_verified`. Event durations can overlap. Compiler fusion counts alone say nothing about elapsed GPU time.
- Qwen2.5-3B-Instruct and 7B-Instruct are experimental raw continuation options with biased QKV projections. The runner does not apply chat templates. Weights must fit on one device with headroom for loading and inference.

### Source reliability

```python
sources = [
    eg.Source(10, 0.95, claim="handover", value="Monday"),
    eg.Source(11, 0.60, claim="handover", value="Tuesday"),
]
trusted = eg.apply_trust(bank.layer(0), sources, minimum=0.5, margin=0.1)
```

Use matching document IDs at append time and pass the returned view to attention. Unknown, revoked and zero-weight documents are excluded before top-k. For each supplied claim, competing values require a winner by more than the margin. Ties abstain. Positive weights scale external attention mass. The caller supplies the claims and reliability scores. Rebuild the view after updates and keep access controls separate.

### Retrieval lab

Open [the retrieval notebook](notebooks/retrieval_lab.ipynb) for a configurable Plotly experiment or run the following from a checkout with benchmark extras. Pick a new output folder per run.

```python
from benchmarks.experiments import Grid, run_grid
from benchmarks.hardware_profiler import available_devices

grid = Grid(
    lengths=(128, 512, 2048),
    hops=(1, 2),
    keys=("int8", "fp4"),
    examples=4,
    repeats=3,
    tokens=8,
)
devices = available_devices()
print(grid.trials() * len(devices))
rows = run_grid(grid, devices, "artifacts/benchmarks/routes-01")
```

A seeded dispatch corpus links order IDs to routes and routes to cities. Each record occupies 32 tokens including newline padding. Change evidence depth, hop count and corpus length independently. Direct questions identify a route. Two-hop questions identify an order. BM25 retrieves lexical matches. The graph baseline expands matches over shared route IDs. It has explicit domain structure and does not implement Microsoft's GraphRAG pipeline. Graph plus external memory restricts the bank to retrieved blocks. Dense prompting, cached prefixes and unfiltered external memory see all records. This is a controlled test of lookup and generation, with no embedding model or learned entity extraction.

- For corpus scaling use 128, 512, 2048, 8192, 32768 and 131072. To study native attention separately, increase the dense prefill limit within model and device constraints. Independently encoded chunks lose cross-chunk interactions. The default 1024-token chunk size applies to external memory in the lab. Record lengths must divide into whole chunks above that size.
- Compare BF16 and INT8 projection storage using `weights`. INT8 stores a float scale per output row and expands the current layer to BF16 for computation. Embeddings, output head, biases and norms retain checkpoint precision. No native INT8 speedup is assumed. The CPU memory check conservatively uses source checkpoint size. For memory keys use `keys` and for values use `values`. Set `candidates=(None,16)` to compare direct retrieval and BF16 reranking. Reranking retains the original keys and increases resident bytes.
- Experimental `shards=2` partitions projection rows across two matching local devices and replicates embeddings and norms. XLA chooses communication and activation layouts. The default uses one device. Logical model and bank sizes exclude replication, index RAM, allocator overhead and scratch.
- Timing uses warmed, synchronized model calls. Search includes host record selection and transfer of selected tokens. The hybrid pays for building a query-specific bank on each request. The chart amortizes index construction and reusable prefix or bank preparation over a configurable number of uses. This is a cost estimate. Corpus synthesis, tokenization, model loading, compilation and diagnostics are excluded. Decode rate excludes the first prediction. Accuracy checks the first city token only. Inspect evidence coverage separately.
- Each trial writes one JSON line before the next trial begins. The completed ZIP contains settings, raw rows, an offline Plotly chart when there are successful trials and paired diagnostics. Hardware comparisons match the checkpoint revision and task, report top-token changes and average per-head Jaccard overlap for each memory layer's final query. Empty diagnostics mean no comparison was possible. Cloud kernel resets may lose local files. Download completed runs before switching runtimes.

### Automatic Qwen 3B experiments

Open [Qwen retrieval](notebooks/qwen_retrieval.ipynb) on a fresh Colab runtime and choose **Run all**. From a checkout with benchmark extras, use `python -m benchmarks.presets`. The runner selects one accelerator when available and otherwise uses CPU. It downloads Qwen2.5-3B-Instruct once, runs BF16 projection weights first, then reloads with INT8 projections for Compression.

| Sweep | Corpus tokens | Projection weights | Memory keys | k | Rerank | Examples per setting | Tokens generated |
|---|---|---|---|---|---|---|---|
| Quality | 512, 2048 | BF16 | BF16, INT8, FP4 | 4 | off, 16 | 40 | 4 |
| Scaling | 2048, 8192, 32768, 131072 | BF16 | INT8 | 4 | off | 4 | 16 |
| Compression | 2048 | BF16, INT8 | INT8, FP4 | 4, 8 | off, 16 | 8 | 8 |

[Hybrid retrieval](benchmarks/hybrid.py) combines BM25 (65% weight after normalizing by the maximum) with cosine similarity of mean checkpoint token embeddings (35%). It follows explicit route IDs from the highest-ranked record and selects two records. The control appends them as text. Engrax stores independent 32-token pre-RoPE KV blocks for all records in temporary memory-mapped files, then gathers only the selected blocks into a compact 64-slot timeline. The same stored keys support multiple top-k and rerank settings. Independent blocks lack the cross-record conditioning of a dense prefix. The vector lookup scans the corpus. This is a synthetic graph-assisted retrieval study, with no LLM graph extraction or vector database.

The 131072-token corpus needs approximately 4 GB of temporary disk plus model files. It does not expand the model's native attention window. Each batch of up to eight questions uses a seeded corpus, with matching orders across lengths. The report includes the text control once per weight and corpus setting. It measures evidence coverage, exact first-city-token accuracy, target probability, generated text, batch first-token latency, aggregate decode throughput and per-example request cost. Setup includes first-use compilation and is separate from online timing. Logical KV storage omits rerank originals for direct retrieval even when both modes share a backing store. Results stream to JSONL and the final ZIP contains summaries and interactive Plotly reports. The Colab output folder is under `/content/engrax-results/`.
