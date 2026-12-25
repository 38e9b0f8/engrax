"""Three fixed retrieval experiments, runnable from Colab or a local checkout."""

import gc
import json
import random
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.compiled import Options
from benchmarks.decoder import MODELS, load_model
from benchmarks.hardware_profiler import available_devices
from benchmarks.hybrid import BlockStore, HybridIndex
from benchmarks.preset_report import export

QWEN = MODELS[3]


@dataclass(frozen=True)
class Sweep:
    name: str
    lengths: tuple
    weights: tuple
    keys: tuple
    top_k: tuple
    candidates: tuple
    examples: int
    tokens: int


SWEEPS = (
    Sweep(
        "quality",
        (512, 2048),
        ("bf16",),
        ("bf16", "int8", "fp4"),
        (4,),
        (None, 16),
        40,
        4,
    ),
    Sweep(
        "scaling",
        (2048, 8192, 32768, 131072),
        ("bf16",),
        ("int8",),
        (4,),
        (None,),
        4,
        16,
    ),
    Sweep(
        "compression",
        (2048,),
        ("bf16", "int8"),
        ("int8", "fp4"),
        (4, 8),
        (None, 16),
        8,
        8,
    ),
)


def dataset(model, length, offset, count):
    """Eight linked pairs per 512 tokens. Append distractors as length grows."""
    cities = [
        "Paris",
        "London",
        "Rome",
        "Berlin",
        "Boston",
        "Chicago",
        "Dallas",
        "Denver",
        "Seattle",
        "Austin",
        "Portland",
        "Miami",
        "Tokyo",
        "Madrid",
    ]
    rng = random.Random(42 + offset)
    orders = rng.sample(range(10000, 50000), 4096)
    routes = rng.sample(range(50000, 99999), 4096)
    records = []
    questions = []
    for i in range(length // 64):
        city = rng.choice(cities)
        link = f"Order O{orders[i]} goes via route R{routes[i]}.\n"
        answer = f"Route R{routes[i]} delivers to {city}.\n"
        records.extend((link, answer))
        if i < count:
            questions.append(
                (
                    f"The final destination of order O{orders[i]} is",
                    " " + city,
                    link,
                    answer,
                )
            )
    rng.shuffle(records)
    lookup = {r: i for i, r in enumerate(records)}
    pad = model.encode("\n")
    blocks = []
    for r in records:
        ids = model.encode(r)
        if len(ids) > 32 or len(pad) != 1:
            raise ValueError(
                "Expected a single newline token and records up to 32 tokens"
            )
        blocks.append(ids + pad * (32 - len(ids)))
    questions = [(q, t, [lookup[a], lookup[b]]) for q, t, a, b in questions]
    return records, blocks, questions


def timed(fn):
    start = perf_counter()
    result = jax.block_until_ready(fn())
    return (perf_counter() - start) * 1000, result


def infer(model, ids, bank, options, tokens, warm):
    steps = tokens - 1

    def begin():
        return model.begin(ids, steps, bank, options=options)

    def finish(first, cache):
        return model.continue_tokens(
            first, cache, ids.shape[1], steps, bank, options=options
        )

    # Warm each shape once per sweep, outside measured latency.
    shape = (ids.shape, options, None if bank is None else bank.keys_int8.dtype)
    if shape not in warm:
        first, cache, _ = begin()
        jax.block_until_ready(finish(first, cache))
        del first, cache
        warm.add(shape)
    ttft, (first, cache, logits) = timed(begin)
    decode, tail = timed(lambda: finish(first, cache))
    if logits.devices() != set(model.devices) or tail.devices() != set(model.devices):
        raise RuntimeError("Decoder returned results on unexpected devices")
    output = np.concatenate((np.asarray(first)[:, None], np.asarray(tail)), axis=1)
    return ttft, decode, output, logits


def run_batch(model, spec, length, offset, count, warm, emit):
    records, blocks, questions = dataset(model, length, offset, count)
    prompts = [model.encode(q) for q, _, _ in questions]
    targets = [model.encode(t) for _, t, _ in questions]
    if any(
        len(t) != 1 or model.encode(q + answer) != p + t
        for (q, answer, _), p, t in zip(questions, prompts, targets, strict=True)
    ):
        raise ValueError("Expected a single continuation token")
    width = max(map(len, prompts))
    ids = jnp.array(
        [model.encode("\n") * (width - len(p)) + p for p in prompts], jnp.int32
    )
    start = perf_counter()
    index = HybridIndex(model, records, blocks)
    index_ms = (perf_counter() - start) * 1000

    def retrieve():
        return [
            index.search(q, p) for (q, _, _), p in zip(questions, prompts, strict=True)
        ]

    # Exclude one-off compilation of ranking and transfers.
    retrieve()
    lookup_ms, selected = timed(retrieve)

    def score(method, source, bank, opts, key, build_ms, store_bytes, gather_ms):
        prefill, decode, out, logits = infer(
            model, source, bank, opts, spec.tokens, warm
        )
        probs = jax.nn.softmax(logits)[
            jnp.arange(count), jnp.array(targets).ravel()
        ].tolist()
        if not np.isfinite(probs).all():
            raise ValueError("Nonfinite target probability")
        emit(
            {
                "method": method,
                "key": key,
                "top_k": opts.top_k if bank is not None else None,
                "rerank": opts.candidate_k or 0,
                "slots": length,
                "offset": offset,
                "count": count,
                "index_ms": index_ms,
                "kv_build_ms": build_ms,
                "store_MB": store_bytes / 1e6,
                "lookup_ms": lookup_ms,
                "gather_ms": gather_ms,
                "prefill_ms": prefill,
                "batch_ttft_ms": lookup_ms + gather_ms + prefill,
                "decode_ms": decode,
                "tokens_per_second": 1000 * count * (spec.tokens - 1) / decode,
                "ms_per_example": (lookup_ms + gather_ms + prefill + decode) / count,
                "predictions": [
                    {
                        "query": q,
                        "target": target,
                        "selected": selected[i],
                        "evidence": evidence,
                        "found": set(evidence).issubset(selected[i]),
                        "correct": int(out[i, 0]) == targets[i][0],
                        "probability": probs[i],
                        "text": model.tokenizer.decode(out[i].tolist()),
                    }
                    for i, (q, target, evidence) in enumerate(questions)
                ],
            }
        )

    def text_input():
        # Keep the same real evidence as the KV path, with any padding before the records.
        raw = [
            [tok for i in pair for tok in blocks[i][: index.lengths[i]]]
            for pair in selected
        ]
        width = max(map(len, raw))
        docs = jnp.array(
            [model.encode("\n") * (width - len(tokens)) + tokens for tokens in raw],
            jnp.int32,
        )
        return jnp.concatenate((docs, ids), axis=1)

    jax.block_until_ready(text_input())
    gather, full = timed(text_input)
    score("hybrid_text", full, None, Options(), None, 0.0, 0, gather)
    for key in spec.keys:
        with tempfile.TemporaryDirectory(prefix="engrax-kv-") as directory:
            start = perf_counter()
            store = BlockStore(
                model,
                blocks,
                key,
                directory,
                retain=any(spec.candidates),
                lengths=index.lengths,
            )
            build_ms = (perf_counter() - start) * 1000
            jax.block_until_ready(store.select(selected))
            for candidate, k in product(spec.candidates, spec.top_k):
                gather, bank = timed(
                    lambda rerank=bool(candidate), cache=store: cache.select(
                        selected, rerank
                    )
                )
                size = store.size
                if not candidate and store.data.originals is not None:
                    size -= store.data.originals.nbytes
                score(
                    "hybrid_kv",
                    ids,
                    bank,
                    Options(k, candidate),
                    key,
                    build_ms,
                    size,
                    gather,
                )
                del bank
            del store


def run_sweeps(folder, *, device=None, model_name=QWEN, sweeps=SWEEPS):
    """Load each weight format once and flush each result before the next variant."""
    if device is None:
        device = min(available_devices(), key=lambda d: d.platform == "cpu")
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=False)
    settings = {
        "model": model_name,
        "device": str(device),
        "kind": device.device_kind,
        "jax": jax.__version__,
        "sweeps": [asdict(s) for s in sweeps],
    }
    (root / "settings.json").write_text(json.dumps(settings, indent=2))
    rows = []
    with (
        (root / "results.jsonl").open("w", buffering=1) as log,
        jax.default_device(device),
    ):
        for weight in dict.fromkeys(w for s in sweeps for w in s.weights):
            print("Loading", model_name, weight, "on", device, flush=True)
            model = load_model(model_name, weight_format=weight)
            for spec in sweeps:
                if weight not in spec.weights:
                    continue
                warm = set()
                for length in spec.lengths:
                    for offset in range(0, spec.examples, 8):
                        meta = {
                            "sweep": spec.name,
                            "weights": weight,
                            "revision": model.revision,
                            "device": str(device),
                            "slots": length,
                            "offset": offset,
                            "tokens": spec.tokens,
                        }

                        def emit(data, info=meta):
                            row = {**info, **data}
                            log.write(json.dumps(row, allow_nan=False) + "\n")
                            rows.append(row)

                        print(
                            spec.name,
                            weight,
                            length,
                            offset + 1,
                            "of",
                            spec.examples,
                            flush=True,
                        )
                        try:
                            run_batch(
                                model,
                                spec,
                                length,
                                offset,
                                min(8, spec.examples - offset),
                                warm,
                                emit,
                            )
                        except Exception as exc:  # noqa: BLE001 - report a failed batch and continue
                            emit({"error": str(exc)})
                            print("Failed", exc, flush=True)
            del model
            jax.clear_caches()
            gc.collect()
    export(root, rows)
    return rows


if __name__ == "__main__":
    run_sweeps(
        Path("artifacts/benchmarks")
        / datetime.now(timezone.utc).strftime("qwen-%Y%m%d-%H%M%S")
    )
