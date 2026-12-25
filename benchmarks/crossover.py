"""Real checkpoint prefill, prefix reuse and greedy generation crossover study."""

import argparse
import json
import statistics
import time
from pathlib import Path

import jax
import jax.numpy as jnp

from benchmarks import compiled
from benchmarks.cases import workplace_cases
from benchmarks.decoder import MODELS, load_model
from benchmarks.outputs import output_path
from benchmarks.pretrained import start_layer
from benchmarks.profiling import executable_info, trace_summary

LENGTHS = (128, 512, 2048, 8192, 32768, 131072)


def measure(fn, repeats):
    """Warm once then return a synchronized median and the last result."""
    jax.block_until_ready(fn())
    samples = []
    result = None
    for _ in range(repeats):
        del result
        start = time.perf_counter()
        result = jax.block_until_ready(fn())
        samples.append(1000 * (time.perf_counter() - start))
    return statistics.median(samples), result


def inputs(model, length, example):
    """Insert the same evidence at the same relative document depth for each strategy."""
    record = model.encode(example.document + "\n")
    if length < len(record):
        raise ValueError("Document length shorter than the test record")
    filler = model.encode(
        "The office will reopen at nine. The monthly review covered invoices, staff schedules and pending maintenance.\n"
    )
    words = (filler * (length // len(filler) + 1))[: length - len(record)]
    mid = len(words) // 2
    # Keep evidence together when the midpoint is a chunk boundary.
    if length > model.max_context and mid % 1024 + len(record) > 1024:
        mid = (mid // 1024 + 1) * 1024
    doc = jnp.array([words[:mid] + record + words[mid:]], jnp.int32)
    prompt = jnp.array([model.encode(example.prompt)], jnp.int32)
    target = model.encode(example.target)
    if len(target) != 1:
        raise ValueError("Expected a single target token")
    return doc, prompt, target[0]


def timing_row(
    model,
    method,
    doc,
    prompt,
    target,
    steps,
    repeats,
    fmt,
    first,
    options,
    gate,
    threshold,
    *,
    value_format="bf16",
    diagnostics=False,
    chunk_size=None,
):
    """Time model operations only. Document tokenization and compilation are excluded."""
    n = doc.shape[1]
    setup = 0.0
    resident = None
    banks = None
    start = prompt.shape[1]
    kwargs = {"options": options, "gate": gate, "threshold": threshold}
    chunk = chunk_size or 1024
    chunked = method == "external" and (
        n > model.max_context or (chunk_size is not None and n > chunk)
    )
    if method == "prompt":
        ids = jnp.concatenate((doc, prompt), 1)
        start = ids.shape[1]
        jax.block_until_ready(ids)

        def begin():
            return model.begin(ids, steps)
    elif method == "cached_prefix":
        setup, resident = measure(
            lambda: model.begin(doc, steps + prompt.shape[1])[1], repeats
        )
        start += n

        def begin():
            return compiled.append_prompt(
                model.blocks, model.params, resident, prompt, n
            )
    elif method == "external":
        if not chunked:
            batch = doc, jnp.array([n])

            def prepare():
                return model.prepare(
                    batch, first, fmt, options.candidate_k, value_format
                )
        else:
            if n % chunk or chunk > model.max_context:
                raise ValueError(
                    "Document must divide into whole chunks within the context limit"
                )

            def prepare():
                return compiled.long_bank(
                    model.blocks,
                    chunk,
                    first,
                    fmt,
                    model.weights,
                    model.embedding,
                    doc,
                    candidate_k=options.candidate_k,
                    value_format=value_format,
                )

        setup, banks = measure(prepare, repeats)
        resident = banks

        def begin():
            return model.begin(prompt, steps, banks, **kwargs)
    else:
        raise ValueError(method)
    ttft, (token, cache, logits) = measure(begin, repeats)
    if logits.devices() != set(model.devices):
        raise RuntimeError("Unexpected output device")
    tail, continuation = measure(
        lambda: model.continue_tokens(token, cache, start, steps, banks, **kwargs),
        repeats,
    )
    ids = [int(token[0]), *continuation[0].tolist()]
    top = jax.lax.top_k(logits[0], 2)[0]
    extra = {"prediction": int(token[0]), "logit_margin": float(top[0] - top[1])}
    if diagnostics and banks is not None:
        _, hits = model.forward(
            (prompt, jnp.array([prompt.shape[1]])),
            banks,
            gate=gate,
            threshold=threshold,
            top_k=options.top_k,
            candidate_k=options.candidate_k,
        )
        extra["layer_topk"] = hits[0].tolist()
        extra["first_layer"] = first
    return {
        **extra,
        "method": method,
        "slots": n,
        "chunked": chunked,
        "build_ms": setup,
        "ttft_ms": ttft,
        "cold_ttft_ms": setup + ttft,
        "decode_ms": tail,
        "tokens_per_second": 1000 * steps / tail,
        "request_ms": ttft + tail,
        "resident_MB": sum(x.nbytes for x in jax.tree.leaves(resident)) / 1e6,
        "generation_cache_MB": sum(x.nbytes for x in jax.tree.leaves(cache)) / 1e6,
        "target_probability": float(jax.nn.softmax(logits[0])[target]),
        "correct": ids[0] == target,
        "text": model.tokenizer.decode(ids),
        "output_device": ", ".join(map(str, model.devices)),
    }


def run_crossover(
    model,
    lengths=LENGTHS,
    *,
    tokens=8,
    repeats=3,
    examples=1,
    fmt="int8",
    scope="all",
    gate=1.0,
    threshold=-2.0,
    top_k=4,
    trace_dir=None,
    max_bank_mb=4096,
):
    """Measure matching inputs and report unsupported comparisons explicitly."""
    if min(repeats, examples, top_k) < 1 or tokens < 2:
        raise ValueError(
            "positive repeats/examples/k and at least two generated tokens required"
        )
    first = start_layer(model, scope)
    report = {
        "revision": model.revision,
        "device": jax.device_put(0).device.device_kind,
        "tokens": tokens,
        "repeats": repeats,
        "examples": examples,
        "scope": scope,
        "format": fmt,
        "gate": gate,
        "threshold": threshold,
        "top_k": top_k,
        "context_limit": model.max_context,
        "rows": [],
        "skipped": [],
    }
    for n in lengths:
        if n < top_k:
            raise ValueError("top_k exceeds document length")
        # This guards resident bank storage only. XLA scratch allocation is separate.
        per_key = {
            "int8": model.width + 4,
            "bf16": 2 * model.width + 4,
            "fp4": model.width // 2 + 2 * ((model.width + 31) // 32) + 2,
        }[fmt]
        estimate = (
            n
            * (len(model.layers) - first)
            * (model.kv * (per_key + 2 * model.width) + 9)
            / 1e6
        )
        for i, case in enumerate(workplace_cases(examples)):
            doc, prompt, target = inputs(model, n, case)
            jax.block_until_ready((doc, prompt))
            methods = ["prompt", "cached_prefix", "external"]
            if n + prompt.shape[1] + tokens - 1 > model.max_context:
                report["skipped"].append(
                    {
                        "slots": n,
                        "example": i,
                        "methods": methods[:2],
                        "reason": "checkpoint context limit including query and decode",
                    }
                )
                methods = ["external"]
            if estimate > max_bank_mb:
                methods.remove("external")
                report["skipped"].append(
                    {
                        "slots": n,
                        "example": i,
                        "methods": ["external"],
                        "reason": f"estimated bank {estimate:.0f} MB exceeds {max_bank_mb} MB budget",
                    }
                )
            for method in methods:
                with jax.profiler.TraceAnnotation(method, slots=n):
                    row = timing_row(
                        model,
                        method,
                        doc,
                        prompt,
                        target,
                        tokens - 1,
                        repeats,
                        fmt,
                        first,
                        compiled.Options(top_k),
                        gate,
                        threshold,
                    )
                row.update(example=i, target=case.target)
                report["rows"].append(row)
                print(
                    n,
                    method,
                    round(row["ttft_ms"], 2),
                    "ms TTFT",
                    round(row["tokens_per_second"], 2),
                    "tok/s",
                    "correct",
                    row["correct"],
                    "setup ms",
                    round(row["build_ms"], 2),
                    flush=True,
                )
    report["summary"] = summarize(report["rows"])
    report["crossover"] = break_even(report["summary"])
    if trace_dir is not None:
        report["trace"] = trace_decoder(
            model, Path(trace_dir), fmt, first, gate, threshold, top_k
        )
    return report


def summarize(rows):
    """Amortize setup cost over reuses of an equal-length document."""
    result = []
    for n, method in sorted({(r["slots"], r["method"]) for r in rows}):
        matching = [r for r in rows if r["slots"] == n and r["method"] == method]
        item = {"slots": n, "method": method}
        for field in (
            "build_ms",
            "ttft_ms",
            "tokens_per_second",
            "request_ms",
            "correct",
            "target_probability",
        ):
            item[field] = statistics.mean(r[field] for r in matching)
        item["amortized_ms"] = {
            str(q): item["request_ms"] + item["build_ms"] / q for q in (1, 10, 100)
        }
        result.append(item)
    return result


def break_even(summary):
    """First reuse count for which external setup plus requests beats a baseline."""
    import math

    rows = {(r["slots"], r["method"]): r for r in summary}
    result = []
    for (n, method), baseline in rows.items():
        if method == "external" or (n, "external") not in rows:
            continue
        other = rows[n, "external"]
        savings = baseline["request_ms"] - other["request_ms"]
        difference = other["build_ms"] - baseline["build_ms"]
        result.append(
            {
                "slots": n,
                "baseline": method,
                "external_saves_ms_per_request": savings,
                "sustained_break_even_queries": max(
                    1, math.floor(difference / savings) + 1
                )
                if savings > 0
                else (1 if savings == 0 and difference < 0 else None),
            }
        )
    return result


def trace_decoder(model, path, fmt, first, gate, threshold, k):
    """Capture warm device work, including the cached autoregressive loop."""
    doc, prompt, _ = inputs(model, 128, workplace_cases(1)[0])
    opts = compiled.Options(k)

    dense = jnp.concatenate((doc, prompt), 1)

    def run():
        with jax.profiler.TraceAnnotation("dense_prefill"):
            token, cache, _ = jax.block_until_ready(model.begin(dense, 4))
        with jax.profiler.TraceAnnotation("dense_decode"):
            jax.block_until_ready(
                model.continue_tokens(token, cache, dense.shape[1], 4)
            )
        with jax.profiler.TraceAnnotation("build_bank"):
            bank = jax.block_until_ready(
                model.prepare((doc, jnp.array([128])), first, fmt)
            )
        with jax.profiler.TraceAnnotation("external_prefill"):
            token, cache, _ = jax.block_until_ready(
                model.begin(
                    prompt, 4, bank, options=opts, gate=gate, threshold=threshold
                )
            )
        with jax.profiler.TraceAnnotation("external_decode"):
            jax.block_until_ready(
                model.continue_tokens(
                    token,
                    cache,
                    prompt.shape[1],
                    4,
                    bank,
                    options=opts,
                    gate=gate,
                    threshold=threshold,
                )
            )

    bank = model.prepare((doc, jnp.array([128])), first, fmt)
    info = executable_info(model, bank, prompt, opts, gate, threshold)
    run()
    path.mkdir(parents=True, exist_ok=True)
    with jax.profiler.trace(str(path), create_perfetto_trace=True):
        run()
    return {"compiled_external_prefill": info, **trace_summary(path)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, default=MODELS[0])
    p.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--examples", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--max-bank-mb", type=float, default=4096)
    p.add_argument("--format", choices=["int8", "bf16", "fp4"], default="int8")
    args = p.parse_args()
    result = run_crossover(
        load_model(args.model),
        args.lengths,
        tokens=args.tokens,
        repeats=args.repeats,
        examples=args.examples,
        fmt=args.format,
        max_bank_mb=args.max_bank_mb,
        trace_dir="artifacts/traces" if args.trace else None,
    )
    result["model"] = args.model
    path = output_path(
        "benchmarks", f"crossover_{args.model.split('/')[-1]}_{args.format}.json"
    )
    path.write_text(json.dumps(result, indent=2))
    print(path)
