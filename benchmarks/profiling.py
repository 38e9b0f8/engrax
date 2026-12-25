"""Inspect XLA's optimized program and the actual accelerator trace separately."""

import gzip
import json
from collections import Counter
from pathlib import Path

import jax.numpy as jnp

from benchmarks import compiled


def executable_info(model, bank, prompt, options, gate, threshold):
    """Summarize compiler decisions without claiming a one-to-one kernel mapping."""
    batch = prompt, jnp.array([prompt.shape[1]])
    executable = compiled.prefill.lower(
        model.blocks, options, 4, model.params, batch, bank, gate, threshold
    ).compile()
    text = executable.as_text() or ""
    stats = executable.memory_analysis()
    return {
        "fusion_ops": text.count(" fusion("),
        "while_ops": text.count(" while("),
        "temp_bytes": getattr(stats, "temp_size_in_bytes", None),
        "output_bytes": getattr(stats, "output_size_in_bytes", None),
    }


def trace_summary(path: Path) -> dict:
    """Only count GPU timeline events when the trace contains actual GPU lanes."""
    files = list(path.rglob("perfetto_trace.json.gz"))
    if not files:
        return {"status": "no Perfetto file"}
    with gzip.open(max(files, key=lambda p: p.stat().st_mtime)) as f:
        events = json.load(f)["traceEvents"]
    processes = {
        e["pid"]: e["args"]["name"]
        for e in events
        if e.get("name") == "process_name" and "name" in e.get("args", {})
    }
    gpu = {
        p for p, n in processes.items() if "GPU" in n.upper() or "CUDA:" in n.upper()
    }
    spans = Counter()
    counts = Counter()
    stages = {}
    windows = {}
    intervals = []
    for e in events:
        if e.get("ph") != "X":
            continue
        name = e.get("name", "")
        if name in (
            "build_bank",
            "external_prefill",
            "external_decode",
            "dense_prefill",
            "dense_decode",
        ):
            stages[name] = e.get("dur", 0) / 1000
            if "ts" in e:
                windows[name] = (e["ts"], e["ts"] + e.get("dur", 0))
        if e.get("pid") in gpu and "dur" in e:
            spans[name] += e["dur"]
            counts[name] += 1
            if "ts" in e:
                intervals.append((e["ts"], e["ts"] + e["dur"]))
    # Union across streams, clipping events to the synchronized host annotations.
    # Timeline gaps can include work missing from the trace.
    coverage = {}
    intervals.sort()
    for name, (start, end) in windows.items():
        last = start
        busy = count = 0
        for left, right in intervals:
            if left >= end:
                break
            if right <= start:
                continue
            count += 1
            busy += max(0, min(right, end) - max(left, last))
            last = max(last, right)
        if count:
            coverage[name] = {"events": count, "covered_ms": busy / 1000}
    return {
        "processes": list(processes.values()),
        "stage_ms": stages,
        "gpu_stage_coverage": coverage,
        "gpu_trace_verified": bool(counts),
        "gpu_event_count": sum(counts.values()),
        "top_gpu_events": [
            {"name": name, "summed_us": us, "count": counts[name]}
            for name, us in spans.most_common(15)
        ],
    }
