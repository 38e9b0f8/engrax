"""Run with python -m benchmarks.hardware_profiler."""

import argparse
import json
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import jax
from jax import random
from tabulate import tabulate

from benchmarks.outputs import output_path
from engrax import (
    append_memories,
    create_memory_bank,
    extended_gqa_attention,
    retrieve_topk,
)


def available_devices() -> list[jax.Device]:
    """One local representative per backend and hardware model."""
    devices = {}
    for backend in (None, "cpu", "gpu", "tpu"):
        try:
            local = jax.local_devices(backend=backend)
        except (RuntimeError, ValueError):
            continue
        for device in local:
            devices.setdefault((device.platform, device.device_kind), device)
    return list(devices.values())


def latency(fn, args: tuple, repeats: int, device: jax.Device) -> float:
    """Median synchronized dispatch time in milliseconds."""
    result = jax.block_until_ready(fn(*args))
    if any(x.devices() != {device} for x in jax.tree_util.tree_leaves(result)):
        raise RuntimeError(f"{fn.__name__} outputs were not on {device}")
    del result
    for _ in range(2):
        jax.block_until_ready(fn(*args))
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(fn(*args))
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


def profile(
    capacities: list[int],
    ks: list[int],
    repeats: int,
    export: bool,
    key_format: str = "int8",
    export_folder: str = "stablehlo",
) -> Path:
    device = jax.device_put(0).device
    name = device.device_kind
    if device.platform == "cpu":
        name += f" {platform.machine()}"
    if sys.platform == "darwin" and device.platform == "cpu":
        name = (
            subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                check=False,
                capture_output=True,
            ).stdout.strip()
            or name
        )
    elif device.platform == "cpu" and Path("/proc/cpuinfo").exists():
        match = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())
        if match:
            name = match.group(1)
    print(device.platform, name)
    suffix = "" if key_format == "int8" else "_" + key_format
    rows = []
    q = random.normal(random.key(1), (1, 8, 1, 128))
    local = random.normal(random.key(2), (1, 2, 128, 128))
    for capacity in capacities:
        x = random.normal(random.key(0), (1, 2, capacity, 128))
        layer = append_memories(
            create_memory_bank(1, 2, capacity, 128, key_format=key_format), x, x
        ).layer(0)
        jax.block_until_ready(layer)
        del x
        scan = (
            layer.keys_int8.nbytes + layer.key_scales.nbytes + layer.valid_mask.nbytes
        )
        for k in ks:
            args = (q, local, local, layer, k)
            search = latency(retrieve_topk, (q, layer, k), repeats, device)
            step = latency(extended_gqa_attention, args, repeats, device)
            if export:
                ir = extended_gqa_attention.lower(*args).compiler_ir(
                    dialect="stablehlo"
                )
                output_path(
                    export_folder, f"attention{suffix}_{capacity}_{k}.mlir"
                ).write_text(str(ir))
            peak = (device.memory_stats() or {}).get("peak_bytes_in_use")
            metric = "allocator"
            if device.platform == "cpu" and sys.platform in ("darwin", "linux"):
                import resource

                peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
                    1 if sys.platform == "darwin" else 1024
                )
                metric = "process RSS"
            rows.append(
                {
                    "peak_source": metric,
                    "capacity": capacity,
                    "k": k,
                    "retrieval_ms": search,
                    "attention_ms": step,
                    "peak_MB": peak / 1e6 if peak else None,
                    "bank_MB": (scan + layer.values.nbytes) / 1e6,
                    "effective_GBs": scan / search / 1e6,
                    "key_ratio": 2
                    * layer.values.size
                    / (scan - layer.valid_mask.nbytes),
                    "kv_ratio": 2 * layer.values.nbytes / (scan + layer.values.nbytes),
                }
            )
        del layer
    print(
        tabulate(
            rows, headers="keys", tablefmt="github", floatfmt=".3f", missingval="n/a"
        )
    )
    path = output_path(
        "benchmarks", "results_" + re.sub(r"\W+", "_", name) + suffix + ".json"
    )
    path.write_text(
        json.dumps(
            {
                "device": name,
                "device_id": device.id,
                "output_device": str(device),
                "verified_outputs": ["retrieve_topk", "extended_gqa_attention"],
                "local_devices": [
                    str(d) for d in jax.local_devices(backend=device.platform)
                ],
                "key_format": key_format,
                "platform": device.platform,
                "jax": jax.__version__,
                "repeats": repeats,
                "rows": rows,
            },
            indent=2,
        )
    )
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--capacities", nargs="+", type=int, default=[4096, 16384, 65536, 262144]
    )
    p.add_argument("--ks", nargs="+", type=int, default=[16, 32, 64])
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--export-stablehlo", action="store_true")
    p.add_argument("--format", choices=["int8", "fp4"], default="int8")
    a = p.parse_args()
    profile(a.capacities, a.ks, a.repeats, a.export_stablehlo, a.format)
