"""Collect independently timed backends into a portable Colab archive."""

import json
import os
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import jax

from benchmarks.charts import crossover_chart, latency_chart, quality_chart
from benchmarks.crossover import run_crossover, trace_decoder
from benchmarks.decoder import load_model
from benchmarks.distributed import check_shards
from benchmarks.hardware_profiler import profile
from benchmarks.model_matrix_eval import MODELS, evaluate
from benchmarks.pretrained import evaluate_checkpoint, start_layer
from engrax.bank import select_precision


def runtime_info() -> dict:
    """Only report the presence of TPU hints, never addresses or credentials."""
    info = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "jax": jax.__version__,
        "tpu_hints": [
            name
            for name in (
                "COLAB_TPU_ADDR",
                "TPU_NAME",
                "TPU_WORKER_ID",
                "TPU_ACCELERATOR_TYPE",
            )
            if os.environ.get(name)
        ],
    }
    for package in ("libtpu", "jaxlib"):
        try:
            info[package] = version(package)
        except PackageNotFoundError:
            info[package] = None
    for backend in ("cpu", "gpu", "tpu"):
        try:
            info[backend] = [
                f"{d} {d.device_kind}" for d in jax.local_devices(backend=backend)
            ]
        except (RuntimeError, ValueError) as error:
            info[backend] = f"unavailable ({type(error).__name__})"
    return info


def run_suite(
    devices: list[jax.Device],
    key_format: str,
    checkpoint: str,
    probes: bool = False,
    *,
    capacities=(4096, 16384, 65536, 262144),
    ks=(16, 32, 64),
    repeats=10,
    count=0,
    scope="last_quarter",
    gate=0.1,
    threshold=0.25,
    value_format="bf16",
    rerank=False,
    seed=42,
    dataset="controlled",
    runtime_label="",
    generation_lengths=(),
    generated_tokens=8,
    generation_examples=1,
    trace=False,
) -> tuple[Path, list[dict]]:
    """Continue onto the next backend if one stage fails."""
    out = Path("artifacts/colab")
    out.mkdir(exist_ok=True, parents=True)
    runtime = runtime_info()
    runtime["user_label"] = runtime_label
    bundle = out / (
        "engrax-"
        + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        + "-"
        + key_format
        + ".zip"
    )
    reports = []
    with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
        for device in devices:
            fmt = (
                select_precision(device.platform, 128)
                if key_format == "auto"
                else key_format
            )
            label = f"{device.platform}-{device.id}"
            print(f"Running {label} · {device.device_kind}")
            report = {
                "platform": device.platform,
                "device": device.device_kind,
                "errors": {},
                "runtime": runtime,
                "requested_format": key_format,
            }
            reports.append(report)
            with jax.default_device(device):
                folder = f"stablehlo/{label}"
                try:
                    path = profile(
                        list(capacities),
                        list(ks),
                        repeats,
                        True,
                        fmt,
                        folder,
                        value_format,
                        rerank,
                    )
                    report.update(json.loads(path.read_text()))
                    prefix = "attention" + ("" if fmt == "int8" else "_" + fmt)
                    if value_format != "bf16":
                        prefix += "_v" + value_format
                    if rerank:
                        prefix += "_rerank"
                    for row in report["rows"]:
                        name = f"{prefix}_{row['capacity']}_{row['k']}.mlir"
                        archive.write(
                            Path("artifacts") / folder / name, f"{label}/{name}"
                        )
                    archive.writestr(
                        f"{label}/latency.html", latency_chart(report).to_html()
                    )
                except Exception as exc:  # noqa: BLE001 - isolate independent backend stages
                    report["errors"]["profile"] = str(exc)
                    print("Profile failed", exc)
                try:
                    peers = [
                        d
                        for d in jax.local_devices(backend=device.platform)
                        if d.device_kind == device.device_kind
                    ]
                    report["sharding"] = check_shards(peers, fmt)
                except Exception as exc:  # noqa: BLE001 - retain single-device measurements
                    report["errors"]["sharding"] = str(exc)
                if probes:
                    try:
                        report["models"] = [
                            evaluate(name, Path("checkpoints"), 8, fmt)
                            for name in MODELS
                        ]
                    except Exception as exc:  # noqa: BLE001 - isolate independent backend stages
                        report["errors"]["probes"] = str(exc)
                        print("Projection probes failed", exc)
                if checkpoint != "skip":
                    try:
                        decoder = load_model(checkpoint)
                    except Exception as exc:  # noqa: BLE001 - preserve other runtime results
                        report["errors"]["pretrained"] = str(exc)
                        print("Checkpoint failed", exc)
                        archive.writestr(
                            f"{label}/summary.json", json.dumps(report, indent=2)
                        )
                        continue
                    try:
                        report["pretrained"] = evaluate_checkpoint(
                            checkpoint,
                            fmt,
                            decoder=decoder,
                            scope=scope,
                            gate=gate,
                            threshold=threshold,
                            count=count,
                            value_format=value_format,
                            candidate_k=16 if rerank else None,
                            seed=seed,
                            dataset=dataset,
                        )
                        print(
                            {
                                k: v
                                for k, v in report["pretrained"].items()
                                if k != "evaluation"
                            }
                        )
                        if count:
                            archive.writestr(
                                f"{label}/quality.html",
                                quality_chart(report["pretrained"]).to_html(),
                            )
                            print(report["pretrained"]["evaluation"]["summary"])
                    except Exception as exc:  # noqa: BLE001 - isolate independent backend stages
                        report["errors"]["pretrained"] = str(exc)
                        print("Checkpoint failed", exc)
                    if generation_lengths:
                        try:
                            study = run_crossover(
                                decoder,
                                generation_lengths,
                                tokens=generated_tokens,
                                examples=generation_examples,
                                fmt=fmt,
                                scope=scope,
                                gate=gate,
                                threshold=threshold,
                            )
                            study["model"] = checkpoint
                            report["generation"] = study
                            archive.writestr(
                                f"{label}/generation.html",
                                crossover_chart(study).to_html(),
                            )
                        except Exception as exc:  # noqa: BLE001 - keep other stages
                            report["errors"]["generation"] = str(exc)
                    if trace:
                        try:
                            directory = Path("artifacts/traces") / bundle.stem / label
                            report["trace"] = trace_decoder(
                                decoder,
                                directory,
                                fmt,
                                start_layer(decoder, scope),
                                gate,
                                threshold,
                                4,
                            )
                            for file in directory.rglob("perfetto_trace.json.gz"):
                                archive.write(file, f"{label}/perfetto_trace.json.gz")
                        except Exception as exc:  # noqa: BLE001 - optional accelerator profiler
                            report["errors"]["trace"] = str(exc)
                    del decoder
            archive.writestr(f"{label}/summary.json", json.dumps(report, indent=2))
        archive.writestr("summary.json", json.dumps({"runs": reports}, indent=2))
    return bundle, reports
