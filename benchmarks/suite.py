"""Collect independently timed backends into a portable Colab archive."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import jax

from benchmarks.charts import latency_chart
from benchmarks.hardware_profiler import profile
from benchmarks.model_matrix_eval import MODELS, evaluate
from benchmarks.pretrained import evaluate_checkpoint


def run_suite(
    devices: list[jax.Device],
    key_format: str,
    checkpoint: str,
    probes: bool = False,
    *,
    capacities=(4096, 16384, 65536, 262144),
    ks=(16, 32, 64),
    repeats=10,
) -> tuple[Path, list[dict]]:
    """Continue onto the next backend if one stage fails."""
    out = Path("artifacts/colab")
    out.mkdir(exist_ok=True, parents=True)
    bundle = out / "engrax-report.zip"
    reports = []
    with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
        for device in devices:
            label = f"{device.platform}-{device.id}"
            print(f"Running {label} · {device.device_kind}")
            report = {
                "platform": device.platform,
                "device": device.device_kind,
                "errors": {},
            }
            reports.append(report)
            with jax.default_device(device):
                folder = f"stablehlo/{label}"
                try:
                    path = profile(
                        list(capacities), list(ks), repeats, True, key_format, folder
                    )
                    report.update(json.loads(path.read_text()))
                    prefix = "attention_fp4" if key_format == "fp4" else "attention"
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
                if checkpoint != "skip":
                    try:
                        report["pretrained"] = evaluate_checkpoint(
                            checkpoint, key_format
                        )
                        print(report["pretrained"])
                    except Exception as exc:  # noqa: BLE001 - isolate independent backend stages
                        report["errors"]["pretrained"] = str(exc)
                        print("Checkpoint failed", exc)
                if probes:
                    try:
                        report["models"] = [
                            evaluate(name, Path("checkpoints"), 8, key_format)
                            for name in MODELS
                        ]
                    except Exception as exc:  # noqa: BLE001 - isolate independent backend stages
                        report["errors"]["probes"] = str(exc)
                        print("Projection probes failed", exc)
            archive.writestr(f"{label}/summary.json", json.dumps(report, indent=2))
        archive.writestr("summary.json", json.dumps({"runs": reports}, indent=2))
    return bundle, reports
