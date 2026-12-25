"""Factorial benchmark with per-trial durable results."""

import gc
import json
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import chain, product
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import jax
import jax.numpy as jnp
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from benchmarks.compiled import Options
from benchmarks.crossover import measure, timing_row
from benchmarks.decoder import MODELS, load_model
from benchmarks.pretrained import start_layer
from benchmarks.retrieval import Index, corpus

BASE = ("prompt", "cached_prefix", "bm25", "graph")
SPARSE = ("external", "graph_external")


@dataclass(frozen=True)
class Grid:
    models: tuple = (MODELS[0],)
    weights: tuple = ("bf16",)
    lengths: tuple = (128, 512)
    hops: tuple = (1, 2)
    depths: tuple = (0.5,)
    methods: tuple = BASE + SPARSE
    keys: tuple = ("int8",)
    values: tuple = ("bf16",)
    top_k: tuple = (4,)
    candidates: tuple = (None,)
    scopes: tuple = ("all",)
    gate: float = 1.0
    threshold: float = -2.0
    examples: int = 1
    repeats: int = 1
    tokens: int = 4
    seed: int = 42
    passages: int = 2
    block: int = 32
    chunk: int = 1024
    max_bank_mb: float = 2048
    dense_limit: int = 2048
    diagnostics: bool = True
    shards: int = 1

    def variants(self):
        for method in self.methods:
            if method in BASE:
                yield method, None, None, None, None, None
            elif method in SPARSE:
                for key, value, k, candidate, scope in product(
                    self.keys, self.values, self.top_k, self.candidates, self.scopes
                ):
                    if candidate is None or candidate >= k:
                        yield method, key, value, k, candidate, scope
            else:
                raise ValueError(f"Unknown method {method}")

    def trials(self):
        if (
            min(
                self.examples,
                self.repeats,
                self.passages,
                self.block,
                self.chunk,
                *self.top_k,
            )
            < 1
            or self.tokens < 2
        ):
            raise ValueError(
                "Require positive dimensions and at least two output tokens"
            )
        if any(n % (2 * self.block) or n < 4 * self.block for n in self.lengths):
            raise ValueError(
                "Lengths require at least four blocks and an even block count"
            )
        return (
            len(list(self.variants()))
            * self.examples
            * len(self.models)
            * len(self.weights)
            * len(self.lengths)
            * len(self.hops)
            * len(self.depths)
        )


def trial(model, grid, case, variant):
    method, key, value, k, candidate, scope = variant
    size = len(case.blocks) * grid.block
    token_ids = model.encode(case.target)
    query = model.encode(case.query)
    if (
        len(token_ids) != 1
        or model.encode(case.query + case.target) != query + token_ids
    ):
        raise ValueError("Target is not a single continuation token")
    sparse = method in SPARSE
    first = start_layer(model, scope) if sparse else 0
    lookup = build = 0.0
    selected = None
    indices = range(len(case.blocks))
    if method in ("graph", "bm25", "graph_external"):
        start = perf_counter()
        index = Index(case.records, graph=method != "bm25")
        build = 1000 * (perf_counter() - start)

        def retrieve():
            chosen = index.search(case.query, grid.passages)
            return chosen, jnp.array(
                [list(chain.from_iterable(case.blocks[i] for i in chosen))], jnp.int32
            )

        lookup, (selected, doc) = measure(retrieve, grid.repeats)
        indices = selected
    n = len(indices) * grid.block
    if not sparse and (
        n > grid.dense_limit or n + len(query) + grid.tokens - 1 > model.max_context
    ):
        raise ValueError("Dense prefill limit or native context exceeded")
    if sparse:
        if (candidate or k) > n:
            raise ValueError("Candidate count exceeds slots")
        width = model.width
        key_bytes = {
            "bf16": 2 * width + 4,
            "int8": width + 4,
            "fp4": width // 2 + 2 * ((width + 31) // 32) + 2,
        }[key]
        per_head = (
            key_bytes
            + (2 * width if candidate else 0)
            + (width + 2 if value == "int8" else 2 * width)
        )
        required = n * (len(model.layers) - first) * (model.kv * per_head + 9) / 1e6
        if required > grid.max_bank_mb:
            raise ValueError(f"Bank estimate {required:.1f} MB exceeds limit")
    if selected is None:
        doc = jnp.array([list(chain.from_iterable(case.blocks))], jnp.int32)
    prompt = jnp.array([query], jnp.int32)
    jax.block_until_ready((doc, prompt))
    mode = (
        "external"
        if sparse
        else "cached_prefix"
        if method == "cached_prefix"
        else "prompt"
    )
    result = timing_row(
        model,
        mode,
        doc,
        prompt,
        token_ids[0],
        grid.tokens - 1,
        grid.repeats,
        key,
        first,
        Options(k or 4, candidate),
        grid.gate,
        grid.threshold,
        value_format=value or "bf16",
        diagnostics=grid.diagnostics,
        chunk_size=grid.chunk,
    )
    # Hybrid banks depend on retrieval and therefore cannot be amortized across queries.
    setup = result["build_ms"]
    online = lookup + (setup if method == "graph_external" else 0.0)
    result["build_ms"] = build + (0 if method == "graph_external" else setup)
    result["request_ms"] += online
    result["ttft_ms"] += online
    result["cold_ttft_ms"] = result["build_ms"] + result["ttft_ms"]
    return dict(
        result,
        method=method,
        slots=size,
        selected_slots=n,
        lookup_ms=lookup,
        index_ms=build,
        prepare_ms=setup,
        selected=selected,
        evidence=sorted(case.evidence),
        all_evidence=case.evidence.issubset(indices) if selected is not None else None,
        target=case.target,
        query=case.query,
        seed=grid.seed,
        gate=grid.gate,
        threshold=grid.threshold,
        block=grid.block,
        chunk=grid.chunk,
        passages=grid.passages,
    )


def run_grid(grid, devices, folder):
    """Persist each result before continuing, including rejected configurations."""
    if not grid.trials():
        raise ValueError("Empty grid")
    if not devices:
        raise ValueError("No matching JAX device")
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=False)
    (root / "settings.json").write_text(json.dumps(asdict(grid), indent=2))
    rows = []
    with (root / "results.jsonl").open("w", buffering=1) as stream:

        def save(row):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            print(
                len(rows),
                row.get("method"),
                row.get("slots"),
                row.get("error", row.get("correct")),
                flush=True,
            )

        for device, name, weight in product(devices, grid.models, grid.weights):
            info = {
                "device": str(device),
                "kind": device.device_kind
                if grid.shards == 1
                else f"{grid.shards}x {device.device_kind}",
                "model": name,
                "weights": weight,
                "jax": jax.__version__,
            }
            print(info, flush=True)
            with jax.default_device(device):
                try:
                    model = load_model(name, weight_format=weight, shards=grid.shards)
                except Exception as exc:  # noqa: BLE001 - preserve independent trials
                    save(dict(info, error=str(exc)))
                    continue
                arrays = {id(x): x for x in jax.tree.leaves(model.params)}
                info.update(
                    revision=model.revision,
                    model_MB=sum(x.nbytes for x in arrays.values()) / 1e6,
                )
                del arrays
                for length, hops, depth, i in product(
                    grid.lengths, grid.hops, grid.depths, range(grid.examples)
                ):
                    common = dict(info, slots=length, hops=hops, depth=depth, example=i)
                    try:
                        case = corpus(
                            model, length, i, hops, depth, grid.block, grid.seed
                        )
                    except Exception as exc:  # noqa: BLE001 - preserve independent trials
                        save(dict(common, error=str(exc)))
                        continue
                    for variant in grid.variants():
                        meta = dict(
                            common,
                            **dict(
                                zip(
                                    (
                                        "method",
                                        "key",
                                        "value",
                                        "k",
                                        "candidate",
                                        "scope",
                                    ),
                                    variant,
                                    strict=True,
                                )
                            ),
                        )
                        try:
                            save({**meta, **trial(model, grid, case, variant)})
                        except Exception as exc:  # noqa: BLE001 - preserve independent trials
                            save(dict(meta, error=str(exc)))
                            if "RESOURCE_EXHAUSTED" in str(exc):
                                jax.clear_caches()
                                gc.collect()
                del model
                jax.clear_caches()
                gc.collect()
    good = [r for r in rows if "error" not in r]
    if good:
        (root / "device_comparison.json").write_text(
            json.dumps(compare_devices(good), indent=2)
        )
        chart(good).write_html(root / "comparison.html")
    with ZipFile(root.with_suffix(".zip"), "w", ZIP_DEFLATED) as archive:
        for path in root.iterdir():
            archive.write(path, path.name)
    return rows


def label(r):
    parts = [
        r["kind"],
        r["model"].split("/")[-1],
        r["weights"],
        f"{r['hops']} hop",
        f"depth {r['depth']}",
        r["method"],
    ]
    if r["key"]:
        parts.extend(
            [
                r["key"] + "/" + r["value"],
                r["scope"],
                f"k={r['k']}",
                f"rerank={r['candidate']}",
            ]
        )
    return " · ".join(parts)


def chart(rows, reuses=10):
    if reuses < 1:
        raise ValueError("Positive reuse count required")
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if "error" not in row:
            groups[label(row)][row["slots"]].append(row)
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            "First-token accuracy",
            "Warm first token (ms)",
            f"Request (ms) · {reuses} uses",
            "Decode tokens/s",
        ],
    )
    for i, (name, points) in enumerate(groups.items()):
        xs = sorted(points)
        for j, metric in enumerate(
            ["correct", "ttft_ms", "request_ms", "tokens_per_second"]
        ):
            ys = [
                statistics.mean(
                    r[metric] + (r["build_ms"] / reuses if j == 2 else 0)
                    for r in points[x]
                )
                for x in xs
            ]
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines+markers",
                    name=name,
                    legendgroup=name,
                    showlegend=j == 0,
                    line_color=f"hsl({i * 137 % 360},65%,42%)",
                    customdata=[len(points[x]) for x in xs],
                    hovertemplate="%{x} tokens · %{y:.3f} · n=%{customdata}",
                ),
                row=1 + j // 2,
                col=1 + j % 2,
            )
    fig.update_xaxes(type="log", title="Corpus tokens")
    fig.update_yaxes(tickformat=".0%", range=[-0.05, 1.05], row=1, col=1)
    fig.update_layout(
        template="plotly_white", height=880, legend={"orientation": "h", "y": -0.12}
    )
    return fig


def compare_devices(rows):
    """Match identical tasks across devices and locate the first changed top-k set."""
    pairs = defaultdict(dict)
    fields = (
        "revision",
        "model",
        "weights",
        "slots",
        "query",
        "target",
        "example",
        "seed",
        "hops",
        "depth",
        "method",
        "key",
        "value",
        "k",
        "candidate",
        "scope",
        "gate",
        "threshold",
        "block",
        "chunk",
        "passages",
    )
    for row in rows:
        if "error" not in row:
            pairs[tuple(row[f] for f in fields)][(row["device"], row["kind"])] = row
    results = []
    for group in pairs.values():
        if len(group) < 2:
            continue
        ordered = sorted(
            group.values(),
            key=lambda r: (not r["device"].startswith("cpu"), r["device"]),
        )
        a = ordered[0]
        for b in ordered[1:]:
            overlaps = []
            for left, right in zip(
                a.get("layer_topk", []), b.get("layer_topk", []), strict=False
            ):
                scores = []
                for x, y in zip(left, right, strict=True):
                    p, q = set(x) - {-1}, set(y) - {-1}
                    scores.append(len(p & q) / len(p | q) if p | q else 1.0)
                overlaps.append(statistics.mean(scores))
            results.append(
                {
                    **{f: a[f] for f in fields},
                    "reference": a["kind"],
                    "other": b["kind"],
                    "same_top1": a["prediction"] == b["prediction"],
                    "probability_delta": b["target_probability"]
                    - a["target_probability"],
                    "first_changed_layer": next(
                        (a["first_layer"] + i for i, x in enumerate(overlaps) if x < 1),
                        None,
                    ),
                    "layer_jaccard": overlaps,
                }
            )
    return results
