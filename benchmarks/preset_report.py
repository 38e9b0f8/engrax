"""Summaries and interactive plots for fixed retrieval experiments."""

import json
from collections import defaultdict
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        if "error" not in row:
            groups[
                tuple(
                    row[f]
                    for f in ("sweep", "slots", "weights", "key", "top_k", "rerank")
                )
            ].append(row)
    result = []
    for (sweep, n, w, key, k, rerank), batches in groups.items():
        preds = [p for b in batches for p in b["predictions"]]
        label = f"{w} weights · " + (
            f"{key} keys · k={k} · rerank={rerank}" if key else "text"
        )
        result.append(
            {
                "sweep": sweep,
                "corpus": n,
                "configuration": label,
                "examples": len(preds),
                "evidence": mean(p["found"] for p in preds),
                "accuracy": mean(p["correct"] for p in preds),
                "probability": mean(p["probability"] for p in preds),
                **{
                    f: mean(b[f] for b in batches)
                    for f in (
                        "batch_ttft_ms",
                        "ms_per_example",
                        "tokens_per_second",
                        "store_MB",
                        "index_ms",
                        "kv_build_ms",
                        "lookup_ms",
                        "gather_ms",
                    )
                },
            }
        )
    return result


def figure(summary, sweep):
    data = [r for r in summary if r["sweep"] == sweep]
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            "First-token accuracy",
            "Batch first token (ms)",
            "Aggregate decode (tokens/s)",
            "KV storage (MB)",
        ],
    )
    for i, label in enumerate(dict.fromkeys(r["configuration"] for r in data)):
        group = sorted(
            (r for r in data if r["configuration"] == label), key=lambda r: r["corpus"]
        )
        for j, metric in enumerate(
            ["accuracy", "batch_ttft_ms", "tokens_per_second", "store_MB"]
        ):
            kw = {
                "name": label,
                "legendgroup": label,
                "showlegend": j == 0,
                "marker_color": f"hsl({i * 137 % 360},65%,44%)",
                "y": [r[metric] for r in group],
                "customdata": [r["examples"] for r in group],
                "hovertemplate": "%{y:.3f} · n=%{customdata}<extra>%{fullData.name}</extra>",
            }
            if sweep == "compression":
                trace = go.Bar(x=["2,048 tokens"], **kw)
            else:
                trace = go.Scatter(
                    x=[r["corpus"] for r in group], mode="lines+markers", **kw
                )
            fig.add_trace(trace, row=j // 2 + 1, col=j % 2 + 1)
    if sweep != "compression":
        fig.update_xaxes(
            type="log",
            title="Corpus tokens",
            tickvals=sorted({r["corpus"] for r in data}),
            tickformat=",d",
        )
    fig.update_yaxes(range=[-0.05, 1.05], tickformat=".0%", row=1, col=1)
    fig.update_layout(
        title=sweep.title(),
        height=900,
        template="plotly_white",
        legend={"orientation": "h", "y": -0.14},
    )
    return fig


def export(root, rows):
    summary = summarize(rows)
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    for sweep in dict.fromkeys(r["sweep"] for r in summary):
        figure(summary, sweep).write_html(root / f"{sweep}.html")
    with ZipFile(root.with_suffix(".zip"), "w", ZIP_DEFLATED) as z:
        for path in root.iterdir():
            z.write(path, path.name)
