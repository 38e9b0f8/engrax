"""Interactive chart for current and legacy profiler reports."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def latency_chart(data: dict) -> go.Figure:
    """Compare the two separately compiled calls on matching scales."""
    rows = data["rows"]
    capacities = sorted({r["capacity"] for r in rows})
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.07,
        subplot_titles=("Retrieval", "Full attention"),
    )
    colors = ["#047A77", "#6354CA", "#C44E19", "#2267B3"]
    for i, k in enumerate(sorted({r["k"] for r in rows})):
        series = sorted((r for r in rows if r["k"] == k), key=lambda r: r["capacity"])
        for col, field in enumerate(("retrieval_ms", "attention_ms"), 1):
            fig.add_trace(
                go.Scatter(
                    x=[r["capacity"] for r in series],
                    y=[r[field] for r in series],
                    name=f"k = {k}",
                    legendgroup=str(k),
                    showlegend=col == 1,
                    mode="lines+markers",
                    line={"width": 2.6, "color": colors[i % len(colors)]},
                    marker={
                        "size": 9,
                        "symbol": ["circle", "diamond", "square"][i % 3],
                    },
                    customdata=[r["bank_MB"] for r in series],
                    hovertemplate="%{x:,} slots · %{customdata:.1f} MB<br><b>%{y:.3f} ms</b><extra>%{fullData.name}</extra>",
                ),
                row=1,
                col=col,
            )
    fig.update_layout(
        template="plotly_white",
        height=510,
        margin={"t": 124, "b": 98, "l": 76, "r": 32},
        font={"family": "Arial, sans-serif", "color": "#23354C", "size": 13},
        title={
            "text": f"Decode latency · {data['key_format'].upper()}<br><sup>{data['device']}  /  JAX {data['jax']}  /  {data['repeats']} repeats</sup>",
            "x": 0.04,
            "y": 0.97,
        },
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.22},
        hovermode="x unified",
        updatemenus=[
            {
                "type": "buttons",
                "direction": "right",
                "x": 1,
                "y": 1.34,
                "buttons": [
                    {
                        "label": label,
                        "method": "relayout",
                        "args": [
                            {
                                "yaxis.type": axis,
                                "yaxis2.type": axis,
                                "yaxis.autorange": True,
                                "yaxis2.autorange": True,
                            }
                        ],
                    }
                    for label, axis in [("Log", "log"), ("Linear", "linear")]
                ],
            }
        ],
    )
    fig.update_xaxes(
        type="log",
        tickvals=capacities,
        ticktext=[f"{c:,}" for c in capacities],
        title="Memory slots",
        showgrid=False,
    )
    fig.update_yaxes(type="log", gridcolor="#E4EAF0")
    fig.update_yaxes(title="Median latency (ms)", row=1, col=1)
    return fig


def compare_runs(runs: list[dict], k: int = 32) -> go.Figure:
    """Overlay attention timings at a fixed retrieval count across sessions."""
    fig = go.Figure()
    for run in runs:
        rows = sorted(
            (r for r in run.get("rows", []) if r["k"] == k), key=lambda r: r["capacity"]
        )
        if rows:
            fig.add_scatter(
                name=f"{run['device']} · {run['key_format'].upper()}/{run.get('value_format', 'bf16').upper()}"
                + (" reranked" if run.get("rerank") else ""),
                x=[r["capacity"] for r in rows],
                y=[r["attention_ms"] for r in rows],
                mode="lines+markers",
                hovertemplate="%{y:.3f} ms",
            )
    fig.update_layout(
        template="plotly_white",
        hovermode="x unified",
        title=f"Full attention · k = {k}",
        legend_orientation="h",
        legend_y=-0.25,
    )
    fig.update_xaxes(
        title="Memory slots",
        type="log",
        tickvals=sorted({x for trace in fig.data for x in trace.x}),
        tickformat=",d",
    )
    fig.update_yaxes(title="Median latency (ms)", type="log")
    return fig


def quality_chart(result: dict) -> go.Figure:
    """Compare paired outcomes without mixing accuracy and latency scales."""
    study = result["evaluation"]
    rows = study["summary"]
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.06,
        subplot_titles=("Exact next token", "Mean target probability"),
    )
    colors = [
        "#6354CA"
        if key in ("in_prompt", "full_prefix")
        else "#047A77"
        if key in ("int8", "bf16", "fp4")
        else "#738398"
        for key in rows
    ]
    for col, field in enumerate(("exact_match", "target_probability"), 1):
        fig.add_bar(
            y=[k.replace("_", " ") for k in rows],
            x=[r[field] for r in rows.values()],
            texttemplate="%{x:.2%}",
            textposition="outside",
            cliponaxis=False,
            orientation="h",
            marker_color=colors,
            showlegend=False,
            hovertemplate="%{y} · %{x:.3%}<extra></extra>",
            row=1,
            col=col,
        )
    fig.update_xaxes(tickformat=".0%", rangemode="tozero")
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(
        template="plotly_white",
        height=475,
        margin={"t": 105, "l": 115, "r": 75, "b": 45},
        title=f"{result['model']} · {study['dataset']} · {study['count']} cases<br><sup>{result['output_device']} · {len(result['memory_layers'])} sparse layers · gate {result['gate']} · threshold {result.get('threshold', 0.25)}</sup>",
    )
    return fig


def crossover_chart(study: dict) -> go.Figure:
    """Overlay warm TTFT, steady-state generation and setup-amortized request cost."""
    fig = make_subplots(
        rows=1,
        cols=3,
        horizontal_spacing=0.10,
        subplot_titles=("Warm first token", "Decode throughput", "Request · 10 reuses"),
    )
    rows = study["summary"]
    for method, label, color in [
        ("prompt", "Prompt", "#6654C6"),
        ("cached_prefix", "Cached prefix", "#BD5218"),
        ("external", "External", "#007970"),
    ]:
        subset = [r for r in rows if r["method"] == method]
        if not subset:
            continue
        for col, key, unit in [
            (1, "ttft_ms", "ms"),
            (2, "tokens_per_second", "tok/s"),
            (3, "amortized_ms", "ms"),
        ]:
            fig.add_scatter(
                x=[r["slots"] for r in subset],
                y=[r[key]["10"] if col == 3 else r[key] for r in subset],
                name=label,
                mode="lines+markers",
                legendgroup=method,
                showlegend=col == 1,
                line={"color": color, "width": 2.5},
                marker={"size": 8},
                customdata=[r["correct"] for r in subset],
                hovertemplate="%{x:,} tokens<br>%{y:.2f} "
                + unit
                + "<br>First-token accuracy %{customdata:.1%}<extra>%{fullData.name}</extra>",
                row=1,
                col=col,
            )
            fig.update_yaxes(type="log", title=unit, row=1, col=col)
    fig.update_xaxes(
        type="log",
        title="Document tokens",
        tickvals=sorted({r["slots"] for r in rows}),
        tickformat="~s",
    )
    fig.update_layout(
        template="plotly_white",
        height=475,
        margin={"t": 110, "b": 105},
        legend={"orientation": "h", "y": -0.28},
        title=f"{study.get('model', 'Decoder')} · {study['device']}<br><sup>{study['tokens']} generated tokens · {study['examples']} examples per length · missing points exceed runtime limits</sup>",
    )
    return fig
