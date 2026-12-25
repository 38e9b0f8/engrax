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
                name=f"{run['device']} · {run['key_format'].upper()}",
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
