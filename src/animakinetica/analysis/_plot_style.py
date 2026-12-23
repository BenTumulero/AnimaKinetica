"""Shared styling for the Plotly figures in :mod:`animakinetica.analysis`.

The module gives every compound one color in all figures, builds panel grids
with one legend per panel, keeps flat signals readable, and marks cultivation
phases and batch boundaries.

These are internal helpers and are not a stable public API.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

__version__ = "1.0.0"

INK = "#404040"
MUTED = "#8a8a8a"

# One color per compound. Compounds that share a panel (nutrients; inhibitors;
# gases) were checked to stay distinguishable with common color-vision
# deficiencies.
COLORS = {
    "cells": INK,
    "glucose": "#257de0",
    "glutamine": "#00b894",
    "amino_acids": "#7a8a00",
    "lactate": "#f47230",
    "ammonia": "#6aabf1",
    "oxygen": "#b8400e",
    "co2": "#b04fc4",
    "osmolality": "#00755e",
    "combined": INK,
    # Liquid streams
    "feed": "#257de0",
    "batch_medium": "#00755e",
    "base": "#f47230",
    "acid": "#b04fc4",
    "harvest": "#b8400e",
    "permeate": "#7a8a00",
    "volume": INK,
    "heat": "#b8400e",
    # Controller actions and other single-line panels
    "control": "#257de0",
}

BATCH_BOUNDARY_KEY = "Dotted lines mark the end of a batch"

_LEGEND_COLUMNS = 3
_MARGIN_TOP = 135
_MARGIN_BOTTOM = 55

_PHASE_STYLES = {
    "BATCH": ("Batch", "#8a8a8a"),
    "FEDBATCH": ("Fed-batch", "#257de0"),
    "PERFUSION": ("Perfusion", "#00b894"),
    "CONTINUOUS_PERFUSION": ("Continuous perfusion", "#00b894"),
    "CHEMOSTAT": ("Chemostat", "#b04fc4"),
}


def get_parameter_float(source: Any, path: str) -> Optional[float]:
    """Return a scalar simulation parameter, or ``None`` when unavailable.

    Parameters
    ----------
    source : CellCultureSimulation, SimulationData, or BatchData
        Result source. A ``BatchData`` instance carries no parameters.
    path : str
        Dotted parameter path, for example ``"reactor.pH_setpoint"``.
    """
    value = getattr(getattr(source, "data", source), "parameters", None)
    for name in path.split("."):
        value = getattr(value, name, None)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def get_phases(source: Any, batch: Any) -> List[Tuple[str, float, float]]:
    """Return ``(phase name, start, end)`` in batch time [h].

    Results saved before phases were stored on ``BatchData`` fall back to the
    per-phase durations in the simulated-window totals. That fallback is
    skipped when the durations do not describe one unambiguous sequence.
    """
    phases = getattr(batch, "phases", None)
    if phases:
        return [(str(n), float(a), float(b)) for n, a, b in phases]

    data = getattr(source, "data", source)
    if "startup" in str(getattr(data, "simulation_type", "")).lower():
        return []  # BATCH runs twice; the summed duration hides the order.
    totals = getattr(data, "simulated_window_totals_stats", None) or {}
    for record in totals.get("batch_phase_active_runtime_h") or []:
        if record.get("batch_number") != batch.batch_number:
            continue
        result, start = [], 0.0
        for name, duration in record.items():
            if name == "batch_number" or float(duration) <= 0:
                continue
            result.append((name, start, start + float(duration)))
            start += float(duration)
        return result
    return []


def has_trace(values: Any) -> bool:
    """Return whether a detailed trace was recorded.

    Unrecorded traces can be absent, empty, or filled with zeros.
    """
    return values is not None and np.size(values) > 0 and bool(np.any(values))


def panel_grid(titles: Sequence[str], cols: int = 3) -> go.Figure:
    """Create a grid with one panel per title and no empty axes.

    A single panel gets no heading, because the figure title already names it.
    """
    rows = int(np.ceil(len(titles) / cols))
    top = _MARGIN_TOP if len(titles) > 1 else 95
    specs = [
        [{} if r * cols + c < len(titles) else None for c in range(cols)]
        for r in range(rows)
    ]
    height = top - 35 + 340 * rows
    fig = make_subplots(
        rows=rows, cols=cols, specs=specs,
        horizontal_spacing=0.24 / cols,
        vertical_spacing=135 / (height - 190) if rows > 1 else 0,
    )
    fig.update_layout(
        height=height, width=420 * cols,
        margin=dict(l=60, r=20, t=top, b=_MARGIN_BOTTOM),
    )
    for i, title in enumerate(titles if len(titles) > 1 else ()):
        xaxis, yaxis = _axes(fig, i, cols)
        fig.add_annotation(
            text=f"<b>{title}</b>", x=xaxis.domain[0], y=yaxis.domain[1],
            xref="paper", yref="paper", xanchor="left", yanchor="bottom",
            yshift=40, showarrow=False, font=dict(size=13),
        )
    fig.update_xaxes(title_text="Time (h)")
    return fig


def _position(index: int, cols: int) -> Tuple[int, int]:
    return index // cols + 1, index % cols + 1


def _axes(fig: go.Figure, index: int, cols: int):
    subplot = fig.get_subplot(*_position(index, cols))
    return subplot.xaxis, subplot.yaxis


def add_panel(
    fig: go.Figure,
    index: int,
    cols: int,
    x: np.ndarray,
    series: Sequence[Tuple],
    y_title: str,
    y_range: Optional[Sequence[float]] = None,
    min_span: float = 0.0,
    zero_floor: bool = True,
    reference: Optional[Tuple[str, Optional[float]]] = None,
    fmt: str = ".3g",
    hide_zero: bool = False,
    x_title: Optional[str] = None,
) -> None:
    """Draw line series in one panel, with a legend above that panel.

    Parameters
    ----------
    fig : plotly.graph_objects.Figure
        Figure created by :func:`panel_grid`.
    index, cols : int
        Zero-based panel index and number of grid columns.
    x : numpy.ndarray
        Time [h].
    series : sequence of tuple
        ``(name, values, color)`` or ``(name, values, color, line options)``.
        Series without values are skipped.
    y_title : str
        Axis title with unit.
    y_range : sequence of float, optional
        Fixed axis range.
    min_span : float, default=0.0
        Smallest axis span in axis units. It stops Plotly from magnifying
        solver noise or drawing a flat signal on an arbitrary range.
    zero_floor : bool, default=True
        Start the axis at zero.
    reference : tuple of (str, float or None), optional
        Label and value of a dashed setpoint or limit line.
    fmt : str, default=".3g"
        Hover number format.
    hide_zero : bool, default=False
        Leave out series that are zero throughout. The first series is kept
        when all of them are zero.
    x_title : str, optional
        Axis title for this panel, when the grid does not plot against time.
    """
    row, col = _position(index, cols)
    drawn = [s for s in series if s[1] is not None and np.size(s[1]) > 0]
    if hide_zero:
        drawn = [s for s in drawn if np.any(s[1])] or drawn[:1]
    show_legend = len(series) > 1

    for i, (name, values, color, *options) in enumerate(drawn):
        fig.add_trace(
            go.Scatter(
                x=x, y=np.asarray(values, dtype=float), mode="lines", name=name,
                line={"color": color, "width": 2, **(options[0] if options else {})},
                legend=_legend_id(index, i // _LEGEND_COLUMNS), showlegend=show_legend,
                hovertemplate=f"{name}: %{{y:{fmt}}}<extra></extra>",
            ),
            row=row, col=col,
        )

    values = [np.asarray(s[1], dtype=float) for s in drawn]
    if reference is not None and reference[1] is not None:
        label, level = reference
        values.append(np.array([level]))
        fig.add_hline(
            y=level, row=row, col=col, line=dict(color=MUTED, width=1, dash="dash"),
            annotation_text=label, annotation_position="bottom right",
            annotation_font=dict(size=11, color=MUTED),
        )

    if y_range is None and values:
        low = min(float(np.nanmin(v)) for v in values)
        high = max(float(np.nanmax(v)) for v in values)
        y_range = _axis_range(low, high, min_span, zero_floor)
    fig.update_yaxes(title_text=y_title, range=y_range, row=row, col=col)
    if x_title is not None:
        fig.update_xaxes(title_text=x_title, row=row, col=col)

    if show_legend:
        # Plotly cannot limit the width of a legend, so a long one is split
        # into rows that stay within the panel.
        xaxis, yaxis = _axes(fig, index, cols)
        rows = int(np.ceil(len(drawn) / _LEGEND_COLUMNS))
        plot_height = fig.layout.height - fig.layout.margin.t - _MARGIN_BOTTOM
        for i in range(rows):
            fig.update_layout({_legend_id(index, i): dict(
                orientation="h", x=xaxis.domain[0],
                y=yaxis.domain[1] + 17 * (rows - 1 - i) / plot_height,
                xanchor="left", yanchor="bottom", font=dict(size=11),
                itemwidth=30, bgcolor="rgba(0,0,0,0)",
            )})


def add_cell_mass_hover(fig: go.Figure, source: Any) -> None:
    """Add wet and dry cell matter [g/L] to the hover of the last trace.

    The trace must hold a cell concentration in 10⁹ cells/L. Nothing changes
    when the source carries no parameters.
    """
    wet = get_parameter_float(source, "cell_properties.wet_cell_mass")
    dry_fraction = get_parameter_float(source, "cell_properties.dry_mass_fraction")
    if wet is None or dry_fraction is None:
        return
    trace = fig.data[-1]
    wet_matter = np.asarray(trace.y, dtype=float) * 1e9 * wet
    trace.customdata = np.column_stack([wet_matter, wet_matter * dry_fraction])
    trace.hovertemplate = (
        f"{trace.name}: %{{y:.3g}} ×10⁹ cells/L<br>"
        "%{customdata[0]:.3g} g/L WCM, %{customdata[1]:.3g} g/L DCM<extra></extra>")


def _legend_id(index: int, row: int) -> str:
    number = 10 * index + row + 1
    return "legend" if number == 1 else f"legend{number}"


def _axis_range(low: float, high: float, min_span: float, zero_floor: bool) -> List[float]:
    if zero_floor and low >= 0:
        return [0.0, max(high * 1.08, min_span) or 1.0]
    span = max((high - low) * 1.16, min_span) or 1.0
    middle = (high + low) / 2
    return [middle - span / 2, middle + span / 2]


def add_note(fig: go.Figure, text: str) -> None:
    """Add a muted line of text below the panels."""
    fig.add_annotation(
        text=text, x=0, y=0, xref="paper", yref="paper", xanchor="left",
        yanchor="top", yshift=-48, showarrow=False, font=dict(size=12, color=MUTED),
    )
    fig.update_layout(margin_b=90, height=fig.layout.height + 90 - _MARGIN_BOTTOM)


def add_phases(fig: go.Figure, phases: Sequence[Tuple[str, float, float]]) -> str:
    """Shade phases in every panel and return the matching key as HTML."""
    key = []
    for name, start, end in phases:
        label, color = _PHASE_STYLES.get(name, (name.replace("_", " ").capitalize(), MUTED))
        if len(phases) > 1:
            fig.add_vrect(
                x0=start, x1=end, fillcolor=color, opacity=0.09, line_width=0,
                layer="below", row="all", col="all",
            )
            key.append(f'<span style="color:{color}">■</span> {label} {start:.0f}–{end:.0f} h')
        else:
            key.append(f"{label} {start:.0f}–{end:.0f} h")
    return "   ".join(key)


def add_range_visited(
    fig: go.Figure, index: int, cols: int, low: float, high: float
) -> None:
    """Shade the range of one panel's x axis that a batch visited.

    A value the batch held constant is drawn as a thick line.
    """
    row, col = _position(index, cols)
    if high - low <= 1e-3 * abs(high):
        fig.add_vline(x=high, line=dict(color=MUTED, width=4), opacity=0.3,
                      layer="below", row=row, col=col)
        return
    fig.add_vrect(x0=low, x1=high, fillcolor=MUTED, opacity=0.13, line_width=0,
                  layer="below", row=row, col=col)


def add_batch_boundaries(fig: go.Figure, end_times: List[float]) -> None:
    """Mark the end of every batch except the last with a dotted line."""
    if end_times:
        # Room at the right keeps the final harvest step visible.
        fig.update_xaxes(range=[0, 1.01 * end_times[-1]])
    for end in end_times[:-1]:
        fig.add_vline(x=end, line=dict(color=MUTED, width=1, dash="dot"))


def finish(
    fig: go.Figure, title: str, subtitle: str = "", layout_kwargs: Optional[Dict] = None
) -> go.Figure:
    """Apply the shared layout, then the caller's overrides."""
    text = title + (f'<br><span style="font-size:12px">{subtitle}</span>' if subtitle else "")
    fig.update_layout(
        title=dict(text=text, x=0, xref="paper", y=1, yref="container",
                   yanchor="top", pad=dict(t=14)),
        font=dict(size=12), template="plotly_white", hovermode="x unified",
    )
    if layout_kwargs:
        fig.update_layout(**layout_kwargs)
    return fig
