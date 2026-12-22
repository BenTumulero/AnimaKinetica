"""Shared Streamlit UI helpers for dashboard pages."""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import streamlit as st

from sources.base import CapabilityFlags, DashboardModel

def show_placeholder(message: str) -> None:
    """Render an informative placeholder for unavailable data."""
    st.info(message, icon="ℹ️")


def guarded(
    capabilities: CapabilityFlags,
    capability: str,
    unavailable_message: str,
) -> Callable:
    """Decorator: render a placeholder instead of the page body when a
    capability is missing. Usage:

        @guarded(model.capabilities, "has_kinetic_traces", "...")
        def render(model): ...
    """

    def decorator(render_fn: Callable[[DashboardModel], None]) -> Callable:
        def wrapper(model: DashboardModel) -> None:
            if not getattr(capabilities, capability, False):
                show_placeholder(unavailable_message)
                return
            render_fn(model)

        return wrapper

    return decorator


def render_figure(fig: Optional[Any], key_hint: str = "") -> None:
    """Render a Plotly figure if present, else a placeholder."""
    if fig is None:
        show_placeholder(f"No figure available{f' ({key_hint})' if key_hint else ''}.")
        return
    st.plotly_chart(fig, width='stretch')


def batch_selector(model: DashboardModel, key_prefix: str = "batch") -> int:
    """One-based batch selector widget shared by all batch pages."""
    options = [b.batch_number for b in model.batches]
    if not options:
        show_placeholder("This result contains no batches.")
        return 1
    default_index = 0
    return st.selectbox(
        "Batch",
        options,
        index=default_index,
        key=f"{key_prefix}_selector",
        format_func=lambda n: f"Batch {n}",
    )


def render_state_trajectories(batch: Any, columns: Sequence[str]) -> None:
    """Render one panel per listed column of a batch time-series DataFrame.

    Used by the Excel backend, where no live `SimulationData` object exists.
    """
    import plotly.express as px

    df = batch.time_series_df if batch is not None else None
    time_col = "Time (h)"
    if df is None or time_col not in df.columns:
        show_placeholder("No state trajectories available for this batch.")
        return
    value_vars = [c for c in columns if c in df.columns]
    if not value_vars:
        show_placeholder("These trajectories are not in the Excel export.")
        return
    long_df = df.melt(id_vars=time_col, value_vars=value_vars,
                      var_name="Variable", value_name="Value")
    fig = px.line(long_df, x=time_col, y="Value", facet_col="Variable",
                  facet_col_wrap=2, facet_row_spacing=0.15)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_yaxes(matches=None, showticklabels=True, title_text=None,
                     rangemode="tozero")
    fig.update_layout(height=100 + 280 * ((len(value_vars) + 1) // 2),
                      template="plotly_white")
    st.plotly_chart(fig, width='stretch')
