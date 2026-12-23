"""Shared Streamlit UI helpers for dashboard pages."""

from __future__ import annotations

from typing import Any, Callable, Optional

import streamlit as st

from sources.base import CapabilityFlags, DashboardModel


def section(title: str) -> None:
    """Header of one group of inputs, with a line under it."""
    st.subheader(title, divider="gray")


def _slider_moved(key: str, on_change: Optional[Callable]) -> None:
    state = st.session_state
    value = state[f"{key}:slider"]
    if isinstance(value, tuple):
        state[f"{key}:low"], state[f"{key}:high"] = value
    else:
        state[f"{key}:box"] = value
    if on_change is not None:
        on_change()


def _box_edited(key: str, end: str, on_change: Optional[Callable]) -> None:
    state = st.session_state
    typed, shown = state[f"{key}:{end}"], state[f"{key}:slider"]
    if typed is None:  # an emptied box goes back to the slider's value
        state[f"{key}:{end}"] = (
            shown if end == "box" else shown[0 if end == "low" else 1])
        return
    if end == "box":
        state[f"{key}:slider"] = typed
    else:
        # An end typed past the other one takes the other along.
        pair = ((typed, max(typed, shown[1])) if end == "low"
                else (min(typed, shown[0]), typed))
        state[f"{key}:slider"] = pair
        state[f"{key}:low"], state[f"{key}:high"] = pair
    if on_change is not None:
        on_change()


def number_slider(label: str, low, high, default, step, *, key: str,
                  format: Optional[str] = None, help: Optional[str] = None,
                  on_change: Optional[Callable] = None):
    """A slider with a number box beside it that always holds the same value.

    A ``default`` of two numbers gives a range slider with a box for each end.
    Returns what the slider holds.
    """
    # Other limits or another default start afresh, so that a value kept from
    # before can never lie outside the slider.
    key = f"{key}:{low}:{high}:{default}"
    ends = ("low", "high") if isinstance(default, tuple) else ("box",)
    starts = default if isinstance(default, tuple) else (default,)
    # Both widgets start from the session state only. A default passed to them
    # as well would conflict with the values that the callbacks set.
    st.session_state.setdefault(f"{key}:slider", default)
    for end, start in zip(ends, starts):
        st.session_state.setdefault(f"{key}:{end}", start)

    slider, *boxes = st.columns([5 - len(ends), *[1.4] * len(ends)],
                                vertical_alignment="bottom")
    value = slider.slider(label, low, high, step=step, format=format, help=help,
                          key=f"{key}:slider", on_change=_slider_moved,
                          args=(key, on_change))
    names = {"box": label, "low": f"{label}, lowest", "high": f"{label}, highest"}
    for column, end in zip(boxes, ends):
        column.number_input(names[end], low, high, value=None, step=step, format=format,
                            help=help, key=f"{key}:{end}", on_change=_box_edited,
                            args=(key, end, on_change), label_visibility="collapsed")
    return value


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


def cell_masses(parameters) -> tuple[float, float] | None:
    """Return wet and dry mass per cell (g), or None without parameters."""
    if parameters is None:
        return None
    wet = float(parameters["cell_properties.wet_cell_mass"])
    return wet, wet * float(parameters["cell_properties.dry_mass_fraction"])
