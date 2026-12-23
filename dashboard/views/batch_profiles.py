"""Single-batch sub-tabs built from the ODE states.

Cells and growth, nutrients and metabolites, and volume and flows.
"""

from __future__ import annotations

from typing import Callable

import streamlit as st

from views._ui import render_figure
from sources.base import DashboardModel


def _render(
    model: DashboardModel,
    batch_number: int,
    plot: Callable,
    needs_kinetics: bool = False,
) -> None:
    if not model.capabilities.has_batch_state_trajectories:
        st.info("State trajectories are not available from this source.", icon="ℹ️")
        return

    if needs_kinetics and not model.capabilities.has_kinetic_traces:
        st.caption(
            "Rates and growth factors were not stored in this result. "
            "Re-run the simulation with store_batches=True to see them."
        )
    render_figure(plot(model.simulation_data, batch_number))


def render_growth(model: DashboardModel, batch_number: int) -> None:
    """Cell density, growth rate, and what limits growth."""
    _render(
        model, batch_number,
        lambda data, n: data.plot_growth(batch_number=n),
        needs_kinetics=True,
    )


def render_metabolism(model: DashboardModel, batch_number: int) -> None:
    """Concentrations with their specific uptake and production rates."""
    _render(
        model, batch_number,
        lambda data, n: data.plot_metabolism(batch_number=n),
        needs_kinetics=True,
    )


def render_volume_flows(model: DashboardModel, batch_number: int) -> None:
    """Culture volume and the liquid flows in and out."""
    _render(
        model, batch_number,
        lambda data, n: data.plot_volume_feed(batch_number=n),
    )
