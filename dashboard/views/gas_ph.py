"""Single-batch sub-tabs: oxygen and mixing; CO₂, pH and osmolality (pickle-only)."""

from __future__ import annotations

import streamlit as st

from views._ui import render_figure
from sources.base import DashboardModel


def render_gas(model: DashboardModel, batch_number: int) -> None:
    """Dissolved oxygen, gas transfer, mixing, and heat for one batch."""
    if not model.capabilities.has_controller_traces:
        st.info(
            "Gas-transfer, mixing, and heat traces are not available. This "
            "typically means that detailed traces were not stored, or that "
            "the data source is an Excel export.",
            icon="ℹ️",
        )
        return

    data = model.simulation_data
    if data is None:
        st.info("This sub-tab requires the pickle backend.", icon="ℹ️")
        return

    render_figure(data.plot_gas_transfer(batch_number=batch_number))


def render_ph(model: DashboardModel, batch_number: int) -> None:
    """CO₂, pH, osmolality, and base or acid addition for one batch."""
    if not model.capabilities.has_controller_traces:
        st.info(
            "CO₂, osmolality, and base-addition traces are not available. "
            "This typically means that detailed traces were not stored, "
            "or that the data source is an Excel export.",
            icon="ℹ️",
        )
        return

    data = model.simulation_data
    if data is None:
        st.info("This sub-tab requires the pickle backend.", icon="ℹ️")
        return

    render_figure(data.plot_pH_control(batch_number=batch_number))
