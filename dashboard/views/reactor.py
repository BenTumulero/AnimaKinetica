"""Reactor view: a collapsible drawing of the modelled setup above the tabs."""

from __future__ import annotations

from typing import Any, Optional

import streamlit as st

from animakinetica import SimulationParameters
from animakinetica.analysis import draw_reactor_setup

from sources import DashboardModel


def _panel():
    # Starts closed, because the open drawing moves the tabs off a laptop screen.
    # One key for new and saved results keeps it as the user left it.
    return st.expander("Reactor view", expanded=False, key="reactor_view")


def _show(caption: str, *args: Any, **kwargs: Any) -> None:
    """Draw the setup, with its caption and a download button."""
    try:
        svg = draw_reactor_setup(*args, **kwargs)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        st.info(f"This setup cannot be drawn: {exc}", icon="ℹ️")
        return
    text, button = st.columns([4, 1], vertical_alignment="center")
    text.caption(caption)
    button.download_button("Download drawing (SVG)", svg, "reactor_setup.svg",
                           "image/svg+xml", on_click="ignore")
    st.image(svg, width=960)  # shrinks on narrow screens


def render_choices(parameters: Optional[SimulationParameters], choice: Any,
                   changes: dict, outdated: bool) -> None:
    """Draw the current Setup choices, with changed values marked.

    ``parameters`` is ``None`` when the inputs conflict. ``choice`` is the
    ``Setup`` from ``views.run``.
    """
    with _panel():
        if parameters is None:
            st.info("The drawing returns when the conflict shown in the sidebar is "
                    "solved.", icon="ℹ️")
            return
        caption = "Follows the choices in the Setup tab."
        if outdated:
            caption += " The results below still belong to the previous settings."
        _show(caption, parameters, operating_mode=choice.mode,
              feed_strategy=choice.feed, perfusion_strategy=choice.perfusion,
              gas_controller=choice.gas_controller, changed=changes)


def render_result(model: DashboardModel) -> None:
    """Draw the setup of a saved result."""
    with _panel():
        _show(f"Settings of the saved result {model.name}.",
              model.simulation_object or model.simulation_data)
