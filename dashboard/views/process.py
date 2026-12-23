"""Full Cultivation sub-tabs: batch comparison, campaign profiles, harvest and
losses, resource use, and balances."""

from __future__ import annotations

import streamlit as st

from views._ui import cell_masses, render_figure
from sources.base import DashboardModel

# Cultivation-summary columns drawn as bars in the batch comparison.
COMPARISON_METRICS = [
    "Cultivation Time (h)",
    "Final Cell Density (10^9 cells/L)",
    "Cells Harvested (kg)",
    "Harvest Volume (L)",
    "Total Medium Use (L)",
    "Base Addition Use (L)",
]


def max_batches_selector(model: DashboardModel, key: str = "max_batches") -> int:
    """Slider capped at the number of available batches (min. 1)."""
    n = max(model.n_batches, 1)
    if n <= 1:
        return n
    return st.slider(
        "Max batches",
        min_value=1,
        max_value=n,
        value=n,
        step=1,
        key=key,
        help="Number of leading batches included in cumulative and "
             "concatenated profile figures.",
    )


def _require_process_totals(model: DashboardModel) -> bool:
    if not model.capabilities.has_process_totals:
        st.info("Process totals are not available for this result.", icon="ℹ️")
        return False
    return True


def render_batch_comparison(model: DashboardModel) -> None:
    """Compare key results per batch as bars above the full summary table."""
    data = model.simulation_data
    if data is not None:
        try:
            table = data.get_cultivation_summary_df()
        except Exception as exc:  # noqa: BLE001 - degrade gracefully
            st.warning(f"Cultivation summary unavailable: {exc}")
            return
    else:
        table = model.extra.get("cultivation_summary_df")
    if table is None or len(table) == 0:
        st.info("Cultivation summary not found in this result.", icon="ℹ️")
        return

    # The package export names the same number per 10^6 cells/mL.
    table = table.rename(columns={
        "Final Cell Density (10^6 cells/mL)": "Final Cell Density (10^9 cells/L)",
        "Final Cell Density (g/L)": "Final Cell Density (g/L DCM)"})
    masses = cell_masses(getattr(data, "parameters", None))
    if masses is not None and "Final Cell Density (g/L DCM)" in table.columns:
        table.insert(table.columns.get_loc("Final Cell Density (g/L DCM)"),
                     "Final Cell Density (g/L WCM)",
                     table["Final Cell Density (10^9 cells/L)"].astype(float) * 1e9 * masses[0])

    metrics = [m for m in COMPARISON_METRICS if m in table.columns]
    if len(table) > 1 and metrics and "Batch No." in table.columns:
        import plotly.express as px

        bars = table.melt(id_vars="Batch No.", value_vars=metrics,
                          var_name="Metric", value_name="Value")
        # The summary table stores numbers in object columns, which Plotly
        # would otherwise treat as categories.
        bars["Value"] = bars["Value"].astype(float)
        fig = px.bar(bars, x="Batch No.", y="Value", facet_col="Metric", orientation="v",
                     facet_col_wrap=3, facet_row_spacing=0.2, facet_col_spacing=0.06,
                     color_discrete_sequence=["#257de0"])
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        fig.update_yaxes(matches=None, showticklabels=True, title_text=None,
                         rangemode="tozero")
        fig.update_xaxes(showticklabels=True)
        if len(table) <= 12:
            fig.update_xaxes(dtick=1)
        fig.update_layout(height=560, template="plotly_white", bargap=0.35)
        st.plotly_chart(fig, width='stretch')

    st.dataframe(table, width='stretch', hide_index=True)


def render_concatenated_profiles(model: DashboardModel, max_batches: int) -> None:
    """Campaign profiles of the variables that the user picks."""
    data = model.simulation_data
    if data is None:
        st.info("Campaign profiles require the pickle backend.", icon="ℹ️")
        return

    try:
        figures = {fig.layout.meta: fig for fig in data.plot_profiles(max_batches=max_batches)}
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        st.warning(f"Campaign profiles unavailable: {exc}")
        return

    if not figures:
        st.info("No profiles available for this result.", icon="ℹ️")
        return

    names = list(figures)
    selected = st.multiselect(
        "Variables", names, default=names[:3], key="profile_variables",
    )
    if not selected:
        st.info("Pick at least one variable.", icon="ℹ️")
    for name in selected:
        render_figure(figures[name])


def _render_cumulative(model: DashboardModel, *plot_names: str, max_batches: int) -> None:
    if not _require_process_totals(model):
        return
    data = model.simulation_data
    if data is None:
        st.info("Cumulative figures require the pickle backend.", icon="ℹ️")
        return
    for name in plot_names:
        try:
            render_figure(getattr(data, name)(max_batches=max_batches))
        except ValueError as exc:
            st.info(str(exc), icon="ℹ️")


def render_harvest(model: DashboardModel, max_batches: int) -> None:
    """Cumulative harvested and lost biomass over the batch sequence."""
    _render_cumulative(model, "plot_cumulative_harvest", max_batches=max_batches)


def render_resource_use(model: DashboardModel, max_batches: int) -> None:
    """Cumulative medium, base, gas, and heat over the batch sequence."""
    _render_cumulative(
        model, "plot_cumulative_medium_use", "plot_cumulative_base_use",
        "plot_cumulative_gas_use", "plot_cumulative_heat", max_batches=max_batches,
    )


def render_balances(model: DashboardModel, max_batches: int) -> None:
    """Inlet, outlet, and net amount of each compound."""
    _render_cumulative(model, "plot_balances", max_batches=max_batches)
