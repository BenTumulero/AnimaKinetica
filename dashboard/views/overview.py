"""Overview page: KPI cards, metadata, and summary statistics."""

from __future__ import annotations

import streamlit as st

from sources.base import DashboardModel
from views._ui import cell_masses

# Primary KPI cards shown at the top of the Overview tab.
# (key, display label, unit)
KPI_KEYS = [
    ("STY_kg_m3_day", "Space-time yield", "kg/m³/day"),
    ("feed_conversion_efficiency_kg_kg", "Feed use", "kg Glc+Gln+AA/kg DCM"),
    ("protein_conversion_efficiency_kg_kg", "Protein use", "kg Gln+AA/kg protein"),
    ("medium_conversion_efficiency_m3_kg", "Medium use", "m³/kg DCM"),
]

# Secondary KPI cards shown below the primary row.
SECONDARY_KPI_KEYS = [
    ("total_DCM_harvested_kg", "Harvested Biomass", "kg DCM"),
    ("total_simulation_time_h", "Total Cultivation Time", "h"),
    ("number_of_batches", "Number of Batches", ""),
]


def _format_value(value) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.4g}"
    except (TypeError, ValueError):
        return str(value)


def _render_kpi_row(
    stats: dict,
    keys: list[tuple[str, str, str]],
    n_cols: int | None = None,
) -> None:
    cols = st.columns(n_cols or len(keys))
    for col, (key, label, unit) in zip(cols, keys):
        col.metric(
            f"{label} ({unit})" if unit else label,
            _format_value(stats.get(key)),
            help=key,
        )


def _render_batch_overview(model: DashboardModel) -> None:
    """List phases, end state, and termination reason per batch."""
    if not model.batches:
        return
    masses = cell_masses(getattr(model.simulation_data, "parameters", None))
    rows = []
    for batch in model.batches:
        matter = {} if masses is None else {
            "Final WCM (g/L)": round(batch.Xv_final * 1e9 * masses[0], 2),
            "Final DCM (g/L)": round(batch.Xv_final * 1e9 * masses[1], 2),
        }
        rows.append({
            "Batch": batch.batch_number,
            "Phases": batch.phases or "Not recorded",
            "Duration (h)": round(batch.t_end, 1),
            "Final cell density (10⁹ cells/L)": round(batch.Xv_final, 2),
            **matter,
            "Final volume (L)": round(batch.V_final, 1),
            "Ended by": batch.termination_reason,
        })
    st.markdown("##### Batches")
    st.dataframe(rows, width='stretch', hide_index=True)


def render(model: DashboardModel) -> None:
    st.subheader("Simulation Overview")

    meta = model.metadata
    st.caption(
        f"**Type:** {meta.get('simulation_type', '—')}  |  "
        f"**Feed:** {meta.get('feed_strategy', 'NA')}  |  "
        f"**Perfusion:** {meta.get('perfusion_strategy', 'NA')}  |  "
        f"**Timestamp:** {meta.get('timestamp', '—')}"
    )

    if not model.capabilities.has_summary_stats:
        st.info("Summary statistics are not available for this result.", icon="ℹ️")
        return

    stats = model.summary_stats

    st.markdown("##### Key performance indicators")
    _render_kpi_row(stats, KPI_KEYS)

    # Secondary row: batch count from the model itself when the summary key
    # is absent (older/reduced result sets).
    if stats.get("number_of_batches") is None:
        stats = {**stats, "number_of_batches": model.n_batches}
    secondary = [
        (key, label, unit) for key, label, unit in SECONDARY_KPI_KEYS
        if stats.get(key) is not None
    ]
    _render_kpi_row(
        stats,
        secondary,
        n_cols=len(SECONDARY_KPI_KEYS),
    )

    _render_batch_overview(model)

    st.markdown("##### Summary statistics")
    data = model.simulation_data
    if data is not None:
        st.dataframe(data.get_summary_stats_df(), width='stretch', hide_index=True)
    else:
        st.dataframe(
            {"Metric": list(stats.keys()),
             "Value": list(stats.values())},
            width='stretch',
            hide_index=True,
        )
