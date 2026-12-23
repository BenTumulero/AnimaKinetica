"""Create Plotly figures from batch-level simulation results.

The plotting functions accept a
:class:`~animakinetica.core.simulation.CellCultureSimulation`, its
:class:`~animakinetica.core.simulation_data.SimulationData`, or one
:class:`~animakinetica.core.simulation_data.BatchData`. Batch identifiers are
one-based when a simulation or aggregate data object is supplied. For a
``BatchData`` source, ``batch_number`` is ignored.

Each function answers one process question: :func:`plot_batch_growth` (what
limits growth), :func:`plot_batch_metabolism` (concentrations with their
specific rates), :func:`plot_batch_volume_feed` (volume and liquid flows), and
:func:`plot_batch_pH_control` (CO2, pH, and osmolality).
:func:`plot_batch_biomass_metabolites` is a compact overview.

Kinetic and controller panels require detailed traces retained by a simulation
run with ``store_batches=True`` (the default).
"""

# Imports
import numpy as np
import plotly.graph_objects as go
from typing import Optional, Dict, Union, TYPE_CHECKING

from animakinetica.analysis._plot_style import (
    add_cell_mass_hover,
    COLORS,
    add_note,
    add_panel,
    add_phases,
    finish,
    get_parameter_float,
    get_phases,
    has_trace,
    panel_grid,
)
from animakinetica.analysis._visualization_utils import get_batch_data

if TYPE_CHECKING:
    from animakinetica.core.simulation import CellCultureSimulation
    from animakinetica.core.simulation_data import SimulationData, BatchData

# Module metadata
__version__ = "1.2.0"

__all__ = [
    "plot_batch_biomass_metabolites",
    "plot_batch_growth",
    "plot_batch_metabolism",
    "plot_batch_volume_feed",
    "plot_batch_pH_control",
]


def _require_batch(source, batch_number: int) -> 'BatchData':
    batch = get_batch_data(source, batch_number)
    if batch is None:
        raise ValueError(f"Batch {batch_number} not found")
    return batch


def _limit_if_near(value: Optional[float], data: np.ndarray, factor: float = 1.5) -> Optional[float]:
    """Return a limit only when drawing it would not flatten the data."""
    if value is None or value > factor * float(np.nanmax(data)):
        return None
    return value


def _add_cell_density(fig: go.Figure, index: int, cols: int, source, batch) -> None:
    density = np.asarray(batch.y_points[0], dtype=float) / 1e9
    limit = get_parameter_float(source, "cell_properties.Xv_limit")
    if limit is None:  # results saved before the limit could follow the diameter
        limit = get_parameter_float(source, "cell_properties.X_viscosity_limit")
    limit = _limit_if_near(None if limit is None else limit / 1e9, density)
    add_panel(fig, index, cols, batch.t_points,
              [("Viable cells", density, COLORS["cells"])],
              "10⁹ cells/L", reference=("Viscosity limit", limit))
    add_cell_mass_hover(fig, source)


def _add_concentrations(fig: go.Figure, first: int, cols: int, batch) -> None:
    """Add nutrient, lactate, and ammonia panels from the ODE states."""
    y = np.asarray(batch.y_points, dtype=float)
    nutrients = [
        ("Glucose", y[1], COLORS["glucose"]),
        ("Glutamine", y[2], COLORS["glutamine"]),
    ]
    if y.shape[0] > 10:
        nutrients.append(("Amino acids", y[10], COLORS["amino_acids"]))
    add_panel(fig, first, cols, batch.t_points, nutrients, "mmol/L")
    add_panel(fig, first + 1, cols, batch.t_points,
              [("Lactate", y[3], COLORS["lactate"])], "mmol/L")
    add_panel(fig, first + 2, cols, batch.t_points,
              [("Ammonia", y[4], COLORS["ammonia"])], "mmol/L")


def plot_batch_biomass_metabolites(
    source: Union['CellCultureSimulation', 'SimulationData', 'BatchData'],
    batch_number: int = 1,
    layout_kwargs: Optional[Dict] = None
) -> go.Figure:
    """Plot viable-cell density and metabolite concentrations for one batch.

    Glucose, glutamine, and total amino acids share a panel. Lactate and
    ammonia have their own panels because their scales differ.

    Parameters
    ----------
    source : CellCultureSimulation, SimulationData, or BatchData
        Result source. Setpoint and limit lines need the parameters carried by
        the first two forms and are omitted for a ``BatchData`` source.
    batch_number : int, default=1
        One-based logical-batch identifier. Ignored when ``source`` is a
        ``BatchData`` instance.
    layout_kwargs : dict, optional
        Keyword arguments that override the default Plotly layout.

    Returns
    -------
    plotly.graph_objects.Figure
        Four-panel overview figure.

    Raises
    ------
    ValueError
        If the selected batch is not available in ``source``.

    Examples
    --------
    >>> fig = plot_batch_biomass_metabolites(simulation, batch_number=1)
    >>> fig.show()
    """
    batch = _require_batch(source, batch_number)
    cols = 2
    fig = panel_grid(("Cell density", "Nutrients", "Lactate", "Ammonia"), cols)
    _add_cell_density(fig, 0, cols, source, batch)
    _add_concentrations(fig, 1, cols, batch)
    key = add_phases(fig, get_phases(source, batch))
    return finish(fig, f"Batch {batch.batch_number}: biomass and metabolites", key, layout_kwargs)


def plot_batch_growth(
    source: Union['CellCultureSimulation', 'SimulationData', 'BatchData'],
    batch_number: int = 1,
    layout_kwargs: Optional[Dict] = None
) -> go.Figure:
    """Plot cell density, growth rate, and the factors that limit growth.

    Factors run from 1 (no effect) to 0 (growth stops). The combined nutrient
    and inhibition factors multiply to the fraction of the maximum growth rate
    that remains. The lag deduction is added to the growth-rate panel only when
    a lag phase is configured. The amino-acid factor is not recorded. Only cell
    density is drawn when kinetic traces were not stored.

    Parameters
    ----------
    source : CellCultureSimulation, SimulationData, or BatchData
        Result source. Setpoint and limit lines need the parameters carried by
        the first two forms and are omitted for a ``BatchData`` source.
    batch_number : int, default=1
        One-based logical-batch identifier. Ignored when ``source`` is a
        ``BatchData`` instance.
    layout_kwargs : dict, optional
        Keyword arguments that override the default Plotly layout.

    Returns
    -------
    plotly.graph_objects.Figure
        Growth figure with one or four panels.

    Raises
    ------
    ValueError
        If the selected batch is not available in ``source``.
    """
    batch = _require_batch(source, batch_number)
    t, cols = batch.t_points, 2
    has_kinetics = has_trace(batch.mu_list)
    titles = ["Cell density"]
    if has_kinetics:
        titles += ["Growth rate", "Nutrient factors", "Inhibition factors"]
    fig = panel_grid(titles, cols)
    _add_cell_density(fig, 0, cols, source, batch)

    if has_kinetics:
        growth = [("Growth rate μ", batch.mu_list, COLORS["cells"])]
        if has_trace(batch.lag_term_list):
            growth.append(("Lag deduction", batch.lag_term_list, COLORS["osmolality"], {"dash": "dot"}))
        add_panel(fig, 1, cols, t, growth, "1/h",
                  reference=("μ max", get_parameter_float(source, "cell_properties.mu_max")))
        add_nutrient_factors(fig, 2, cols, batch)
        add_inhibition_factors(fig, 3, cols, batch)
    key = add_phases(fig, get_phases(source, batch))
    return finish(fig, f"Batch {batch.batch_number}: cells and growth", key, layout_kwargs)


_COMBINED_LINE = {"dash": "dash", "width": 2.5}


def add_nutrient_factors(fig: go.Figure, index: int, cols: int, batch) -> None:
    """Add the nutrient-factor panel to a panel grid."""
    add_panel(fig, index, cols, batch.t_points, [
        ("Glucose", batch.NF_glucose_list, COLORS["glucose"]),
        ("Glutamine", batch.NF_glutamine_list, COLORS["glutamine"]),
        ("O₂", batch.NF_O2_list, COLORS["oxygen"]),
        # Results saved by an earlier version do not hold this trace.
        ("Amino acids", getattr(batch, "NF_AA_list", None), COLORS["amino_acids"]),
        ("Combined", batch.NF_list, COLORS["combined"], _COMBINED_LINE),
    ], "Factor (1 = no limitation)", y_range=[0, 1.05])


def add_inhibition_factors(fig: go.Figure, index: int, cols: int, batch) -> None:
    """Add the inhibition-factor panel to a panel grid."""
    add_panel(fig, index, cols, batch.t_points, [
        ("Lactate", batch.IF_lactate_list, COLORS["lactate"]),
        ("Ammonia", batch.IF_ammonia_list, COLORS["ammonia"]),
        ("O₂", batch.IF_O2_list, COLORS["oxygen"]),
        ("CO₂", batch.IF_CO2_list, COLORS["co2"]),
        ("Osmolality", batch.IF_osmolality_list, COLORS["osmolality"]),
        ("Combined", batch.IF_list, COLORS["combined"], _COMBINED_LINE),
    ], "Factor (1 = no inhibition)", y_range=[0, 1.05])


def add_specific_rates(fig: go.Figure, first: int, cols: int, batch) -> None:
    """Add uptake, production, and gas-exchange panels to a panel grid.

    The uptake panel holds glucose, glutamine, and total amino acids.

    Recorded rates are positive for uptake as well as production.
    """
    def scaled(values):
        return None if values is None else np.asarray(values, dtype=float) * 1e9

    unit = "mmol/10⁹ cells/h"
    add_panel(fig, first, cols, batch.t_points, [
        ("Glucose", scaled(batch.q_Glc_list), COLORS["glucose"]),
        ("Glutamine", scaled(batch.q_Gln_list), COLORS["glutamine"]),
        ("Amino acids", scaled(batch.q_AA_list), COLORS["amino_acids"]),
    ], unit)
    add_panel(fig, first + 1, cols, batch.t_points, [
        ("Lactate", scaled(batch.q_Lac_list), COLORS["lactate"]),
        ("Ammonia", scaled(batch.q_Amm_list), COLORS["ammonia"]),
    ], unit)
    add_panel(fig, first + 2, cols, batch.t_points, [
        ("O₂ uptake", scaled(batch.q_O2_list), COLORS["oxygen"]),
        ("CO₂ production", scaled(batch.q_CO2_list), COLORS["co2"]),
    ], unit)


def plot_batch_metabolism(
    source: Union['CellCultureSimulation', 'SimulationData', 'BatchData'],
    batch_number: int = 1,
    layout_kwargs: Optional[Dict] = None
) -> go.Figure:
    """Plot nutrient and metabolite concentrations with their specific rates.

    The rate panels are omitted when kinetic traces were not stored.

    Parameters
    ----------
    source : CellCultureSimulation, SimulationData, or BatchData
        Result source. Setpoint and limit lines need the parameters carried by
        the first two forms and are omitted for a ``BatchData`` source.
    batch_number : int, default=1
        One-based logical-batch identifier. Ignored when ``source`` is a
        ``BatchData`` instance.
    layout_kwargs : dict, optional
        Keyword arguments that override the default Plotly layout.

    Returns
    -------
    plotly.graph_objects.Figure
        Three concentration panels above three specific-rate panels.

    Raises
    ------
    ValueError
        If the selected batch is not available in ``source``.
    """
    batch = _require_batch(source, batch_number)
    has_rates = has_trace(batch.q_Glc_list)
    titles = ["Nutrients", "Lactate", "Ammonia"]
    if has_rates:
        titles += ["Specific uptake", "Specific production", "Specific gas exchange"]
    cols = 3
    fig = panel_grid(titles, cols)
    _add_concentrations(fig, 0, cols, batch)
    if has_rates:
        add_specific_rates(fig, 3, cols, batch)
    key = add_phases(fig, get_phases(source, batch))
    return finish(fig, f"Batch {batch.batch_number}: nutrients and metabolites", key, layout_kwargs)


def _outflow_rate(increments: Optional[np.ndarray], t: np.ndarray) -> Optional[np.ndarray]:
    """Convert stored volume increments to a flow rate [L/h].

    The last increment includes emptying the reactor at the end of the batch,
    so the preceding rate is repeated there.
    """
    if increments is None or len(t) < 3:
        return None
    rate = np.zeros(len(t))
    rate[1:] = np.asarray(increments, dtype=float)[1:] / np.maximum(np.diff(t), 1e-12)
    rate[-1] = rate[-2]
    return rate


def plot_batch_volume_feed(
    source: Union['CellCultureSimulation', 'SimulationData', 'BatchData'],
    batch_number: int = 1,
    layout_kwargs: Optional[Dict] = None
) -> go.Figure:
    """Plot culture volume and the liquid flows entering and leaving.

    Medium feed, base, and acid rates are the recorded dilution rates times the
    culture volume. The outflow panel shows continuous harvest or bleed and
    cell-free permeate; emptying the reactor at the end of the batch is not
    drawn as a flow. Missing inflow traces are treated as zero, and
    streams that stay at zero are left out.

    Parameters
    ----------
    source : CellCultureSimulation, SimulationData, or BatchData
        Result source. Setpoint and limit lines need the parameters carried by
        the first two forms and are omitted for a ``BatchData`` source.
    batch_number : int, default=1
        One-based logical-batch identifier. Ignored when ``source`` is a
        ``BatchData`` instance.
    layout_kwargs : dict, optional
        Keyword arguments that override the default Plotly layout.

    Returns
    -------
    plotly.graph_objects.Figure
        Figure with volume, inflow, and outflow panels.

    Raises
    ------
    ValueError
        If the selected batch is not available in ``source``.

    Examples
    --------
    >>> fig = plot_batch_volume_feed(simulation.data, batch_number=1)
    >>> fig.show()
    """
    batch = _require_batch(source, batch_number)
    t = np.asarray(batch.t_points, dtype=float)
    volume = np.asarray(batch.y_points[5], dtype=float)

    def inflow(dilution):
        return np.zeros_like(t) if dilution is None else np.asarray(dilution, dtype=float) * volume

    cols = 3
    fig = panel_grid(("Culture volume", "Flow in", "Continuous flow out"), cols)
    add_panel(fig, 0, cols, t, [("Volume", volume, COLORS["volume"])], "L",
              reference=("Maximum volume", get_parameter_float(source, "reactor.V_max")))

    flows = [
        ("Medium feed", inflow(batch.D_list), COLORS["feed"]),
        ("Base", inflow(batch.D_base_list), COLORS["base"]),
        ("Acid", inflow(batch.D_acid_list), COLORS["acid"]),
    ]
    add_panel(fig, 1, cols, t, flows, "L/h", min_span=1.0, hide_zero=True)
    step = {"shape": "vh"}
    add_panel(fig, 2, cols, t, [
        ("Harvest or bleed", _outflow_rate(batch.harvest_volume, t), COLORS["harvest"], step),
        ("Permeate", _outflow_rate(batch.permeate_volume, t), COLORS["permeate"], step),
    ], "L/h", min_span=1.0, hide_zero=True)
    key = add_phases(fig, get_phases(source, batch))
    return finish(fig, f"Batch {batch.batch_number}: volume and flows", key, layout_kwargs)


def plot_batch_pH_control(
    source: Union['CellCultureSimulation', 'SimulationData', 'BatchData'],
    batch_number: int = 1,
    layout_kwargs: Optional[Dict] = None
) -> go.Figure:
    """Plot pH, carbon dioxide, osmolality, and base or acid addition.

    The carbon-dioxide panel compares what the culture produces, which is the
    specific rate times the cell density, with what the gas stream removes.

    The base/acid and sodium panels appear only when base or acid was added.
    Otherwise a note says that none was needed.

    Parameters
    ----------
    source : CellCultureSimulation, SimulationData, or BatchData
        Result source. Setpoint and limit lines need the parameters carried by
        the first two forms and are omitted for a ``BatchData`` source.
    batch_number : int, default=1
        One-based logical-batch identifier. Ignored when ``source`` is a
        ``BatchData`` instance.
    layout_kwargs : dict, optional
        Keyword arguments that override the default Plotly layout.

    Returns
    -------
    plotly.graph_objects.Figure
        Figure with pH-control and carbon-dioxide trajectories.

    Raises
    ------
    ValueError
        If the selected batch is absent, or required pH-control traces were
        not stored. Detailed traces are normally available only when the
        simulation ran with ``store_batches=True``.

    Examples
    --------
    >>> fig = plot_batch_pH_control(simulation, batch_number=1)
    >>> fig.show()
    """
    batch = _require_batch(source, batch_number)
    if not has_trace(batch.C_CO2_list):
        raise ValueError(f"pH control data not available for batch {batch_number}")

    t = np.asarray(batch.t_points, dtype=float)
    y = np.asarray(batch.y_points, dtype=float)
    additions = [
        ("Base", batch.D_base_list, COLORS["base"]),
        ("Acid", batch.D_acid_list, COLORS["acid"]),
    ]
    has_additions = any(v is not None and np.any(np.abs(v) > 1e-12) for _, v, _ in additions)

    production = (np.asarray(batch.q_CO2_list, dtype=float) * y[0]
                  if has_trace(batch.q_CO2_list) else None)
    removal = (-np.asarray(batch.CTR_list, dtype=float)
               if has_trace(batch.CTR_list) else None)
    titles = ["pH", "Dissolved CO₂", "CO₂ production and removal",
              "CO₂ in inlet gas", "Total dissolved carbon", "Osmolality"]
    if has_additions:
        titles += ["Base and acid addition", "Sodium added with base"]
    cols = 3
    fig = panel_grid(titles, cols)
    add_panel(fig, 0, cols, t, [("pH", -np.log10(np.maximum(y[8], 1e-14)), COLORS["control"])],
              "pH", min_span=0.4, zero_floor=False, fmt=".2f",
              reference=("Setpoint", get_parameter_float(source, "reactor.pH_setpoint")))
    add_panel(fig, 1, cols, t, [("Dissolved CO₂", batch.C_CO2_list, COLORS["co2"])], "mmol/L")
    add_panel(fig, 2, cols, t, [
        ("Production by the culture", production, COLORS["co2"]),
        ("Removal to the gas (CTR)", removal, COLORS["control"], {"dash": "dot"}),
    ], "mmol/L/h")
    add_panel(fig, 3, cols, t, [("Inlet CO₂", 100 * np.asarray(batch.y_CO2_list, dtype=float), COLORS["co2"])],
              "mol%")
    add_panel(fig, 4, cols, t, [("Total dissolved carbon", y[7], COLORS["co2"])], "mmol/L")
    add_panel(fig, 5, cols, t, [("Osmolality", batch.osm_list, COLORS["osmolality"])],
              "mOsm/kg", min_span=40, zero_floor=False, fmt=".0f")
    if has_additions:
        add_panel(fig, 6, cols, t, additions, "1/h")
        add_panel(fig, 7, cols, t, [("Added Na⁺", y[9], COLORS["base"])], "mmol/L")
    else:
        add_note(fig, "No base or acid was added in this batch.")
    key = add_phases(fig, get_phases(source, batch))
    return finish(fig, f"Batch {batch.batch_number}: CO₂, pH and osmolality", key, layout_kwargs)
