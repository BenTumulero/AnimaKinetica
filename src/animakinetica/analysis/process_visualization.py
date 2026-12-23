"""Visualize campaign-level material use, harvest, and batch profiles.

The public functions accept a
:class:`~animakinetica.core.simulation.CellCultureSimulation` or its
:class:`~animakinetica.core.simulation_data.SimulationData`. They join the
stored trajectories from successive
:class:`~animakinetica.core.simulation_data.BatchData` records onto an elapsed
campaign-time axis without inserting offline turnaround gaps.

The cumulative plots use incremental process-boundary arrays and reconstruct
running totals with :func:`numpy.cumsum`. Profile plots show stored ODE states
and, when detailed logging is available, controller-derived quantities.
Consequently, profile figures for dissolved CO2 and osmolality are omitted when
the corresponding detailed trace is unavailable, as can occur when
``store_batches=False``.

Functions
---------
plot_simulation_cumulative_harvest
    Plot cumulative harvested and lost biomass with the outlet volumes.
plot_simulation_cumulative_medium_use
    Plot cumulative batch medium, feed medium, base solution, and their sum.
plot_simulation_cumulative_base_use
    Plot cumulative base-solution addition used for pH control.
plot_simulation_cumulative_heat
    Plot cumulative metabolic heat released over the batch sequence.
plot_simulation_balances
    Plot how much of each compound entered, left, and was consumed or produced.
plot_simulation_profiles
    Plot available state and controller profiles for successive batches.

Examples
--------
>>> sim.run_simulation(number_of_batches=10)
>>> fig = plot_simulation_cumulative_harvest(sim, max_batches=5)
>>> fig.show()
>>> profiles = plot_simulation_profiles(sim.data, max_batches=5)
>>> profiles[0].show()
"""

# Imports
import numpy as np
import plotly.graph_objects as go
from typing import Optional, Dict, Union, List, TYPE_CHECKING

from animakinetica.analysis._plot_style import (
    add_cell_mass_hover,
    BATCH_BOUNDARY_KEY,
    COLORS,
    add_batch_boundaries,
    add_note,
    add_panel,
    finish,
    has_trace,
    panel_grid,
)
from animakinetica.analysis._visualization_utils import get_simulation_data

if TYPE_CHECKING:
    from animakinetica.core.simulation import CellCultureSimulation
    from animakinetica.core.simulation_data import SimulationData

# Module metadata
__version__ = "1.2.0"

__all__ = [
    "plot_simulation_cumulative_harvest",
    "plot_simulation_cumulative_medium_use",
    "plot_simulation_cumulative_base_use",
    "plot_simulation_cumulative_heat",
    "plot_simulation_balances",
    "plot_simulation_profiles",
]


def _finish_campaign(fig, title, sim_data, ends, layout_kwargs) -> go.Figure:
    add_batch_boundaries(fig, ends)
    sim_type = getattr(sim_data, 'simulation_type', 'Simulation')
    return finish(fig, f"{title}: {sim_type}",
                  BATCH_BOUNDARY_KEY if len(ends) > 1 else "", layout_kwargs)


def plot_simulation_cumulative_harvest(
    source: Union['CellCultureSimulation', 'SimulationData'],
    max_batches: Optional[int] = None,
    layout_kwargs: Optional[Dict] = None,
) -> go.Figure:
    """Plot cumulative harvested and lost biomass with the outlet volumes.

    Harvested biomass excludes cells that left without being harvested, such as
    through a cell-separator leak; those are drawn separately as losses. Cell
    counts are converted to kg with the dry and wet cell mass in
    ``parameters.cell_properties``. The volume panel separates the harvest
    stream from the cell-free permeate.
    
    Parameters
    ----------
    source : CellCultureSimulation or SimulationData
        Simulation results to visualize.
    max_batches : int, optional
        Maximum number of leading batches to include. If ``None``, include all
        available batches.
    layout_kwargs : dict, optional
        Keyword arguments that override the default Plotly layout.
    Returns
    -------
    plotly.graph_objects.Figure
        Figure with biomass (kg), losses (kg), and outlet-volume (L) panels.
        
    Examples
    --------
    >>> from animakinetica.core.simulation import CellCultureSimulation
    >>> from animakinetica.analysis.process_visualization import plot_simulation_cumulative_harvest
    >>> sim = CellCultureSimulation(params, Kinetics.EXCESS, OperatingMode.FEDBATCH)
    >>> sim.run_simulation(number_of_batches=10)
    >>> fig = plot_simulation_cumulative_harvest(sim, max_batches=5)
    >>> fig.show()
    """
    # Get simulation data
    sim_data = get_simulation_data(source)
    
    if sim_data.parameters is None:
        raise ValueError("Parameters not available in simulation data")
    
    dry_cell_mass = float(sim_data.parameters.cell_properties.dry_cell_mass)
    wet_cell_mass = float(sim_data.parameters.cell_properties.wet_cell_mass)
    n_batches = len(sim_data.batches) if max_batches is None else min(max_batches, len(sim_data.batches))
    
    # Build continuous time series across all batches
    batch_ends = []
    all_times = []
    all_biomass = []
    all_lost = []
    all_volume = []
    all_permeate = []
    
    t_offset = 0
    cumul_biomass_offset = 0
    cumul_lost_offset = 0
    cumul_volume_offset = 0
    cumul_permeate_offset = 0
    
    for batch_idx in range(n_batches):
        batch = sim_data.batches[batch_idx]
        
        # Get time points and adjust for offset
        t_batch = np.asarray(batch.t_points, dtype=float) + t_offset
        
        # Get incremental harvest arrays and convert to cumulative time-series.
        # cells_out and cells_lost are incremental per-timestep; cumsum to get running totals.
        # cells_out is the total boundary biomass; exclude non-harvested losses
        # (e.g. perfusion separator leak) so the plot reflects harvested product.
        if batch.cells_harvested is not None:
            cells_harvested = np.cumsum(np.asarray(batch.cells_harvested, dtype=float))
        else:
            # Older results store only the total crossing the boundary.
            cells_harvested = np.cumsum(np.asarray(batch.cells_out, dtype=float))
            if batch.cells_lost is not None:
                cells_harvested -= np.cumsum(np.asarray(batch.cells_lost, dtype=float))
        lost = (np.zeros(len(t_batch)) if batch.cells_lost is None
                else np.cumsum(np.asarray(batch.cells_lost, dtype=float)))
        permeate = (np.zeros(len(t_batch)) if batch.permeate_volume is None
                    else np.cumsum(np.asarray(batch.permeate_volume, dtype=float)))

        biomass_batch = cells_harvested * dry_cell_mass / 1000 + cumul_biomass_offset
        lost_batch = lost * dry_cell_mass / 1000 + cumul_lost_offset
        volume_batch = np.cumsum(np.asarray(batch.harvest_volume, dtype=float)) + cumul_volume_offset
        permeate_batch = permeate + cumul_permeate_offset

        all_times.extend(t_batch)
        all_biomass.extend(biomass_batch)
        all_lost.extend(lost_batch)
        all_volume.extend(volume_batch)
        all_permeate.extend(permeate_batch)

        # Update offsets for next batch (np.sum of incremental = batch total)
        t_offset = t_batch[-1]
        batch_ends.append(t_offset)
        cumul_biomass_offset = biomass_batch[-1]
        cumul_lost_offset = lost_batch[-1]
        cumul_volume_offset = volume_batch[-1]
        cumul_permeate_offset = permeate_batch[-1]
    
    dry_biomass = np.asarray(all_biomass)
    times, cols = np.asarray(all_times), 3
    fig = panel_grid(("Harvested biomass", "Biomass lost", "Outlet volume"), cols)
    add_panel(fig, 0, cols, times, [
        ("Dry mass", dry_biomass, COLORS["cells"]),
        ("Wet mass", dry_biomass * wet_cell_mass / dry_cell_mass, COLORS["feed"]),
    ], "kg")
    add_panel(fig, 1, cols, times, [("Lost, not harvested", all_lost, COLORS["harvest"])], "kg dry")
    add_panel(fig, 2, cols, times, [
        ("Harvest", all_volume, COLORS["harvest"]),
        ("Permeate", all_permeate, COLORS["permeate"]),
    ], "L")
    return _finish_campaign(fig, "Cumulative harvest and losses", sim_data, batch_ends, layout_kwargs)


def plot_simulation_cumulative_medium_use(
    source: Union['CellCultureSimulation', 'SimulationData'],
    max_batches: Optional[int] = None,
    layout_kwargs: Optional[Dict] = None,
) -> go.Figure:
    """Plot cumulative batch medium, feed medium, base, and acid solution.

    The areas are stacked, so the top edge is the total inlet volume: the sum of
    the stored increments ``BatchData.batch_medium_in``,
    ``BatchData.feed_medium_in``, ``BatchData.base_in``, and
    ``BatchData.acid_in``. Base and acid are shown separately because pH control
    adds them, not the culture medium. A stream that stays at zero is left out.
    
    Parameters
    ----------
    source : CellCultureSimulation or SimulationData
        Simulation results to visualize.
    max_batches : int, optional
        Maximum number of leading batches to include. If ``None``, include all
        available batches.
    layout_kwargs : dict, optional
        Keyword arguments that override the default Plotly layout.
    Returns
    -------
    plotly.graph_objects.Figure
        Stacked-area figure of cumulative inlet volumes in L.
        
    Examples
    --------
    >>> from animakinetica.analysis.process_visualization import plot_simulation_cumulative_medium_use
    >>> fig = plot_simulation_cumulative_medium_use(sim, max_batches=10)
    >>> fig.show()
    """
    # Get simulation data
    sim_data = get_simulation_data(source)
    
    n_batches = len(sim_data.batches) if max_batches is None else min(max_batches, len(sim_data.batches))
    
    # Build continuous time series across all batches
    batch_ends = []
    all_times = []
    all_batch_medium = []
    all_feed_medium = []
    all_base_medium = []
    all_total_medium = []
    
    t_offset = 0
    cumul_batch_offset = 0
    cumul_feed_offset = 0
    cumul_base_offset = 0
    all_acid = []
    cumul_acid_offset = 0.0
    
    for batch_idx in range(n_batches):
        batch = sim_data.batches[batch_idx]
        
        # Get time points and adjust for offset
        t_batch = np.asarray(batch.t_points, dtype=float) + t_offset
        
        # Get incremental medium use arrays and cumsum to get cumulative time-series
        batch_medium = np.cumsum(np.asarray(batch.batch_medium_in, dtype=float)) + cumul_batch_offset
        feed_medium = np.cumsum(np.asarray(batch.feed_medium_in, dtype=float)) + cumul_feed_offset
        base_medium_raw = batch.base_in if batch.base_in is not None else np.zeros_like(batch.t_points, dtype=float)
        base_medium = np.cumsum(np.asarray(base_medium_raw, dtype=float)) + cumul_base_offset
        acid_raw = getattr(batch, "acid_in", None)
        if acid_raw is None:
            acid_raw = np.zeros_like(batch.t_points, dtype=float)
        acid = np.cumsum(np.asarray(acid_raw, dtype=float)) + cumul_acid_offset
        total_medium = batch_medium + feed_medium + base_medium + acid
        all_acid.extend(acid)
        cumul_acid_offset = acid[-1]
        
        # Append to overall arrays
        all_times.extend(t_batch)
        all_batch_medium.extend(batch_medium)
        all_feed_medium.extend(feed_medium)
        all_base_medium.extend(base_medium)
        all_total_medium.extend(total_medium)
        
        # Update offsets for next batch (sum of incremental = batch total)
        t_offset = t_batch[-1]
        batch_ends.append(t_offset)
        cumul_batch_offset = batch_medium[-1]
        cumul_feed_offset = feed_medium[-1]
        cumul_base_offset = base_medium[-1]
    
    fig = panel_grid(("Inlet volume",), 1)
    fig.update_layout(width=1000)
    streams = [
        ("Batch medium", all_batch_medium, COLORS["batch_medium"]),
        ("Feed medium", all_feed_medium, COLORS["feed"]),
        ("Base solution", all_base_medium, COLORS["base"]),
        ("Acid solution", all_acid, COLORS["acid"]),
    ]
    for name, values, color in streams:
        if np.any(values):
            fig.add_trace(go.Scatter(
                x=all_times, y=values, mode='lines', name=name, stackgroup='inlet',
                line=dict(width=0), fillcolor=color,
                hovertemplate=f"{name}: %{{y:.4g}} L<extra></extra>",
            ))
    fig.add_trace(go.Scatter(
        x=all_times, y=all_total_medium, mode='lines', name='Total',
        line=dict(color=COLORS["volume"], width=2),
        hovertemplate="Total: %{y:.4g} L<extra></extra>",
    ))
    fig.update_yaxes(title_text="L", rangemode="tozero")
    fig.update_layout(legend=dict(orientation="h", x=0, y=1, xanchor="left",
                                  yanchor="bottom", font=dict(size=11)))
    return _finish_campaign(fig, "Cumulative medium use", sim_data, batch_ends, layout_kwargs)


def plot_simulation_cumulative_base_use(
    source: Union['CellCultureSimulation', 'SimulationData'],
    max_batches: Optional[int] = None,
    layout_kwargs: Optional[Dict] = None,
) -> go.Figure:
    r"""Plot cumulative base-solution addition for pH control.

    The plot uses incremental ``BatchData.base_in`` values when present. For
    legacy results without that array, it estimates volume increments from the
    trapezoidal average of ``BatchData.D_base_list`` and reactor volume:
    $D_{base} V \Delta t$.
    
    Parameters
    ----------
    source : CellCultureSimulation or SimulationData
        Simulation results to visualize.
    max_batches : int, optional
        Maximum number of leading batches to include. If ``None``, include all
        available batches.
    layout_kwargs : dict, optional
        Keyword arguments that override the default Plotly layout.
    Returns
    -------
    plotly.graph_objects.Figure
        Figure containing the cumulative base-solution volume in L.
        
    Examples
    --------
    >>> from animakinetica.core.simulation import CellCultureSimulation
    >>> from animakinetica.analysis.process_visualization import plot_simulation_cumulative_base_use
    >>> sim = CellCultureSimulation(params, Kinetics.EXCESS, OperatingMode.FEDBATCH)
    >>> sim.run_simulation(number_of_batches=10)
    >>> fig = plot_simulation_cumulative_base_use(sim, max_batches=5)
    >>> fig.show()
    """
    # Get simulation data
    sim_data = get_simulation_data(source)
    
    n_batches = len(sim_data.batches) if max_batches is None else min(max_batches, len(sim_data.batches))
    
    # Build continuous time series across all batches
    batch_ends = []
    all_times = []
    all_base_use = []
    
    t_offset = 0
    cumul_base_offset = 0
    
    for batch_idx in range(n_batches):
        batch = sim_data.batches[batch_idx]
        
        # Get time points and adjust for offset
        t = np.asarray(batch.t_points, dtype=float)
        t_batch = t + t_offset

        if batch.base_in is not None:
            base_cumul_batch = np.cumsum(np.asarray(batch.base_in, dtype=float)) + cumul_base_offset
        else:
            if batch.D_base_list is None:
                raise ValueError("Base medium use data not available for all batches")
            V = np.asarray(batch.y_points[5], dtype=float)
            D_base = np.asarray(batch.D_base_list, dtype=float)
            dt = np.diff(t)
            D_base_avg = (D_base[:-1] + D_base[1:]) / 2
            V_avg = (V[:-1] + V[1:]) / 2
            base_increments = D_base_avg * V_avg * dt
            base_cumul_batch = np.zeros(len(t))
            base_cumul_batch[1:] = np.cumsum(base_increments)
            base_cumul_batch = base_cumul_batch + cumul_base_offset
        
        # Append to overall arrays
        all_times.extend(t_batch)
        all_base_use.extend(base_cumul_batch)
        
        # Update offsets for next batch
        t_offset = t_batch[-1]
        batch_ends.append(t_offset)
        cumul_base_offset = base_cumul_batch[-1]
    
    fig = panel_grid(("Base solution",), 1)
    fig.update_layout(width=1000)
    add_panel(fig, 0, 1, np.asarray(all_times),
              [("Base solution", all_base_use, COLORS["base"])], "L")
    if not np.any(all_base_use):
        add_note(fig, "No base was added.")
    return _finish_campaign(fig, "Cumulative base use", sim_data, batch_ends, layout_kwargs)


def plot_simulation_cumulative_heat(
    source: Union['CellCultureSimulation', 'SimulationData'],
    max_batches: Optional[int] = None,
    layout_kwargs: Optional[Dict] = None,
) -> go.Figure:
    """Plot the cumulative metabolic heat released over the batch sequence.

    The curve accumulates the incremental ``BatchData.heat_generated`` values
    and is shown in MJ. It is the heat the culture releases, which a cooling
    system has to remove; it excludes mixing and sparging.

    Parameters
    ----------
    source : CellCultureSimulation or SimulationData
        Simulation results to visualize.
    max_batches : int, optional
        Maximum number of leading batches to include. If ``None``, include all
        available batches.
    layout_kwargs : dict, optional
        Keyword arguments that override the default Plotly layout.

    Returns
    -------
    plotly.graph_objects.Figure
        Figure containing the cumulative heat in MJ.

    Raises
    ------
    ValueError
        If no selected batch stores the heat released.

    Examples
    --------
    >>> fig = plot_simulation_cumulative_heat(sim, max_batches=5)
    >>> fig.show()
    """
    sim_data = get_simulation_data(source)
    n_batches = len(sim_data.batches) if max_batches is None else min(max_batches, len(sim_data.batches))

    all_times, all_heat, batch_ends = [], [], []
    t_offset = cumulative_offset = 0.0
    for batch in sim_data.batches[:n_batches]:
        if batch.heat_generated is None:
            raise ValueError("Heat data not available for all batches")
        t_batch = np.asarray(batch.t_points, dtype=float) + t_offset
        # Stored in kJ per time step.
        heat_batch = np.cumsum(np.asarray(batch.heat_generated, dtype=float)) / 1000 + cumulative_offset
        all_times.extend(t_batch)
        all_heat.extend(heat_batch)
        t_offset = t_batch[-1]
        batch_ends.append(t_offset)
        cumulative_offset = heat_batch[-1]

    fig = panel_grid(("Heat released",), 1)
    fig.update_layout(width=1000)
    add_panel(fig, 0, 1, np.asarray(all_times), [("Heat", all_heat, COLORS["heat"])], "MJ")
    return _finish_campaign(fig, "Cumulative heat released", sim_data, batch_ends, layout_kwargs)


# (label, BatchData field prefix)
_BALANCE_COMPOUNDS = [
    ("Glucose", "glucose"),
    ("Glutamine", "glutamine"),
    ("Amino acids", "AA"),
    ("Lactate", "lactate"),
    ("Ammonium", "ammonium"),
    ("Oxygen", "oxygen"),
    ("Inorganic carbon", "CT"),
]

# Here color tells the three amounts apart, because the compound is on the axis.
_BALANCE_COLORS = {"In": COLORS["feed"], "Out": COLORS["lactate"], "Net": COLORS["cells"]}


def plot_simulation_balances(
    source: Union['CellCultureSimulation', 'SimulationData'],
    max_batches: Optional[int] = None,
    layout_kwargs: Optional[Dict] = None,
) -> go.Figure:
    """Plot how much of each compound entered, left, and was turned over.

    The stored boundary increments are summed over the selected batches. "In"
    counts the batch medium, the feed, and oxygen transferred into the liquid;
    "Out" counts every outlet stream, including what leaves unused; "Net" is
    the difference, negative when the culture consumed the compound and
    positive when it produced it.
    Metabolic water has a net amount only.

    Parameters
    ----------
    source : CellCultureSimulation or SimulationData
        Simulation results to visualize.
    max_batches : int, optional
        Maximum number of leading batches to include. If ``None``, include all
        available batches.
    layout_kwargs : dict, optional
        Keyword arguments that override the default Plotly layout.

    Returns
    -------
    plotly.graph_objects.Figure
        Grouped bar figure of the inlet, outlet, and net amounts in mol.

    Raises
    ------
    ValueError
        If no selected batch stores the boundary amounts.

    Examples
    --------
    >>> fig = plot_simulation_balances(sim.data)
    >>> fig.show()
    """
    sim_data = get_simulation_data(source)
    n_batches = len(sim_data.batches) if max_batches is None else min(max_batches, len(sim_data.batches))
    batches = sim_data.batches[:n_batches]

    def total(prefix: str, suffix: str) -> Optional[float]:
        amounts = [getattr(batch, f"{prefix}_{suffix}", None) for batch in batches]
        if any(amount is None for amount in amounts):
            return None
        # Stored as increments in mmol; shown in mol.
        return float(sum(np.sum(np.asarray(a, dtype=float)) for a in amounts)) / 1000

    compounds = [(label, [total(prefix, s) for s in ("in", "out", "net")])
                 for label, prefix in _BALANCE_COMPOUNDS]
    compounds = [c for c in compounds if None not in c[1]]
    # Metabolic water has no inlet or outlet record, only what the cells made.
    water = total("water", "produced")
    if compounds and water is not None:
        compounds.append(("Water (metabolic)", [None, None, water]))
    if not compounds:
        raise ValueError(
            "Boundary amounts are not available. Run the simulation with "
            "store_batches=True."
        )

    fig = go.Figure()
    for name, values in zip(("In", "Out", "Net"), zip(*[amounts for _, amounts in compounds])):
        fig.add_trace(go.Bar(
            x=[label for label, _ in compounds], y=list(values), name=name,
            marker=dict(color=_BALANCE_COLORS[name], line=dict(width=0)),
            hovertemplate=f"{name}: %{{y:.4g}} mol<extra></extra>",
        ))
    fig.update_layout(
        barmode="group", bargap=0.35, height=520, width=1000,
        yaxis_title="mol", legend=dict(orientation="h", x=0, y=1,
                                       xanchor="left", yanchor="bottom"),
        margin=dict(l=60, r=20, t=135, b=55),
    )
    return finish(
        fig, f"Balances: {getattr(sim_data, 'simulation_type', 'Simulation')}",
        "Net is out minus in: negative was consumed, positive was produced",
        layout_kwargs,
    )


def plot_simulation_profiles(
    source: Union['CellCultureSimulation', 'SimulationData'],
    max_batches: int = 1,
    layout_kwargs: Optional[Dict] = None,
) -> List[go.Figure]:
    """Return available state and controller profiles over campaign time.

    The function creates a separate figure for each available variable: viable
    cell density, glucose, glutamine, lactate, ammonia, total amino acids,
    dissolved oxygen, total dissolved carbon, pH, dissolved CO2, osmolality,
    and sodium concentration. pH is calculated from the hydrogen-ion state as
    ``-log10(C_H)``. Dissolved CO2 and osmolality require ``BatchData`` trace
    arrays and are omitted if no selected batch contains the required data. The
    variable name is stored in ``figure.layout.meta``, so callers can select a
    profile by name.

    Logical batches are shifted onto a common elapsed campaign-time axis, with a
    break in the line and a dotted marker at each batch end. This preserves discontinuities between batches rather
    than implying that process states are continuous across reinoculation.
    Dotted lines mark the batch ends. The variable name is stored in
    ``figure.layout.meta`` so that callers can select a profile by name.
    
    Parameters
    ----------
    source : CellCultureSimulation or SimulationData
        Simulation results to visualize.
    max_batches : int, optional
        Maximum number of leading batches to include. Defaults to ``1``. If
        ``None``, include all available batches.
    layout_kwargs : dict, optional
        Keyword arguments that override the default Plotly layout of every
        returned figure.
    Returns
    -------
    list of plotly.graph_objects.Figure
        Figures in this order when data are available: cell density, glucose,
        glutamine, lactate, ammonia, amino acids, dissolved oxygen, total
        dissolved carbon, pH, dissolved CO2, osmolality, and sodium.
        
    Examples
    --------
    >>> from animakinetica.analysis.process_visualization import plot_simulation_profiles
    >>> figs = plot_simulation_profiles(sim, max_batches=5)
    >>> figs[0].show()  # Cell density
    >>> figs[1].show()  # Glucose
    >>> figs[5].show()  # Amino acids
    >>> figs[8].show()  # pH
    >>> figs[10].show()  # Osmolality
    >>> figs[11].show()  # Na⁺ concentration
    """
    # Get simulation data
    sim_data = get_simulation_data(source)
    
    n_batches = len(sim_data.batches) if max_batches is None else min(max_batches, len(sim_data.batches))
    batches = sim_data.batches[:n_batches]

    def state(index):
        return lambda batch: np.asarray(batch.y_points[index], dtype=float)

    def trace(name):
        def values(batch):
            data = getattr(batch, name, None)
            return np.asarray(data, dtype=float) if has_trace(data) else None
        return values

    def ph(batch):
        return -np.log10(np.maximum(np.asarray(batch.y_points[8], dtype=float), 1e-14))

    # (name, unit, values per batch, color, smallest axis span, start at zero)
    configs = [
        ("Cell density", "10⁹ cells/L", lambda b: state(0)(b) / 1e9, "cells", 0, True),
        ("Glucose", "mmol/L", state(1), "glucose", 0, True),
        ("Glutamine", "mmol/L", state(2), "glutamine", 0, True),
        ("Lactate", "mmol/L", state(3), "lactate", 0, True),
        ("Ammonia", "mmol/L", state(4), "ammonia", 0, True),
        ("Amino acids", "mmol/L", state(10), "amino_acids", 0, True),
        ("Dissolved O₂", "mmol/L", state(6), "oxygen", 0.02, True),
        ("Total dissolved carbon", "mmol/L", state(7), "co2", 0, True),
        ("pH", "pH", ph, "control", 0.4, False),
        ("Dissolved CO₂", "mmol/L", trace("C_CO2_list"), "co2", 0, True),
        ("Osmolality", "mOsm/kg", trace("osm_list"), "osmolality", 40, False),
        ("Added Na⁺ from base", "mmol/L", state(9), "base", 1.0, True),
    ]

    figures = []
    for name, unit, values_of, color, min_span, zero_floor in configs:
        # A NaN between batches breaks the line at reinoculation.
        times, values, ends, offset = [], [], [], 0.0
        available = False
        for batch in batches:
            t = np.asarray(batch.t_points, dtype=float) + offset
            data = values_of(batch)
            offset = float(t[-1])
            ends.append(offset)
            if data is None:
                continue
            available = True
            times.extend([*t, offset])
            values.extend([*data, np.nan])
        if not available:
            continue

        fig = panel_grid((name,), 1)
        fig.update_layout(width=1000, meta=name)
        add_panel(fig, 0, 1, np.asarray(times), [(name, values, COLORS[color])], unit,
                  min_span=min_span, zero_floor=zero_floor,
                  fmt=".2f" if name == "pH" else ".4g")
        if name == "Cell density":
            add_cell_mass_hover(fig, sim_data)
        figures.append(_finish_campaign(fig, name, sim_data, ends, layout_kwargs))

    return figures
