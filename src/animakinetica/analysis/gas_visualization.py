"""Visualize gas-transfer, gas-control, and hydrodynamic simulation results.

This module provides Plotly figures for the gas-control histories stored in
:class:`~animakinetica.core.simulation_data.BatchData` and for gas use
integrated across batches in
:class:`~animakinetica.core.simulation_data.SimulationData`. The batch-level
figure includes dissolved oxygen (DO), oxygen transfer against the demand of
the culture, kLa, agitation speed, gas flow, inlet oxygen mole fraction, power
input per liquid volume, superficial gas velocity, and heat production.

Detailed gas-control histories are available only when the simulation was run
with ``store_batches=True``. Gas flow is reported in vvh (gas volume per
liquid volume per hour); cumulative gas use is calculated from this flow and
the simulated liquid volume, then displayed in m³.
"""

# Imports
import numpy as np
import plotly.graph_objects as go
from typing import Optional, Dict, Union, TYPE_CHECKING

from animakinetica.analysis._plot_style import (
    BATCH_BOUNDARY_KEY,
    COLORS,
    add_batch_boundaries,
    add_panel,
    add_phases,
    finish,
    get_parameter_float,
    get_phases,
    has_trace,
    panel_grid,
)
from animakinetica.analysis._visualization_utils import get_batch_data, get_simulation_data

if TYPE_CHECKING:
    from animakinetica.core.simulation import CellCultureSimulation
    from animakinetica.core.simulation_data import SimulationData, BatchData
else:
    from animakinetica.core.simulation_data import BatchData

# Module metadata
__version__ = "1.1.0"

__all__ = [
    "plot_batch_gas_transfer",
    "plot_simulation_cumulative_gas_use",
]


def plot_batch_gas_transfer(
    source: Union['CellCultureSimulation', 'SimulationData', 'BatchData'],
    batch_number: int = 1,
    layout_kwargs: Optional[Dict] = None
) -> go.Figure:
    """Plot oxygen supply, mixing, and heat production for one logical batch.

    The oxygen-transfer panel compares the transfer rate with the demand of the
    culture, which is the specific uptake rate times the cell density. Panels
    whose traces were not stored are left out.

    Parameters
    ----------
    source : CellCultureSimulation, SimulationData, or BatchData
        Simulation result source. A
        :class:`~animakinetica.core.simulation.CellCultureSimulation` is
        resolved through its ``data`` attribute. When ``source`` is a
        :class:`~animakinetica.core.simulation_data.BatchData`,
        ``batch_number`` is ignored.
    batch_number : int, optional
        One-based logical-batch identifier to plot. Default is ``1``.
    layout_kwargs : dict, optional
        Keyword arguments merged into the default
        :meth:`plotly.graph_objects.Figure.update_layout` configuration.

    Returns
    -------
    plotly.graph_objects.Figure
        Figure with up to nine panels of oxygen, mixing, and heat profiles.

    Raises
    ------
    TypeError
        If ``source`` is not a supported simulation-result object.
    ValueError
        If the requested batch is absent or its required gas-control histories
        (``Fg_list`` or ``y_O2_list``) are unavailable.

    Notes
    -----
    Gas-control histories are not retained for simulations run with
    ``store_batches=False``. Units are mmol/L for DO, mmol/L/h for oxygen
    transfer, 1/h for kLa, rpm for agitation, vvh for gas flow, W/m³ for power
    input per volume, and kJ/L/h for heat. Superficial gas velocity is stored
    in m/s and shown in mm/s; O₂ in the inlet gas is shown in mol%.

    Examples
    --------
    >>> from animakinetica.core.simulation import CellCultureSimulation
    >>> from animakinetica.analysis.gas_visualization import plot_batch_gas_transfer
    >>> sim = CellCultureSimulation(params)
    >>> sim.run_simulation()
    >>> fig = plot_batch_gas_transfer(sim, batch_number=1)
    >>> fig.show()
    """
    batch = get_batch_data(source, batch_number)
    if batch is None:
        raise ValueError(f"Batch {batch_number} not found")
    # N is zero throughout in reactors without a stirrer, so it is not required.
    if not all(has_trace(v) for v in (batch.Fg_list, batch.y_O2_list)):
        raise ValueError(f"Gas transfer data not available for batch {batch_number}")

    t = np.asarray(batch.t_points, dtype=float)
    velocity = None if batch.v_s_list is None else 1000 * np.asarray(batch.v_s_list, dtype=float)
    density = np.asarray(batch.y_points[0], dtype=float)
    demand = None if not has_trace(batch.q_O2_list) else density * np.asarray(batch.q_O2_list, dtype=float)
    control = COLORS["control"]
    setpoint = get_parameter_float(source, "reactor.DO_setpoint")

    # (title, series, unit, further arguments)
    panels = [
        ("Dissolved oxygen", [("Dissolved O₂", batch.y_points[6], COLORS["oxygen"])],
         "mmol/L", dict(min_span=2 * (setpoint or 0), reference=("Setpoint", setpoint))),
        ("Oxygen transfer and demand", [
            ("Transfer (OTR)", batch.OTR_list, control),
            ("Demand of the culture", demand, COLORS["oxygen"], {"dash": "dot"}),
        ], "mmol/L/h", {}),
        ("Transfer coefficient kLa", [("kLa", batch.kLa_list, control)], "1/h", {}),
        ("Stirring speed", [("Stirring speed", batch.N_list, control)], "rpm", {}),
        ("Power input", [("Power input", batch.P_over_V_list, control)], "W/m³", {}),
        ("Gas flow rate", [("Gas flow", batch.Fg_list, control)], "L gas/L/h", {}),
        ("O₂ in inlet gas",
         [("Inlet O₂", 100 * np.asarray(batch.y_O2_list, dtype=float), COLORS["oxygen"])],
         "mol%", {}),
        ("Superficial gas velocity", [("Gas velocity", velocity, control)], "mm/s", {}),
        ("Heat production", [("Heat", batch.heat_rate_list, COLORS["heat"])], "kJ/L/h", {}),
    ]
    panels = [p for p in panels if any(has_trace(values) for _, values, *_ in p[1])]

    cols = 3
    fig = panel_grid([title for title, *_ in panels], cols)
    for i, (_, series, unit, options) in enumerate(panels):
        add_panel(fig, i, cols, t, series, unit, **options)
    key = add_phases(fig, get_phases(source, batch))
    return finish(fig, f"Batch {batch.batch_number}: oxygen, mixing and heat", key, layout_kwargs)


def plot_simulation_cumulative_gas_use(
    source: Union['CellCultureSimulation', 'SimulationData'],
    max_batches: Optional[int] = None,
    layout_kwargs: Optional[Dict] = None
) -> go.Figure:
    """Plot cumulative inlet-gas use over selected logical batches.

    For each batch, gas use is integrated with the trapezoidal rule from the
    gas-flow history and liquid-volume trajectory. Individual batch time axes
    are concatenated so the returned trace is continuous in cumulative gas
    volume.

    Parameters
    ----------
    source : CellCultureSimulation or SimulationData
        Simulation result source. A
        :class:`~animakinetica.core.simulation.CellCultureSimulation` is
        resolved through its ``data`` attribute.
    max_batches : int, optional
        Maximum number of leading batches to include. If ``None``, includes
        every batch in the simulation. Default is ``None``.
    layout_kwargs : dict, optional
        Keyword arguments merged into the default
        :meth:`plotly.graph_objects.Figure.update_layout` configuration.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure of cumulative inlet-gas volume in m³ versus
        concatenated simulated time in h.

    Raises
    ------
    TypeError
        If ``source`` is not a
        :class:`~animakinetica.core.simulation.CellCultureSimulation` or
        :class:`~animakinetica.core.simulation_data.SimulationData` instance.
    ValueError
        If gas-flow history is unavailable for a selected batch.

    Notes
    -----
    At each integration interval, the gas volume is calculated as
    ``mean(Fg) * mean(V) * dt``, where ``Fg`` is in vvh, ``V`` is in L, and
    ``dt`` is in h. The resulting volume in L is converted to m³. The plot
    includes inlet-gas volume only; it is not a gas-component material balance.

    Examples
    --------
    >>> from animakinetica.core.simulation import CellCultureSimulation
    >>> from animakinetica.analysis.gas_visualization import plot_simulation_cumulative_gas_use
    >>> sim = CellCultureSimulation(params)
    >>> sim.run_simulation(number_of_batches=10)
    >>> fig = plot_simulation_cumulative_gas_use(sim, max_batches=5)
    >>> fig.show()
    """
    # Get simulation data
    sim_data = get_simulation_data(source)
    
    n_batches = len(sim_data.batches) if max_batches is None else min(max_batches, len(sim_data.batches))
    
    # Build continuous time series across all batches
    all_times = []
    all_gas_use = []
    
    t_offset = 0
    cumul_gas_offset = 0
    batch_ends = []
    
    for batch_idx in range(n_batches):
        batch = sim_data.batches[batch_idx]
        
        # Check if gas data is available
        if batch.Fg_list is None:
            raise ValueError("Gas flow rate data not available for all batches")
        
        # Get time points and adjust for offset
        t = np.asarray(batch.t_points, dtype=float)
        t_batch = t + t_offset
        
        # Calculate cumulative gas use at each timepoint within batch
        # Fg is in vvh (volume per volume per hour)
        # V is in L, dt is in hours
        V = np.asarray(batch.y_points[5], dtype=float)  # Volume in L
        Fg = np.asarray(batch.Fg_list, dtype=float)  # vvh
        
        # Calculate incremental gas use between timepoints
        dt = np.diff(t)  # h
        Fg_avg = (Fg[:-1] + Fg[1:]) / 2
        V_avg = (V[:-1] + V[1:]) / 2
        gas_increments = Fg_avg * V_avg * dt  # L
        
        # Create cumulative array for this batch
        gas_cumul_batch = np.zeros(len(t))
        gas_cumul_batch[1:] = np.cumsum(gas_increments)
        
        # Convert to m³ for more readable units (1 m³ = 1000 L)
        gas_cumul_batch = gas_cumul_batch / 1000 + cumul_gas_offset
        
        # Append to overall arrays
        all_times.extend(t_batch)
        all_gas_use.extend(gas_cumul_batch)
        
        # Update offsets for next batch
        t_offset = t_batch[-1]
        batch_ends.append(t_offset)
        cumul_gas_offset = gas_cumul_batch[-1]
    
    fig = panel_grid(("Inlet gas volume",), 1)
    add_panel(fig, 0, 1, np.asarray(all_times),
              [("Inlet gas", all_gas_use, COLORS["control"])], "m³")
    add_batch_boundaries(fig, batch_ends)
    return finish(fig, f"Cumulative gas use: {sim_data.simulation_type}",
                  BATCH_BOUNDARY_KEY if n_batches > 1 else "",
                  {"width": 1000, **(layout_kwargs or {})})
