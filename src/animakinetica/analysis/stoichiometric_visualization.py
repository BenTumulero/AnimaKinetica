"""Plot stoichiometric yield-coefficient histories for a simulated batch.

The :func:`plot_stoichiometric_yields` function visualizes the seven yield
coefficients recorded from
:class:`~animakinetica.models.stoichiometry.StoichiometricModel` during ODE
integration. It accepts a completed
:class:`~animakinetica.core.simulation.CellCultureSimulation`, its
:class:`~animakinetica.core.simulation_data.SimulationData`, or an individual
:class:`~animakinetica.core.simulation_data.BatchData` instance.

Yield histories are available only when detailed batch logging is enabled.
Run :meth:`~animakinetica.core.simulation.CellCultureSimulation.run_simulation`
with stored batch data; summary-only evaluations do not retain these
traces. Batch identifiers are one-based unless ``source`` is already a
``BatchData`` instance.
"""

from typing import Optional, Dict, Union, TYPE_CHECKING

import numpy as np
import plotly.graph_objects as go

from animakinetica.analysis._plot_style import (
    COLORS,
    add_panel,
    add_phases,
    finish,
    get_phases,
    panel_grid,
)
from animakinetica.analysis._visualization_utils import get_batch_data

if TYPE_CHECKING:
    from animakinetica.core.simulation import CellCultureSimulation
    from animakinetica.core.simulation_data import SimulationData, BatchData

__version__ = "1.0.0"

__all__ = [
    "plot_stoichiometric_yields",
]


def plot_stoichiometric_yields(
    source: Union['CellCultureSimulation', 'SimulationData', 'BatchData'],
    batch_number: int = 1,
    layout_kwargs: Optional[Dict] = None
) -> go.Figure:
    """Plot the seven recorded stoichiometric yield coefficients for one batch.

    The figure contains ``Y_Glc/X``, ``Y_Lac/Glc``, ``Y_Gln/Glc``,
    ``Y_O2/Glc``, ``Y_CO2/Glc``, ``Y_AA/Glc``, and ``Y_Amm/Gln``. The data are
    read from the corresponding
    :class:`~animakinetica.core.simulation_data.BatchData` ``*_list`` fields,
    which are interpolated onto the accepted ODE-solver time points.

    Parameters
    ----------
    source : CellCultureSimulation, SimulationData, or BatchData
        Completed simulation, aggregate simulation results, or one batch of
        results. A ``CellCultureSimulation`` is resolved through its
        :attr:`~animakinetica.core.simulation.CellCultureSimulation.data`
        attribute. ``batch_number`` is ignored for a ``BatchData`` instance.
    batch_number : int, default=1
        One-based logical-batch identifier for a simulation or
        ``SimulationData`` source.
    layout_kwargs : dict, optional
        Plotly layout keyword arguments merged into the default layout. Values
        supplied here override the default layout.

    Returns
    -------
    plotly.graph_objects.Figure
        Seven yield time courses, or a table of values when every yield is
        constant during the batch.

    Raises
    ------
    TypeError
        If ``source`` is not a supported simulation-result object.
    ValueError
        If the selected batch does not exist, or if any yield history is
        unavailable. Re-run the simulation with detailed batch logging enabled
        when histories are absent.

    Notes
    -----
    ``Y_Glc/X`` is glucose consumed per dry-cell-mass (DCM) amount;
    all other displayed coefficients are molar ratios indicated by their panel
    labels. For fixed stoichiometry, the trajectories are normally constant.
    Under excess-coupled stoichiometry, they can vary with the kinetic state.
    """
    batch = get_batch_data(source, batch_number)
    if batch is None:
        raise ValueError(f"Batch {batch_number} not found")

    yields = [
        ("Glucose per biomass", batch.Y_Glc_X_list, "mol/mol DCM", COLORS["glucose"]),
        ("Lactate per glucose", batch.Y_Lac_Glc_list, "mol/mol", COLORS["lactate"]),
        ("Glutamine per glucose", batch.Y_Gln_Glc_list, "mol/mol", COLORS["glutamine"]),
        ("O₂ per glucose", batch.Y_O2_Glc_list, "mol/mol", COLORS["oxygen"]),
        ("CO₂ per glucose", batch.Y_CO2_Glc_list, "mol/mol", COLORS["co2"]),
        ("Amino acids per glucose", batch.Y_AA_Glc_list, "mol/mol", COLORS["amino_acids"]),
        ("Ammonia per glutamine", batch.Y_Amm_Gln_list, "mol/mol", COLORS["ammonia"]),
    ]
    missing = [name for name, values, *_ in yields if values is None or np.size(values) == 0]
    if missing:
        raise ValueError(
            "Missing stoichiometric yield arrays in BatchData: "
            + ", ".join(missing)
            + ". Re-run simulation with detailed logging enabled."
        )
    title = f"Batch {batch.batch_number}: stoichiometric yields"

    if all(np.ptp(values) <= 1e-6 * max(abs(np.mean(values)), 1e-12) for _, values, *_ in yields):
        fig = go.Figure(go.Table(
            columnwidth=[3, 1, 2],
            header=dict(values=["Yield", "Value", "Unit"], align="left"),
            cells=dict(
                values=[
                    [name for name, *_ in yields],
                    [f"{float(np.mean(values)):.4g}" for _, values, *_ in yields],
                    [unit for *_, unit, _ in yields],
                ],
                align="left", height=28,
            ),
        ))
        fig.update_layout(height=400, width=800)
        return finish(fig, title, "Yields are constant during this batch", layout_kwargs)

    cols = 3
    fig = panel_grid([name for name, *_ in yields], cols)
    for i, (name, values, unit, color) in enumerate(yields):
        add_panel(fig, i, cols, batch.t_points, [(name, values, color)], unit)
    key = add_phases(fig, get_phases(source, batch))
    return finish(fig, title, key, layout_kwargs)
