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
    has_trace,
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
    "plot_excess_kinetic_rates",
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


# Compound, rate used by the model, and the empirical components behind it.
_EXCESS_PANELS = (
    ("Glucose", "q_Glc_list", "glucose", (
        ("Growth (anabolic)", "q_Glc_ana_list", "control"),
        ("Limited catabolism", "q_Glc_cat_lim_list", "batch_medium"),
        ("Excess", "q_Glc_exc_list", "lactate"),
    )),
    ("Glutamine", "q_Gln_list", "glutamine", (
        ("Excess", "q_Gln_exc_list", "lactate"),
    )),
    ("Lactate", "q_Lac_list", "combined", (
        ("Limited", "q_Lac_lim_list", "batch_medium"),
        ("Excess", "q_Lac_exc_list", "lactate"),
    )),
)


def plot_excess_kinetic_rates(
    source: Union['CellCultureSimulation', 'SimulationData', 'BatchData'],
    batch_number: int = 1,
    layout_kwargs: Optional[Dict] = None
) -> go.Figure:
    """Plot the empirical excess-kinetics rates beside the rates the model used.

    The excess kinetic model fits growth, limited, and excess rates to
    concentrations. It uses them to set the catabolic yield ratios; the
    stoichiometry then decides the actual uptake rates. The components
    therefore need not add up to the rate the model used.

    Parameters
    ----------
    source : CellCultureSimulation, SimulationData, or BatchData
        Simulation results to visualize.
    batch_number : int, default=1
        One-based batch identifier. Ignored for a ``BatchData`` source.
    layout_kwargs : dict, optional
        Keyword arguments that override the default Plotly layout.

    Returns
    -------
    plotly.graph_objects.Figure
        Glucose, glutamine, and lactate panels in pmol/cell/h.

    Raises
    ------
    ValueError
        If the batch holds no excess-kinetics components, for example because
        it was simulated with another kinetic model.
    """
    batch = get_batch_data(source, batch_number)
    names = [field for *_, parts in _EXCESS_PANELS for _, field, _ in parts]
    if batch is None or not any(has_trace(getattr(batch, n, None)) for n in names):
        raise ValueError(
            "No excess-kinetics rates recorded. They need Kinetics.EXCESS and "
            "store_batches=True."
        )

    cols = 3
    fig = panel_grid([title for title, *_ in _EXCESS_PANELS], cols)
    for index, (_, total, color, parts) in enumerate(_EXCESS_PANELS):
        series = [("Used by the model", getattr(batch, total), COLORS[color])]
        series += [(label, getattr(batch, field), COLORS[part], {"dash": "dash"})
                   for label, field, part in parts]
        # Stored in mmol/cell/h; 1 mmol is 1e9 pmol.
        series = [(label, np.asarray(v, dtype=float) * 1e9, *rest)
                  for label, v, *rest in series]
        add_panel(fig, index, cols, batch.t_points, series, "pmol/cell/h",
                  hide_zero=True)
    key = add_phases(fig, get_phases(source, batch))
    subtitle = "Dashed rates set the catabolic ratios and need not add up to the solid line"
    return finish(
        fig, f"Batch {batch.batch_number}: excess kinetics",
        f"{subtitle}<br>{key}" if key else subtitle, layout_kwargs,
    )

