"""Visualize kinetic-model response curves and recorded batch histories.

Model-level functions evaluate an initialized
:class:`~animakinetica.models.kinetics.KineticModel` over selected
concentration ranges. Simulation-level functions plot arrays recorded in one
:class:`~animakinetica.core.simulation_data.BatchData` object. They accept a
:class:`~animakinetica.core.simulation.CellCultureSimulation`, its
:class:`~animakinetica.core.simulation_data.SimulationData`, or ``BatchData``
directly. Batch identifiers are one-based unless a ``BatchData`` object is
provided.

Simulation-level plots require detailed histories. Run the simulation with
``store_batches=True`` (the default); summary-only evaluations omit
the kinetic trace arrays used here.

Examples
--------
Create a model-level inhibition plot::

    from animakinetica.analysis.kinetic_visualization import plot_inhibition_profiles
    from animakinetica.core.parameters import SimulationParameters
    from animakinetica.models.kinetics import Kinetics, create_kinetic_model
    from animakinetica.models.stoichiometry import StoichiometricModel

    params = SimulationParameters.load_parameters("base_parameters")
    stoichiometry = StoichiometricModel(params)
    model = create_kinetic_model(Kinetics.STOICHIOMETRIC, params, stoichiometry)
    plot_inhibition_profiles(model).show()

Plot recorded kinetics from a completed simulation::

    from animakinetica.analysis.kinetic_visualization import plot_kinetics

    plot_kinetics(simulation, batch_number=1).show()
"""

# Imports
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Optional, Dict, Tuple, Union, TYPE_CHECKING

from animakinetica.analysis._plot_style import (
    COLORS,
    MUTED,
    add_range_visited,
    add_panel,
    add_phases,
    finish,
    get_parameter_float,
    get_phases,
    has_trace,
    panel_grid,
)
from animakinetica.analysis._visualization_utils import get_batch_data
from animakinetica.analysis.batch_visualization import (
    add_inhibition_factors,
    add_nutrient_factors,
    add_specific_rates,
)

if TYPE_CHECKING:
    from animakinetica.core.simulation import CellCultureSimulation
    from animakinetica.core.simulation_data import SimulationData, BatchData
    
from animakinetica.models.kinetics import KineticModel

# Module metadata
__version__ = "1.1.0"

__all__ = [
    "plot_inhibition_profiles",
    "plot_single_inhibition",
    "plot_nutrient_factors",
    "plot_simulated_NFs",
    "plot_simulated_IFs",
    "plot_kinetic_rates",
    "plot_kinetics",
    "plot_model_response_curves",
]


def _response_model(source) -> KineticModel:
    """Return a kinetic model for the response curves of ``source``.

    A simulation carries its own model. Results carry only the parameters, so
    a model is rebuilt from them; the curves need the kinetic constants alone.
    """
    model = getattr(source, "kinetic_model", None)
    if model is not None:
        return model

    from animakinetica.models.kinetics import Kinetics, create_kinetic_model
    from animakinetica.models.stoichiometry import StoichiometricModel, StoichiometryMode

    parameters = getattr(getattr(source, "data", source), "parameters", None)
    if parameters is None:
        raise ValueError(
            "Response curves need the simulation parameters. Export the "
            "result with include_parameters=True."
        )
    try:
        stoichiometry = StoichiometricModel(parameters, mode=StoichiometryMode.CONSTANT)
    except (AttributeError, TypeError, ValueError):
        # Excess parameter sets carry no catabolic reaction.
        stoichiometry = StoichiometricModel(parameters, mode=StoichiometryMode.EXCESS_COUPLED)
    return create_kinetic_model(Kinetics.STOICHIOMETRIC, parameters, stoichiometry)


def _nutrient_curves(model: KineticModel, n_points: int, visited):
    """Return the Monod response of each nutrient, with its K value.

    A nutrient is usually held far above its half-saturation constant, so the
    curve covers the concentrations the batch reached as well. It then spans
    several orders of magnitude and the panel switches to a logarithmic axis.
    """
    baseline = dict(C_Glc=25.0, C_Gln=4.0, C_AA=100.0, C_O2=0.2)
    for name, key, factor, color, state in (
        ("Glucose", "C_Glc", "NF_glucose", "glucose", 1),
        ("Glutamine", "C_Gln", "NF_glutamine", "glutamine", 2),
        ("Amino acids", "C_AA", "NF_AA", "amino_acids", 10),
        ("O₂", "C_O2", "NF_O2", "oxygen", 6),
    ):
        half_saturation = {"C_Glc": model.K_Glc, "C_Gln": model.K_Gln,
                           "C_AA": model.K_AA, "C_O2": model.K_O2}[key]
        reached = visited(state)
        highest = max(5 * half_saturation, 1.05 * (reached[1] if reached else 0.0))
        logarithmic = highest > 50 * half_saturation
        values = (np.geomspace(half_saturation / 10, highest, n_points) if logarithmic
                  else np.linspace(0.0, highest, n_points))
        factors = np.array([
            model.calculate_nutrient_factors(**{**baseline, key: value})[factor]
            for value in values
        ])
        yield (f"{name}: nutrient factor", values, factors, "mmol/L", color,
               ("K", half_saturation), state, logarithmic)


def _inhibition_curves(model: KineticModel, n_points: int):
    """Return the inhibition response of each inhibitor, with its IC value."""
    baseline = dict(C_Lac=0.0, C_Amm=0.0, C_O2=0.2, C_CO2=10.0,
                    Osm=model.Osm_baseline_inhibition)

    def selected_ic(inhibition_model, ic50, ic100):
        if inhibition_model in ("linear", "power_decay"):
            return ("IC100", ic100)
        if inhibition_model in ("exponential", "hyperbolic"):
            return ("IC50", ic50)
        return None

    entries = [
        ("Lactate", "C_Lac", "IF_lactate", "lactate", 3, model.IC100_Lac,
         selected_ic(model.inhibition_model_Lac, model.IC50_Lac, model.IC100_Lac)),
        ("Ammonia", "C_Amm", "IF_ammonia", "ammonia", 4, model.IC100_Amm,
         selected_ic(model.inhibition_model_Amm, model.IC50_Amm, model.IC100_Amm)),
        ("O₂", "C_O2", "IF_O2", "oxygen", 6, 3 * model.IC50_O2,
         None if model.inhibition_model_O2 == "none" else ("IC50", model.IC50_O2)),
        ("CO₂", "C_CO2", "IF_CO2", "co2", None, model.IC100_CO2,
         None if model.inhibition_model_CO2 == "none" else ("IC100", model.IC100_CO2)),
    ]
    for name, key, factor, color, state, highest, marker in entries:
        values = np.linspace(0.0, float(highest), n_points)
        factors = np.array([
            model.calculate_inhibition_factors(**{**baseline, key: value})[factor]
            for value in values
        ])
        yield (f"{name}: inhibition factor", values, factors, "mmol/L", color,
               marker, state, False)

    # Osmolality inhibits above and below its baseline.
    baseline_osm = model.Osm_baseline_inhibition
    span = model.IC100_Osm_effective
    values = np.linspace(max(0.0, baseline_osm - span), baseline_osm + span, n_points)
    factors = np.array([
        model.calculate_inhibition_factors(**{**baseline, "Osm": value})["IF_osmolality"]
        for value in values
    ])
    marker = selected_ic(model.inhibition_model_Osm, model.IC50_Osm_effective, span)
    if marker is not None and marker[1] is not None:
        marker = (marker[0], baseline_osm + marker[1])
    yield ("Osmolality: inhibition factor", values, factors, "mOsm/kg",
           "osmolality", marker, "osmolality", False)


def plot_model_response_curves(
    source: Union['CellCultureSimulation', 'SimulationData', 'BatchData'],
    batch_number: int = 1,
    n_points: int = 200,
    layout_kwargs: Optional[Dict] = None
) -> go.Figure:
    """Plot how every nutrient and inhibitor acts on growth in this model.

    Each panel varies one compound and holds the others at a reference value,
    so the panels show the model itself rather than the simulated trajectory.
    The shaded band is the range the selected batch visited, which tells
    whether the culture ever reached the part of the curve where the compound
    starts to act. A dashed line marks the half-saturation constant of a
    nutrient or the inhibitory concentration of an inhibitor. A nutrient panel
    switches to a logarithmic axis when the batch stayed far above that
    constant, because the response would otherwise be a vertical step.

    The amino-acid constant is hard-coded at 1e-6 mmol/L, so that factor only
    acts at depletion.

    Parameters
    ----------
    source : CellCultureSimulation, SimulationData, or BatchData
        Result source. A simulation uses its own kinetic model; results carry
        the parameters, from which the model is rebuilt. Bands need stored
        trajectories.
    batch_number : int, default=1
        One-based batch whose visited range is shaded. Ignored when ``source``
        is a ``BatchData`` instance.
    n_points : int, default=200
        Number of points evaluated per curve.
    layout_kwargs : dict, optional
        Keyword arguments that override the default Plotly layout.

    Returns
    -------
    plotly.graph_objects.Figure
        Figure with one panel per nutrient and inhibitor.

    Raises
    ------
    ValueError
        If no kinetic model can be built from ``source``.

    Examples
    --------
    >>> fig = plot_model_response_curves(simulation, batch_number=1)
    >>> fig.show()
    """
    model = _response_model(source)
    batch = get_batch_data(source, batch_number)

    def visited(state):
        return _visited_range(batch, state)

    curves = [*_nutrient_curves(model, n_points, visited),
              *_inhibition_curves(model, n_points)]
    cols = 4
    fig = panel_grid([title for title, *_ in curves], cols)
    for index, (title, values, factors, unit, color, marker, state, logarithmic) in enumerate(curves):
        row, col = index // cols + 1, index % cols + 1
        name = title.split(":")[0]
        add_panel(fig, index, cols, values, [(name, factors, COLORS[color])],
                  "Factor (1 = no effect)", y_range=[0, 1.08], x_title=unit)
        if logarithmic:
            fig.update_xaxes(type="log", row=row, col=col)
        if marker is not None and marker[1] is not None:
            position = float(marker[1])
            fig.add_vline(x=position, row=row, col=col,
                          line=dict(color=MUTED, width=1, dash="dash"))
            # Unlike shapes, annotations on a log axis are placed in decades.
            fig.add_annotation(
                x=np.log10(position) if logarithmic else position, y=1.06,
                text=marker[0], showarrow=False, xanchor="right",
                font=dict(size=11, color=MUTED), row=row, col=col,
            )
        reached = visited(state)
        if reached is not None:
            low = max(reached[0], float(values[0])) if logarithmic else reached[0]
            add_range_visited(fig, index, cols, low, reached[1])

    title = "Response curves of the kinetic model"
    subtitle = ""
    if batch is not None:
        title = f"Batch {batch.batch_number}: response curves of the kinetic model"
        subtitle = "Shaded: the range this batch visited (a thick line if held constant)"
    return finish(fig, title, subtitle, layout_kwargs)


def _visited_range(batch, state) -> Optional[Tuple[float, float]]:
    """Return the lowest and highest value a batch reached for one compound."""
    if batch is None or state is None:
        return None
    if state == "osmolality":
        values = batch.osm_list
    else:
        values = batch.y_points[state]
    if values is None or np.size(values) == 0:
        return None
    values = np.asarray(values, dtype=float)
    return float(np.nanmin(values)), float(np.nanmax(values))


def plot_inhibition_profiles(
    kinetic_model: KineticModel,
    n_points: int = 200,
    show_ic_markers: bool = True,
    title: Optional[str] = None,
    layout_kwargs: Optional[Dict] = None
) -> go.Figure:
    """Plot all inhibitor-response profiles for a kinetic model.

    The figure contains lactate, ammonia, O₂, CO₂, and osmolality panels.
    Each profile varies one input while holding the remaining inputs at the
    reference values implemented by :func:`plot_single_inhibition`.
    
    Parameters
    ----------
    kinetic_model : KineticModel
        Initialized model whose inhibition parameters define the profiles.
    n_points : int, default=200
        Number of evaluation points per profile.
    show_ic_markers : bool, default=True
        Whether to annotate the active model's applicable IC50 or IC100 value.
    title : str, optional
        Figure title. By default, identifies the configured lactate, ammonia,
        and osmolality inhibition models.
    layout_kwargs : dict, optional
        Keyword arguments merged into the Plotly layout.
        
    Returns
    -------
    plotly.graph_objects.Figure
        Figure containing five inhibition-factor profiles.
    """
    # Create subplot layout
    fig = make_subplots(
        rows=2, cols=3,
        vertical_spacing=0.12,
        horizontal_spacing=0.10
    )

    inhibitor_panels = [
        ("lactate", 1, 1),
        ("ammonia", 1, 2),
        ("o2", 1, 3),
        ("co2", 2, 1),
        ("osmolality", 2, 2),
    ]

    for inhibitor, row, col in inhibitor_panels:
        single_fig = plot_single_inhibition(
            kinetic_model=kinetic_model,
            inhibitor=inhibitor,
            n_points=n_points,
            show_ic_markers=show_ic_markers,
            layout_kwargs={"showlegend": False}
        )

        for trace in single_fig.data:
            fig.add_trace(trace, row=row, col=col)

        fig.update_xaxes(title_text=single_fig.layout.xaxis.title.text, row=row, col=col)
        fig.update_yaxes(title_text=single_fig.layout.yaxis.title.text, row=row, col=col)
    

    # Overall layout
    if title is None:
        title = f"Inhibition Factor Profiles<br><sub>Models: Lac={kinetic_model.inhibition_model_Lac}, " \
                f"Amm={kinetic_model.inhibition_model_Amm}, Osm={kinetic_model.inhibition_model_Osm}</sub>"
    
    default_layout = dict(
        title=title,
        title_x=0.5,
        height=700,
        width=1400,
        showlegend=False,
        hovermode='closest',
        template='plotly_white'
    )
    
    if layout_kwargs:
        default_layout.update(layout_kwargs)
    
    fig.update_layout(**default_layout)
    
    # Set all y-axes to [0, 1.1] range
    for row in [1, 2]:
        for col in [1, 2, 3]:
            fig.update_yaxes(range=[0, 1.1], row=row, col=col)
    
    return fig


def plot_single_inhibition(
    kinetic_model: KineticModel,
    inhibitor: str,
    concentration_range: Optional[Tuple[float, float]] = None,
    n_points: int = 200,
    show_ic_markers: bool = True,
    layout_kwargs: Optional[Dict] = None
) -> go.Figure:
    """Plot one inhibitor-response curve for a kinetic model.

    The plotted inhibitor varies over ``concentration_range``. All other
    inputs to :meth:`KineticModel.calculate_inhibition_factors` are held at
    the fixed reference values used by this function. The IC annotation, when
    enabled, reflects the active inhibition-model form.
    
    Parameters
    ----------
    kinetic_model : KineticModel
        Initialized model whose inhibition parameters define the profile.
    inhibitor : str
        Inhibitor to plot: ``"lactate"``, ``"ammonia"``, ``"O2"``,
        ``"CO2"``, or ``"osmolality"``. Case is ignored.
    concentration_range : tuple of (float, float), optional
        Inclusive lower and nominal upper plotting limits. The displayed range
        extends 20% beyond the nominal upper limit for concentration profiles.
        If omitted, a model-specific range is selected.
    n_points : int, default=200
        Number of evaluation points.
    show_ic_markers : bool, default=True
        Whether to annotate the applicable IC50 or IC100 value.
    layout_kwargs : dict, optional
        Keyword arguments merged into the Plotly layout.
        
    Returns
    -------
    plotly.graph_objects.Figure
        Figure containing the selected inhibition-factor profile.

    Raises
    ------
    ValueError
        If ``inhibitor`` is not supported.
    """
    def _get_selected_ic(model_name: str, ic50: Optional[float], ic100: Optional[float]) -> Tuple[Optional[str], Optional[float]]:
        """Return the IC marker that matches the selected inhibition model."""
        if model_name in ["linear", "power_decay"]:
            return "IC100", ic100
        if model_name in ["exponential", "hyperbolic"]:
            return "IC50", ic50
        return None, None

    
    inhibitor = inhibitor.lower()
    selected_ic_type: Optional[str] = None
    selected_ic_value: Optional[float] = None
    ylabel = "Inhibition Factor"
    
    if inhibitor == 'lactate':
        if concentration_range is None:
            concentration_range = (0, kinetic_model.IC100_Lac)
        
        conc = _get_concentration_range(concentration_range[0], concentration_range[1], n_points)
        # Use centralized method with baseline values for other inhibitors
        IF = np.array([
            kinetic_model.calculate_inhibition_factors(
                C_Lac=c, C_Amm=0.0, C_O2=0.2, C_CO2=10.0, Osm=kinetic_model.Osm_baseline_inhibition
            )['IF_lactate'] for c in conc
        ])
        
        xlabel = "Lactate Concentration (mmol/L)"
        ylabel = "Lactate Inhibition Factor"
        title = f"Lactate Inhibition Profile ({kinetic_model.inhibition_model_Lac} model)"
        color = COLORS['lactate']
        selected_ic_type, selected_ic_value = _get_selected_ic(
            kinetic_model.inhibition_model_Lac,
            kinetic_model.IC50_Lac,
            kinetic_model.IC100_Lac
        )
        
    elif inhibitor == 'ammonia':
        if concentration_range is None:
            concentration_range = (0, kinetic_model.IC100_Amm)
        
        conc = _get_concentration_range(concentration_range[0], concentration_range[1], n_points)
        # Use centralized method with baseline values for other inhibitors
        IF = np.array([
            kinetic_model.calculate_inhibition_factors(
                C_Lac=0.0, C_Amm=c, C_O2=0.2, C_CO2=10.0, Osm=kinetic_model.Osm_baseline_inhibition
            )['IF_ammonia'] for c in conc
        ])
        
        xlabel = "Ammonia Concentration (mmol/L)"
        ylabel = "Ammonia Inhibition Factor"
        title = f"Ammonia Inhibition Profile ({kinetic_model.inhibition_model_Amm} model)"
        color = COLORS['ammonia']
        selected_ic_type, selected_ic_value = _get_selected_ic(
            kinetic_model.inhibition_model_Amm,
            kinetic_model.IC50_Amm,
            kinetic_model.IC100_Amm
        )
        
    elif inhibitor in ['o2', 'oxygen']:
        if concentration_range is None:
            concentration_range = (0, kinetic_model.IC50_O2 * 3)
        
        conc = _get_concentration_range(concentration_range[0], concentration_range[1], n_points)
        # Use centralized method with baseline values for other inhibitors
        IF = np.array([
            kinetic_model.calculate_inhibition_factors(
                C_Lac=0.0, C_Amm=0.0, C_O2=c, C_CO2=10.0, Osm=kinetic_model.Osm_baseline_inhibition
            )['IF_O2'] for c in conc
        ])
        
        xlabel = "O₂ Concentration (mmol/L)"
        ylabel = "O₂ Inhibition Factor"
        title = f"O₂ Inhibition Profile (Hypoxia, n={kinetic_model.n_O2})"
        color = COLORS['oxygen']
        if kinetic_model.inhibition_model_O2 == "none":
            title = "O₂ Inhibition Profile (no inhibition)"
        else:
            selected_ic_type, selected_ic_value = 'IC50', kinetic_model.IC50_O2
        
    elif inhibitor in ['co2', 'carbon dioxide']:
        if concentration_range is None:
            concentration_range = (0, kinetic_model.IC100_CO2)
        
        conc = _get_concentration_range(concentration_range[0], concentration_range[1], n_points)
        # Use centralized method with baseline values for other inhibitors
        IF = np.array([
            kinetic_model.calculate_inhibition_factors(
                C_Lac=0.0, C_Amm=0.0, C_O2=0.2, C_CO2=c, Osm=kinetic_model.Osm_baseline_inhibition
            )['IF_CO2'] for c in conc
        ])
        
        xlabel = "CO₂ Concentration (mmol/L)"
        ylabel = "CO₂ Inhibition Factor"
        title = f"CO₂ Inhibition Profile (n={kinetic_model.n_CO2})"
        color = COLORS['co2']
        if kinetic_model.inhibition_model_CO2 == "none":
            title = "CO₂ Inhibition Profile (no inhibition)"
        else:
            selected_ic_type, selected_ic_value = 'IC100', kinetic_model.IC100_CO2
        
    elif inhibitor == 'osmolality':
        Osm_baseline = kinetic_model.Osm_baseline_inhibition
        if concentration_range is None:
            concentration_range = (
                max(0, Osm_baseline - kinetic_model.IC100_Osm_effective),
                Osm_baseline + kinetic_model.IC100_Osm_effective
            )
        
        conc = np.linspace(concentration_range[0], concentration_range[1], n_points)
        # Use centralized method with baseline values for other inhibitors
        IF = np.array([
            kinetic_model.calculate_inhibition_factors(
                C_Lac=0.0, C_Amm=0.0, C_O2=0.2, C_CO2=10.0, Osm=osm
            )['IF_osmolality'] for osm in conc
        ])
        
        xlabel = "Osmolality (mOsm)"
        ylabel = "Osmolality Inhibition Factor"
        title = f"Osmolality Inhibition Profile ({kinetic_model.inhibition_model_Osm} model)"
        color = COLORS['osmolality']
        osm_ic_type, osm_ic_value_effective = _get_selected_ic(
            kinetic_model.inhibition_model_Osm,
            kinetic_model.IC50_Osm_effective,
            kinetic_model.IC100_Osm_effective
        )
        selected_ic_type = osm_ic_type
        selected_ic_value = (
            Osm_baseline + osm_ic_value_effective
            if osm_ic_value_effective is not None else None
        )
    else:
        raise ValueError(f"Unknown inhibitor type: {inhibitor}. Valid options: 'lactate', 'ammonia', 'O2', 'CO2', 'osmolality'")
    
    # Create figure
    fig = go.Figure()
    
    fig.add_trace(
        go.Scatter(x=conc, y=IF, mode='lines',
                   line=dict(color=color, width=3),
                   hovertemplate='%{x:.2f}<br>IF: %{y:.3f}<extra></extra>')
    )
    
    # Add one IC marker matching the active inhibition model
    if show_ic_markers:
        if selected_ic_value is not None and selected_ic_type is not None:
            idx = np.argmin(np.abs(conc - selected_ic_value))
            fig.add_trace(
                go.Scatter(
                    x=[selected_ic_value], y=[IF[idx]],
                    mode='markers+text',
                    marker=dict(size=10, color='red', symbol='circle'),
                    text=[f'{selected_ic_type}: {selected_ic_value:.2f}'],
                    textposition='top left',
                    textfont=dict(size=11, color='red'),
                    hovertemplate=f'{selected_ic_type}: {selected_ic_value:.2f}<br>IF: {IF[idx]:.3f}<extra></extra>',
                    showlegend=False
                )
            )
    
    # Layout
    default_layout = dict(
        title=title,
        xaxis_title=xlabel,
        yaxis_title=ylabel,
        yaxis_range=[0, 1.1],
        height=500,
        width=700,
        template='plotly_white',
        hovermode='x',
        showlegend=False
    )
    
    if layout_kwargs:
        default_layout.update(layout_kwargs)
    
    fig.update_layout(**default_layout)
    
    return fig


def plot_nutrient_factors(
    kinetic_model: KineticModel,
    n_points: int = 200,
    show_k_markers: bool = True,
    layout_kwargs: Optional[Dict] = None
) -> go.Figure:
    """Plot Monod nutrient-factor profiles for glucose, glutamine, and O₂.

    Each panel varies one nutrient while holding the other nutrients at
    non-limiting reference concentrations. Total amino acids are fixed at a
    non-limiting concentration because their factor is not displayed.
    
    Parameters
    ----------
    kinetic_model : KineticModel
        Initialized model whose Monod constants define the profiles.
    n_points : int, default=200
        Number of evaluation points per nutrient.
    show_k_markers : bool, default=True
        Whether to annotate each half-saturation constant.
    layout_kwargs : dict, optional
        Keyword arguments merged into the Plotly layout.
        
    Returns
    -------
    plotly.graph_objects.Figure
        Figure containing glucose, glutamine, and dissolved-oxygen profiles.
    """
    
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=('Glucose', 'Glutamine', 'O₂'),
        horizontal_spacing=0.12
    )
    
    # Define nutrient configurations
    nutrients = [
        {'name': 'Glucose', 'K': kinetic_model.K_Glc, 'color': COLORS['glucose'], 'marker_color': COLORS['glucose'], 'col': 1, 'unit': 'mmol/L', 'nf_key': 'NF_glucose', 'baseline': 25.0},
        {'name': 'Glutamine', 'K': kinetic_model.K_Gln, 'color': COLORS['glutamine'], 'marker_color': COLORS['glutamine'], 'col': 2, 'unit': 'mmol/L', 'nf_key': 'NF_glutamine', 'baseline': 4.0},
        {'name': 'O₂', 'K': kinetic_model.K_O2, 'color': COLORS['oxygen'], 'marker_color': COLORS['oxygen'], 'col': 3, 'unit': 'mmol/L', 'nf_key': 'NF_O2', 'baseline': 0.2}
    ]
    
    # Plot each nutrient factor
    for nutrient in nutrients:
        C_range = _get_concentration_range(0, nutrient['K'] * 5, n_points)
        
        # Calculate nutrient factors using centralized method from kinetic model
        NF = np.zeros(n_points)
        for i, c in enumerate(C_range):
            # Set baseline concentrations for other nutrients, vary the current one
            if nutrient['name'] == 'Glucose':
                nf_dict = kinetic_model.calculate_nutrient_factors(
                    C_Glc=c, C_Gln=4.0, C_AA=100.0, C_O2=0.2
                )
            elif nutrient['name'] == 'Glutamine':
                nf_dict = kinetic_model.calculate_nutrient_factors(
                    C_Glc=25.0, C_Gln=c, C_AA=100.0, C_O2=0.2
                )
            else:  # O2
                nf_dict = kinetic_model.calculate_nutrient_factors(
                    C_Glc=25.0, C_Gln=4.0, C_AA=100.0, C_O2=c
                )
            NF[i] = nf_dict[nutrient['nf_key']]
        
        fig.add_trace(
            go.Scatter(x=C_range, y=NF, mode='lines',
                       line=dict(color=nutrient['color'], width=3),
                       name=nutrient['name']),
            row=1, col=nutrient['col']
        )
        
        if show_k_markers:
            idx_k = np.argmin(np.abs(C_range - nutrient['K']))
            fig.add_trace(
                go.Scatter(x=[nutrient['K']], y=[NF[idx_k]],
                          mode='markers+text',
                          marker=dict(size=10, color=nutrient['marker_color'], symbol='diamond'),
                          text=['K'],
                          textposition='top center',
                          hovertemplate=f"K: {nutrient['K']:.3f} {nutrient['unit']}<br>NF: {NF[idx_k]:.3f}<extra></extra>",
                          showlegend=False),
                row=1, col=nutrient['col']
            )
        
        fig.update_xaxes(title_text=f"{nutrient['name']} ({nutrient['unit']})", row=1, col=nutrient['col'])
        fig.update_yaxes(title_text="Nutrient Factor", row=1, col=nutrient['col'])
    
    # Layout
    default_layout = dict(
        title="Nutrient Factor Profiles (Monod Kinetics)",
        title_x=0.5,
        height=400,
        width=1200,
        showlegend=False,
        template='plotly_white'
    )
    
    if layout_kwargs:
        default_layout.update(layout_kwargs)
    
    fig.update_layout(**default_layout)
    
    # Set all y-axes to [0, 1.1]
    for col in [1, 2, 3]:
        fig.update_yaxes(range=[0, 1.1], row=1, col=col)
    
    return fig


# Helper functions
def _get_concentration_range(c_min: float, c_max: float, n_points: int) -> np.ndarray:
    """Generate an evenly spaced plotting range.

    Parameters
    ----------
    c_min : float
        Lower bound of the range.
    c_max : float
        Nominal upper bound before extension.
    n_points : int
        Number of points in the returned array.

    Returns
    -------
    numpy.ndarray
        Evenly spaced values from ``c_min`` through ``1.2 * c_max``.
    """
    return np.linspace(c_min, c_max * 1.2, n_points)


# Simulation-based visualization functions
def plot_simulated_NFs(
    source: Union['CellCultureSimulation', 'SimulationData', 'BatchData'],
    batch_number: int = 1,
    layout_kwargs: Optional[Dict] = None
) -> go.Figure:
    """Plot recorded nutrient factors for one simulation batch.

    Plots the individual glucose, glutamine, and dissolved-oxygen factors plus
    their recorded combined product. The amino-acid factor is not shown.
    
    Parameters
    ----------
    source : CellCultureSimulation, SimulationData, or BatchData
        Completed result source containing detailed kinetic histories.
    batch_number : int, default=1
        One-based batch identifier. Ignored when ``source`` is ``BatchData``.
    layout_kwargs : dict, optional
        Keyword arguments merged into the Plotly layout.
        
    Returns
    -------
    plotly.graph_objects.Figure
        Figure containing nutrient-factor time courses.

    Raises
    ------
    ValueError
        If the requested batch is absent.
    """
    batch = get_batch_data(source, batch_number)
    if batch is None:
        raise ValueError(f"Batch {batch_number} not found")
    if not has_trace(batch.mu_list):
        raise ValueError(f"Kinetic data not available for batch {batch_number}")

    fig = panel_grid(("Nutrient factors",), 1)
    add_nutrient_factors(fig, 0, 1, batch)
    key = add_phases(fig, get_phases(source, batch))
    return finish(fig, f"Batch {batch.batch_number}: nutrient factors", key,
                  {"width": 900, **(layout_kwargs or {})})


def plot_simulated_IFs(
    source: Union['CellCultureSimulation', 'SimulationData', 'BatchData'],
    batch_number: int = 1,
    layout_kwargs: Optional[Dict] = None
) -> go.Figure:
    """Plot recorded inhibition factors for one simulation batch.

    Plots lactate, ammonia, O₂, CO₂, and osmolality factors plus their
    recorded combined product.
    
    Parameters
    ----------
    source : CellCultureSimulation, SimulationData, or BatchData
        Completed result source containing detailed kinetic histories.
    batch_number : int, default=1
        One-based batch identifier. Ignored when ``source`` is ``BatchData``.
    layout_kwargs : dict, optional
        Keyword arguments merged into the Plotly layout.
        
    Returns
    -------
    plotly.graph_objects.Figure
        Figure containing inhibition-factor time courses.

    Raises
    ------
    ValueError
        If the requested batch is absent.
    """
    batch = get_batch_data(source, batch_number)
    if batch is None:
        raise ValueError(f"Batch {batch_number} not found")
    if not has_trace(batch.mu_list):
        raise ValueError(f"Kinetic data not available for batch {batch_number}")

    fig = panel_grid(("Inhibition factors",), 1)
    add_inhibition_factors(fig, 0, 1, batch)
    key = add_phases(fig, get_phases(source, batch))
    return finish(fig, f"Batch {batch.batch_number}: inhibition factors", key,
                  {"width": 900, **(layout_kwargs or {})})


def plot_kinetic_rates(
    source: Union['CellCultureSimulation', 'SimulationData', 'BatchData'],
    batch_number: int = 1,
    layout_kwargs: Optional[Dict] = None
) -> go.Figure:
    """Plot recorded growth and specific-rate time courses for one batch.

    Recorded rates are multiplied by $10^9$. Uptake and production rates are
    both stored as positive magnitudes, so no sign change is applied. The rate panels therefore use mmol/$10^9$ cells/h.
    
    Parameters
    ----------
    source : CellCultureSimulation, SimulationData, or BatchData
        Completed result source containing detailed kinetic histories.
    batch_number : int, default=1
        One-based batch identifier. Ignored when ``source`` is ``BatchData``.
    layout_kwargs : dict, optional
        Keyword arguments merged into the Plotly layout.
    
    Returns
    -------
    plotly.graph_objects.Figure
        Figure with growth, substrate, metabolite, and gas-exchange panels.
        
    Raises
    ------
    ValueError
        If the requested batch is absent.
    """
    batch = get_batch_data(source, batch_number)
    if batch is None:
        raise ValueError(f"Batch {batch_number} not found")
    if not has_trace(batch.mu_list):
        raise ValueError(f"Kinetic data not available for batch {batch_number}")

    cols = 2
    fig = panel_grid(("Growth rate", "Specific uptake", "Specific production",
                      "Specific gas exchange"), cols)
    add_panel(fig, 0, cols, batch.t_points,
              [("Growth rate μ", batch.mu_list, COLORS["cells"])], "1/h",
              reference=("μ max", get_parameter_float(source, "cell_properties.mu_max")))
    add_specific_rates(fig, 1, cols, batch)
    key = add_phases(fig, get_phases(source, batch))
    return finish(fig, f"Batch {batch.batch_number}: kinetic rates", key, layout_kwargs)


def plot_kinetics(
    source: Union['CellCultureSimulation', 'SimulationData', 'BatchData'],
    batch_number: int = 1,
    layout_kwargs: Optional[Dict] = None
) -> go.Figure:
    """Plot a consolidated kinetic overview for one simulation batch.

    The figure combines nutrient and inhibition factors, growth rate, specific
    rates, their product (NF × IF), and the lag term when a lag phase is set.
    Specific-rate panels use recorded rates multiplied by $10^9$. Uptake and
    production rates are both stored as positive magnitudes.
    
    Parameters
    ----------
    source : CellCultureSimulation, SimulationData, or BatchData
        Completed result source containing detailed kinetic histories.
    batch_number : int, default=1
        One-based batch identifier. Ignored when ``source`` is ``BatchData``.
    layout_kwargs : dict, optional
        Keyword arguments merged into the Plotly layout.
        
    Returns
    -------
    plotly.graph_objects.Figure
        Figure containing the consolidated kinetic time courses.

    Raises
    ------
    ValueError
        If the requested batch is absent.
    """
    batch = get_batch_data(source, batch_number)
    if batch is None:
        raise ValueError(f"Batch {batch_number} not found")
    if not has_trace(batch.mu_list):
        raise ValueError(f"Kinetic data not available for batch {batch_number}")

    t, cols = batch.t_points, 3
    has_lag = has_trace(batch.lag_term_list)
    titles = ["Nutrient factors", "Inhibition factors", "Combined factors",
              "Specific uptake", "Specific production", "Specific gas exchange", "Growth rate"]
    if has_lag:
        titles.append("Lag deduction")
    fig = panel_grid(titles, cols)
    add_nutrient_factors(fig, 0, cols, batch)
    add_inhibition_factors(fig, 1, cols, batch)
    add_panel(fig, 2, cols, t, [
        ("Nutrients (NF)", batch.NF_list, COLORS["glucose"]),
        ("Inhibition (IF)", batch.IF_list, COLORS["lactate"]),
        ("NF × IF", batch.NF_list * batch.IF_list, COLORS["combined"], {"dash": "dash", "width": 2.5}),
    ], "Factor (1 = no effect)", y_range=[0, 1.05])
    add_specific_rates(fig, 3, cols, batch)
    add_panel(fig, 6, cols, t, [("Growth rate μ", batch.mu_list, COLORS["cells"])], "1/h",
              reference=("μ max", get_parameter_float(source, "cell_properties.mu_max")))
    if has_lag:
        add_panel(fig, 7, cols, t, [("Lag deduction", batch.lag_term_list, COLORS["cells"])], "1/h")
    key = add_phases(fig, get_phases(source, batch))
    return finish(fig, f"Batch {batch.batch_number}: kinetics overview", key, layout_kwargs)
